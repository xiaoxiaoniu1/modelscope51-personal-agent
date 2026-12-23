"""Conversational dynamic policy engine with TTL expiration and pending-task re-evaluation."""

from __future__ import annotations

import re

from pa.schema import ActionRoute, ChangeKind, MatterDelta, PolicyException, PolicyRule

_POLICY_TRIGGER_CUES = (
    "只提醒",
    "晚点汇总",
    "到时汇总",
    "稍后汇总",
    "静默",
    "忽略",
    "免打扰",
    "立刻告诉",
    "立即提醒",
    "立即通知",
)

_TTL_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"半\s*小时|30\s*分钟"), 30 * 60 * 1000),
    (re.compile(r"两\s*小时|二\s*小时|2\s*小时|120\s*分钟"), 120 * 60 * 1000),
    (re.compile(r"一\s*小时|1\s*小时|60\s*分钟"), 60 * 60 * 1000),
    (re.compile(r"(\d+)\s*小时"), 60 * 60 * 1000),
    (re.compile(r"(\d+)\s*分钟"), 60 * 1000),
]


def expand_topic_keywords(raw_topics: list[str]) -> list[str]:
    """Normalize compound NL topic phrases (e.g. '航班登机口变动', 'GitHub CI 失败') into atomic match tokens."""
    out: list[str] = []

    def _add(tok: str) -> None:
        t = tok.strip()
        if len(t) >= 2 and t not in out:
            out.append(t)

    for item in raw_topics:
        cleaned = re.sub(r"(变动|变化|失败|报错|异常|情况|消息|提醒|通知|状态)$", "", item.strip()).strip()
        if not cleaned:
            continue
        _add(cleaned)
        # Split ASCII words (e.g. "GitHub CI" -> "GitHub", "CI")
        for ascii_tok in re.findall(r"[A-Za-z0-9_#-]{2,}", cleaned):
            _add(ascii_tok)
        # Split common domain compound nouns in CJK (e.g. "航班登机口" -> "航班", "登机口"; "3090服务器" -> "3090", "服务器")
        for known in ("组会", "面试", "一面", "服务器", "3090", "航班", "登机口", "导师", "容器"):
            if known in cleaned:
                _add(known)
    return out


def looks_like_policy_instruction(text: str) -> bool:
    return any(cue in text for cue in _POLICY_TRIGGER_CUES)


def parse_policy_instruction(
    text: str,
    next_rev: int,
    now_ms: int,
    owner: str = "demo-user",
) -> PolicyRule:
    """Compile natural-language user preference into a verifiable, TTL-bounded PolicyRule."""
    ttl_ms: int | None = None
    for pat, mult in _TTL_PATTERNS:
        m = pat.search(text)
        if m:
            ttl_ms = int(m.group(1)) * mult if m.lastindex else mult
            break

    default_action = ActionRoute.DIGEST
    if "全部忽略" in text or "其他忽略" in text:
        default_action = ActionRoute.IGNORE
    elif "静默记录" in text or "其他静默" in text:
        default_action = ActionRoute.SILENT_RECORD
    elif "晚点汇总" in text or "到时汇总" in text or "稍后汇总" in text or "合成一条" in text:
        default_action = ActionRoute.DIGEST

    focus_keywords: list[str] = []
    for kw in ("组会", "面试", "一面", "评审会", "会议", "日程", "服务器", "3090", "报错", "CI", "GitHub", "航班", "登机口", "导师"):
        if kw.lower() in text.lower():
            focus_keywords.append(kw)
    # Also dynamically extract quoted or "只提醒我<X>和<Y>" noun phrases for unseen domains!
    m_focus = re.search(r"只提醒(?:我)?([^，,。；;]+)", text)
    if m_focus:
        phrase = re.sub(r"(变动|变化|失败|报错|异常|情况|消息)$", "", m_focus.group(1).strip())
        for seg in re.split(r"[、和与及或/]+", phrase):
            seg = seg.strip()
            if 2 <= len(seg) <= 16 and seg not in focus_keywords:
                focus_keywords.append(seg)

    focus_keywords = expand_topic_keywords(focus_keywords)

    exceptions: list[PolicyException] = []
    if focus_keywords:
        exceptions.append(
            PolicyException(
                kind_prefix="topic.ast",
                action=ActionRoute.NOTIFY,
                keywords=focus_keywords,
            )
        )
    if any(k in text for k in ("组会", "面试", "一面", "会议", "改期", "取消", "变动")):
        exceptions.append(
            PolicyException(
                kind_prefix="meeting.",
                action=ActionRoute.NOTIFY,
                keywords=focus_keywords or ["组会", "面试", "一面", "会议"],
            )
        )
    if any(k.lower() in text.lower() for k in ("服务器", "3090", "报错", "告警", "容器", "ci", "github")):
        exceptions.append(
            PolicyException(
                kind_prefix="incident.",
                action=ActionRoute.NOTIFY,
                keywords=focus_keywords or ["3090", "服务器", "CUDA", "容器", "CI"],
            )
        )
    exceptions.append(PolicyException(kind_prefix="urgent.", action=ActionRoute.NOTIFY))

    expires_at = (now_ms + ttl_ms) if ttl_ms is not None else None
    return PolicyRule(
        policy_rev=next_rev,
        owner=owner,
        scope="*",
        default_action=default_action,
        exceptions=exceptions,
        focus_keywords=focus_keywords,
        created_at_ms=now_ms,
        expires_at_ms=expires_at,
        raw_instruction=text.strip(),
    )


class PolicyEngine:
    """Manages active policy revisions, TTL fallback, and four-way action routing."""

    def __init__(self, initial_rule: PolicyRule | None = None) -> None:
        base = initial_rule or PolicyRule(
            policy_rev=1,
            default_action=ActionRoute.NOTIFY,
            exceptions=[
                PolicyException(kind_prefix="meeting.", action=ActionRoute.NOTIFY),
            ],
            raw_instruction="默认策略：重要事项与群消息即时处理，附和与重复自动折叠",
        )
        self._stack: list[PolicyRule] = [base]
        self._next_rev = base.policy_rev + 1

    def active_rule(self, now_ms: int) -> PolicyRule:
        while len(self._stack) > 1 and not self._stack[-1].is_active_at(now_ms):
            self._stack.pop()
        return self._stack[-1]

    def apply_chat_customization(self, text: str, now_ms: int, owner: str = "demo-user") -> PolicyRule:
        rule = parse_policy_instruction(text=text, next_rev=self._next_rev, now_ms=now_ms, owner=owner)
        self._next_rev += 1
        self._stack.append(rule)
        return rule

    def decide_route(self, delta: MatterDelta, now_ms: int) -> tuple[ActionRoute, PolicyRule]:
        rule = self.active_rule(now_ms)

        if delta.change_kind in (
            ChangeKind.NOISE_FOLDED,
            ChangeKind.UNCHANGED,
            ChangeKind.STALE_IGNORED,
        ):
            return ActionRoute.IGNORE, rule

        # Domain-general Policy AST keyword predicate match across summary & matter_key
        haystack = f"{delta.matter_key} {delta.new_summary}".lower()
        if rule.focus_keywords and any(kw.lower() in haystack for kw in rule.focus_keywords):
            return ActionRoute.NOTIFY, rule

        for exc in rule.exceptions:
            if delta.kind_tag.startswith(exc.kind_prefix):
                if (
                    not exc.keywords
                    or any(k.lower() in haystack for k in exc.keywords)
                    or delta.matter_key.startswith("meeting:")
                ):
                    return exc.action, rule

        return rule.default_action, rule
