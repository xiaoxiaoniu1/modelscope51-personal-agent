"""Conversational dynamic policy engine with TTL expiration and pending-task re-evaluation."""

from __future__ import annotations

import re

from pa.schema import ActionRoute, ChangeKind, MatterDelta, PolicyException, PolicyRule

_RESTORE_CUES = (
    "取消免打扰", "关闭免打扰", "结束免打扰", "解除免打扰",
    "恢复正常提醒", "恢复默认提醒", "恢复全部提醒", "所有消息立即提醒", "全部立即提醒",
)
_POLICY_TRIGGER_CUES = (
    *_RESTORE_CUES,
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
    "马上提醒",
    "马上通知",
    "马上告诉",
    "及时提醒",
    "时提醒",
    "不要提醒",
    "别提醒",
)

_TTL_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"半\s*小时|30\s*分钟"), 30 * 60 * 1000),
    (re.compile(r"两\s*小时|二\s*小时|2\s*小时|120\s*分钟"), 120 * 60 * 1000),
    (re.compile(r"一\s*小时|1\s*小时|60\s*分钟"), 60 * 60 * 1000),
    (re.compile(r"(\d+)\s*小时"), 60 * 60 * 1000),
    (re.compile(r"(\d+)\s*分钟"), 60 * 1000),
]


_FAILURE = (
    "失败", "报错", "异常", "故障", "退", "崩溃", "超时", "错误", "禁止", "oom", "fail",
    "error", "broken", "denied", "alert", "99%", "100%", "告警", "exited", "killed", "failed", "failure",
)
_SUCCESS = (
    "全部通过", "均通过", "测试通过", "构建成功", "运行正常", "已恢复正常", "无异常",
    "all passed", "succeeded", "healthy", "成功", "通过", "恢复正常", "success", "passed",
)
_CANCELLED = ("取消", "不开了", "已作废", "cancel", "cancelled", "canceled")
_CHANGED = ("变动", "变化", "变更", "改期", "调整", "改为", "改到", "改至", "created", "updated", "reverted", "reopened")
_CONDITIONS = {
    "failure": (_FAILURE, _SUCCESS),
    "success": (_SUCCESS, _FAILURE),
    "cancelled": (_CANCELLED, ("恢复", "重开", "照常")),
    "changed": (_CHANGED, ()),
}
_NEGATION = re.compile(r"(?:未|没有|无|没|并非|不是|不|非|\bnot|\bno)\s*$", re.I)
_STATUS_SUFFIXES = [
    re.escape(cue) for cues, _ in _CONDITIONS.values() for cue in cues
    if cue not in ("构建成功", "测试通过")
]
_STATUS_SUFFIX = re.compile(r"(?:\s*(?:" + "|".join(_STATUS_SUFFIXES) + r"|情况|消息|提醒|通知|状态|时|了))+$", re.I)


def expand_topic_keywords(raw_topics: list[str]) -> list[str]:
    """Separate subject words from predicates without a domain-specific noun list."""
    out: list[str] = []
    for item in re.split(r"[、/]", "、".join(raw_topics)):
        cleaned = _STATUS_SUFFIX.sub("", item.strip()).strip()
        for token in [cleaned, *re.findall(r"[A-Za-z0-9_#-]+|[\u4e00-\u9fff]+", cleaned)]:
            if len(token) >= 2 and token not in out:
                out.append(token)
    return out


def _contains_status(text: str, cues: tuple[str, ...] | list[str]) -> bool:
    if not cues:
        return False
    # Consume the entire status so its suffix cannot match again after a negation.
    pattern = "|".join(map(re.escape, sorted(cues, key=len, reverse=True)))
    return any(not _NEGATION.search(text[:m.start()]) for m in re.finditer(pattern, text, re.I))


def topic_exception(keywords: list[str], polarity: str | None) -> PolicyException:
    required, excluded = _CONDITIONS.get(polarity or "", ((), ()))
    return PolicyException(
        kind_prefix="topic.ast", action=ActionRoute.NOTIFY, keywords=keywords,
        required_polarity=polarity if required else None,
        required_status_cues=list(required), excluded_status_cues=list(excluded),
    )


def _matches_status(exc: PolicyException, delta: MatterDelta) -> bool:
    required, excluded = _CONDITIONS.get(exc.required_polarity or "", ((), ()))
    required = exc.required_status_cues or required
    excluded = exc.excluded_status_cues or excluded
    text = f"{delta.matter_key} {delta.new_summary} {delta.change_kind.value}"
    return not _contains_status(text, excluded) and (not required or _contains_status(text, required))


def looks_like_policy_instruction(text: str) -> bool:
    return any(cue in text for cue in _POLICY_TRIGGER_CUES)


def restores_notifications(text: str) -> bool:
    return "只提醒" not in text and _contains_status(text, _RESTORE_CUES)


_TOPIC_SYNONYMS: dict[str, tuple[str, ...]] = {
    "面试": ("一面", "二面", "三面", "终面"),
    "会议": ("组会", "例会", "评审会", "研讨会"),
    "列车": ("高铁", "动车", "车次"),
}


def has_policy_cue(rule: PolicyRule, text: str) -> bool:
    """A partial topic or predicate match is enough to require normal processing."""
    text = text.lower()
    words = [*rule.focus_keywords, *rule.excluded_keywords]
    for exc in rule.exceptions:
        words.extend(exc.keywords)
        words.extend(exc.exclude_keywords)
        required, excluded = _CONDITIONS.get(exc.required_polarity or "", ((), ()))
        if any(cue.lower() in text for cue in (
            *required, *excluded, *exc.required_status_cues, *exc.excluded_status_cues,
        )):
            return True
    for word in words:
        if word.lower() in text or any(syn in text for syn in _TOPIC_SYNONYMS.get(word.lower(), ())):
            return True
        parts = re.findall(r"[a-z0-9]+", word.lower()) + re.findall(r"(?=([\u4e00-\u9fff]{2}))", word)
        if any(part in text for part in parts):
            return True
    return False


def parse_policy_instruction(
    text: str,
    next_rev: int,
    now_ms: int,
    owner: str = "demo-user",
) -> PolicyRule:
    """Compile natural-language user preference into a verifiable, TTL-bounded PolicyRule."""
    if restores_notifications(text):
        return PolicyRule(next_rev, owner=owner, default_action=ActionRoute.NOTIFY,
                          created_at_ms=now_ms, raw_instruction=text.strip())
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
    excluded_keywords: list[str] = []
    exceptions: list[PolicyException] = []
    for clause in re.split(r"[，,。；;]", text):
        negative = re.search(r"(?:忽略|不要提醒|别提醒|屏蔽)(?:我)?(.+)", clause)
        if negative:
            excluded_keywords.extend(expand_topic_keywords(re.split(r"[、和与及或/]", negative[1])))
            continue
        focus = re.search(
            r"(?:只提醒|立即提醒|立即通知|立刻告诉|马上提醒|马上通知|马上告诉|保留)(?:我)?\s*([^\s我，,。；;].+)",
            clause,
        )
        if not focus:
            focus = re.search(
                r"^(?:只有|除非|仅当|遇到)?(.+?)(?:时|才|再)?(?:立即|立刻|马上|及时)(?:提醒|通知|告诉)(?:我)?$",
                clause.strip(),
            )
        if not focus:
            focus = re.search(r"(.+?)时(?:立即|立刻|马上)?(?:提醒|通知|告诉)(?:我)?", clause)
        if not focus:
            continue
        for part in re.split(r"[、和与及或/]+", focus[1]):
            polarity = next(
                (name for name, (cues, _) in _CONDITIONS.items() if _contains_status(part, cues)), None
            )
            topics = expand_topic_keywords([part])
            if topics or (polarity and not exceptions):
                exceptions.append(topic_exception(topics, polarity))
                focus_keywords.extend(kw for kw in topics if kw not in focus_keywords)
    if not any(cue in text for cue in ("只提醒", "只有", "除非", "仅当")):
        exceptions.append(PolicyException(kind_prefix="urgent.", action=ActionRoute.NOTIFY))

    expires_at = (now_ms + ttl_ms) if ttl_ms is not None else None
    return PolicyRule(
        policy_rev=next_rev,
        owner=owner,
        scope="*",
        default_action=default_action,
        exceptions=exceptions,
        focus_keywords=focus_keywords,
        excluded_keywords=excluded_keywords,
        created_at_ms=now_ms,
        expires_at_ms=expires_at,
        raw_instruction=text.strip(),
    )


class PolicyEngine:
    """Manages active policy revisions, TTL fallback, and four-way action routing."""

    def __init__(self, initial_rule: PolicyRule | None = None) -> None:
        base = PolicyRule(
            policy_rev=initial_rule.policy_rev - 1 if initial_rule else 1,
            owner=initial_rule.owner if initial_rule else "demo-user",
            default_action=ActionRoute.DIGEST,
            exceptions=[
                PolicyException(kind_prefix="meeting.", action=ActionRoute.NOTIFY),
                PolicyException(kind_prefix="incident.", action=ActionRoute.NOTIFY),
                PolicyException(kind_prefix="urgent.", action=ActionRoute.NOTIFY),
            ],
            raw_instruction="默认策略：重要日程变更与紧急告警即时提醒，普通资讯稍后汇总，附和与重复自动折叠",
        )
        self._stack: list[PolicyRule] = [initial_rule or base]
        if initial_rule and initial_rule.expires_at_ms is not None:
            self._stack.insert(0, base)
        self._next_rev = self._stack[-1].policy_rev + 1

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
            ChangeKind.CONFLICT,
        ):
            return ActionRoute.IGNORE, rule

        if rule.scope not in ("*", delta.scope):
            return ActionRoute.NOTIFY, rule

        haystack = f"{delta.matter_key} {delta.new_summary}".lower()

        def matches(words: list[str], exc: PolicyException | None = None) -> bool:
            for word in words:
                wl = word.lower()
                if wl in haystack or any(syn in haystack for syn in _TOPIC_SYNONYMS.get(wl, ())):
                    return True
                if re.fullmatch(r"[\u4e00-\u9fff]{4,}", word):
                    pairs = {word[i:i+2] for i in range(len(word) - 1)}
                    if sum(pair in haystack for pair in pairs) >= 2:
                        return True
                    if exc and exc.required_polarity and word[-2:] in haystack and _matches_status(exc, delta):
                        return True
            return False

        excluded = [kw.lower() for kw in rule.excluded_keywords if kw.lower() in haystack]
        # Check scoped predicates before any unconditional focus or urgency shortcut.
        matching = []
        conditional = []
        covered = False
        for exc in rule.exceptions:
            if exc.keywords and not matches(exc.keywords, exc):
                continue
            covered |= bool(exc.keywords)
            if exc.kind_prefix != "topic.ast" and not delta.kind_tag.startswith(exc.kind_prefix):
                continue
            if excluded and not any(
                kw.lower() in haystack and all(x in kw.lower() and x != kw.lower() for x in excluded)
                for kw in exc.keywords
            ):
                continue
            if exc.required_polarity or exc.required_status_cues or exc.excluded_status_cues or exc.exclude_keywords:
                conditional.append(exc)
            else:
                matching.append(exc)
        for exc in conditional or matching:
            if not any(kw.lower() in haystack for kw in exc.exclude_keywords) and _matches_status(exc, delta):
                return exc.action, rule
        if excluded:
            return ActionRoute.IGNORE, rule
        if not covered and not conditional and matches(rule.focus_keywords):
            return ActionRoute.NOTIFY, rule
        return rule.default_action, rule
