"""Run-local, read-only access to personal context. No model requests or delivery."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from pa.model import TokenizerAdapter
from pa.reducer import match_tracked_matter
from pa.schema import MatterState, SignalEnvelope
from pa.store import SQLiteStore


@dataclass(frozen=True, slots=True)
class MemoryQuery:
    owner: str
    scope: str = "*"
    as_of_ms: int | None = None
    max_tokens: int = 400
    query_text: str = ""
    query_tokens: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    text: str
    token_count: int
    policy_rev: int | None
    matters: tuple[MatterState, ...]
    evidence_refs: tuple[str, ...]


_STOP = set(("请问 现在 到底 什么 哪个 哪里 几点 怎么 状态 今天 我的 最新 多少 是哪 在哪 的是 有没有 "
             "通知 提醒 时间 地点 消息 更新 变更 变动 报到 开放").split())


def memory_tokens(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]{2,}", text.lower()))
    words.update(re.findall(r"[a-z]+\d+|\d+[a-z]+", text.lower()))
    for word in re.findall(r"[\u4e00-\u9fff]+", text):
        words.update(word[i:i+2] for i in range(len(word) - 1))
    return words - _STOP


def infer_matter_category(matter_key: str, title: str, text: str = "") -> str:
    subject = f"{title} {text}"
    if matter_key.startswith("incident:") or re.search(
        r"告警|故障|报错|异常|崩溃|渗水|漏水|(?<![a-z])oom(?![a-z])|error|failed", subject, re.I
    ):
        return "告警"
    if re.search(r"列车|高铁|动车|车次|航班|班车|接驳车|登机|检票|站台|乘车|flight|train|shuttle", subject, re.I):
        return "出行"
    if re.search(r"维修|定制|寄养|取件|取货|门诊|挂号|就诊|诊室|预约|实训|集训|工作坊|沙龙|讲座|论坛|读书会|答疑|答辩|排练|体验"
                 r"|repair|pickup|pet boarding|appointment|workshop", subject, re.I):
        return "预约/活动"
    if re.search(r"组会|例会|评审会|研讨会|会议(?!室)|面试|一面|二面|碰头|meeting|interview", subject, re.I):
        return "会议/面试"
    return "会话动态" if matter_key.startswith("thread:") else "待办事项"


def _matter_parts(m: MatterState, local: bool) -> tuple[str, str]:
    category = infer_matter_category(m.matter_key, m.title, f"{m.summary} {m.location}")
    note = " 已取消" if m.status == "cancelled" else ""
    if m.pending_conflict:
        note += " 待核实冲突"
    head = f"- [{m.matter_key} rev={m.rev} 类型={category} status={m.status}{note}] {m.title}"
    if m.scheduled_time:
        head += f" {m.scheduled_time}"
    if m.location:
        head += f" @ {m.location}"
    summary = m.summary
    if m.pending_conflict:
        head += f" | {m.pending_conflict}"
        summary = summary.removesuffix(" | " + m.pending_conflict)
    if local:
        # File references belong only to the local read-only interface.
        head += f" [matter_key={m.matter_key} evidence_refs={json.dumps(m.evidence_refs, ensure_ascii=False)}]"
    return head, summary


def pack_working_memory(
    q: MemoryQuery, matters: Iterable[MatterState], tokenizer: TokenizerAdapter, *,
    observations: Iterable[tuple[str, int, SignalEnvelope]] = (),
    policy_line: str = "", policy_rev: int | None = None, local: bool = False,
    clean: Callable[[str], str] = str.strip,
) -> MemorySnapshot:
    """Pack matches, evidence and remaining visible revisions at whole-line boundaries."""
    if q.max_tokens < 0:
        raise ValueError("Memory token budget must be nonnegative")
    visible = {}
    for m in matters:
        if m.owner != q.owner or (q.as_of_ms is not None and m.updated_at_ms > q.as_of_ms):
            continue
        if q.scope != "*" and m.scope not in ("*", q.scope):
            continue
        if m.matter_key not in visible or visible[m.matter_key].rev < m.rev:
            visible[m.matter_key] = m
    tokens = memory_tokens(q.query_text) | {t.lower() for t in q.query_tokens}
    match = match_tracked_matter(
        q.query_text, ((m.matter_key, m.title, m.scope) for m in visible.values()), q.scope,
    ) if q.query_text else None
    if match and not match[2]:
        tokens.add(match[0].lower())
    codes = {t for t in tokens if re.fullmatch(r"[a-z]+\d+|\d+[a-z]+", t)}

    def score(m):
        key = m.matter_key.lower()
        title = memory_tokens(m.title)
        identity = memory_tokens(key) | title
        fields = memory_tokens(f"{m.scope} {m.summary} {m.location}")
        return (key in tokens, bool(codes & identity), m.title.lower() in tokens, bool(codes & fields),
                len(tokens & title), len(tokens & fields))

    matched, threads, remaining = [], [], []
    for key in sorted(visible):
        m = visible[key]
        rank = score(m)
        if key.startswith("thread:"):
            if any(rank) or (local and not tokens):
                threads.append(m)
        elif any(rank):
            matched.append((rank, m))
        else:
            remaining.append(m)
    matched.sort(key=lambda pair: (pair[0], pair[1].updated_at_ms, pair[1].rev), reverse=True)
    remaining.sort(key=lambda m: (
        bool(m.pending_conflict) or m.status in ("cancelled", "alert", "conflict", "pending_verification"),
        m.updated_at_ms, m.rev,
    ), reverse=True)

    text = ""
    packed = []

    def line(value):
        return clean(" ".join(value.splitlines()))

    def fits(value, reserve=""):
        return tokenizer.count("\n".join(filter(None, (text, value, reserve)))) <= q.max_tokens

    def add(value, state=None, reserve=""):
        nonlocal text
        if not value or not fits(value, reserve):
            return False
        text = f"{text}\n{value}" if text else value
        if state:
            packed.append(state)
        return True

    def footer(count):
        return f"[注：另有 {count} 项未命中当前提问的事项因上下文预算省略]" if count else ""

    def entry(m):
        head, prose = _matter_parts(m, local)
        return line(head), line(prose)

    reserve = footer(len(remaining))
    for i, (_, m) in enumerate(matched):
        head, prose = entry(m)
        value = " | ".join(filter(None, (head, prose)))
        if add(value, m) or i != 0 or not prose:
            continue
        # Only the top match may sacrifice prose. Never shorten a structured field.
        prefix = head + " | "
        note = reserve if fits(prefix + "…", reserve) else ""
        lo, hi = 0, len(prose)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(prefix + prose[:mid] + "…", note):
                lo = mid
            else:
                hi = mid - 1
        if not add(prefix + prose[:lo] + "…", m, note):
            add(head, m)

    evidence = []
    raw_versions = set()
    for key, rev, env in observations:
        if env.owner != q.owner or (q.as_of_ms is not None and env.ready_time_ms > q.as_of_ms):
            continue
        if q.scope != "*" and env.scope not in ("*", q.scope):
            continue
        if key not in visible or (not key.startswith("thread:") and rev != visible[key].rev):
            continue
        raw = f"{env.subject} {env.observed_text}"
        hits = tokens & (memory_tokens(raw) | {key.lower()})
        if hits:
            ref = env.metadata.get("opaque_evidence_ref")
            label = f" ref={ref}" if ref else ""
            raw_versions.add((key, rev))
            evidence.append((bool(hits & codes), len(hits), env.ready_time_ms, f"- [{key} rev={rev}{label}] {raw}"))
    for *_, raw in sorted(evidence, reverse=True):
        add(line(raw), reserve=reserve if text else "")
    for m in sorted(threads, key=lambda m: (score(m), m.updated_at_ms, m.rev), reverse=True):
        if (m.matter_key, m.rev) not in raw_versions:
            add(" | ".join(filter(None, entry(m))), m, reserve if text else "")
    if policy_line:
        add(line(policy_line))

    rest = [(" | ".join(filter(None, entry(m))), m) for m in remaining]
    if fits("\n".join(value for value, _ in rest)):
        reserve = ""
    omitted = 0
    for value, m in rest:
        if not add(value, m, reserve):
            omitted += 1
    if omitted:
        add(footer(omitted))
    refs = tuple(dict.fromkeys(ref for m in packed for ref in m.evidence_refs)) if local else ()
    return MemorySnapshot(text, tokenizer.count(text), policy_rev, tuple(packed), refs)


class ReadOnlyMemoryView:
    def __init__(self, store: SQLiteStore) -> None:
        self.store = store
        self.tokenizer = TokenizerAdapter()

    def query(self, q: MemoryQuery) -> MemorySnapshot:
        if q.max_tokens < 0:
            raise ValueError("Memory token budget must be nonnegative")
        at = q.as_of_ms if q.as_of_ms is not None else time.time_ns() // 1_000_000
        if hasattr(self.store, "query_memory_as_of"):
            matters, policy = self.store.query_memory_as_of(q.owner, q.scope, at)
        else:
            matters, policy = self._query_sqlite(q, at)
        line = ""
        policy_rev = policy["policy_rev"] if policy else None
        if policy:
            line = f"[policy_rev={policy_rev}] {policy['default_action']} {policy['raw_instruction']}"
        return pack_working_memory(q, matters, self.tokenizer, policy_line=line, policy_rev=policy_rev, local=True)

    def _query_sqlite(self, q: MemoryQuery, at: int):
        args = (self.store.run_id, q.owner, q.scope, at)
        conn = self.store.conn
        policy = conn.execute("""
            SELECT policy_rev, default_action, raw_instruction FROM policy_revisions
            WHERE run_id=? AND owner=? AND scope IN ('*', ?) AND created_at_ms <= ?
              AND (expires_at_ms IS NULL OR expires_at_ms >= ?)
            ORDER BY policy_rev DESC LIMIT 1
        """, (*args, at)).fetchone()
        # Never attach another user's evidence, even if a revision contains a stray reference.
        refs = {row[0] for row in conn.execute("""
            SELECT COALESCE(NULLIF(json_extract(payload_json, '$.evidence_ref'), ''), event_id)
            FROM seen_events WHERE run_id=? AND json_extract(payload_json, '$.owner')=?
              AND json_extract(payload_json, '$.scope') IN ('*', ?) AND ready_time_ms <= ?
        """, args)}
        rows = conn.execute("""
            SELECT matter_key, owner, scope, title, rev, scheduled_time, location, status, summary,
                   updated_at_ms, last_event_time_ms, confidence, evidence_json
            FROM (
                SELECT *, row_number() OVER (PARTITION BY matter_key ORDER BY rev DESC) AS position
                FROM matter_revisions WHERE run_id=? AND owner=? AND scope IN ('*', ?) AND updated_at_ms <= ?
            ) WHERE position=1
            ORDER BY updated_at_ms DESC, rev DESC, matter_key
        """, args)

        matters = []
        for row in rows:
            fields = dict(row)
            evidence = [r for r in json.loads(fields.pop("evidence_json")) if r in refs]
            state = MatterState(**fields, evidence_refs=evidence)
            # The existing revision schema persists the pending note in the summary.
            pending = re.search(r" \| (低置信新证据提及 .+ 待核实)$", state.summary)
            if pending:
                state.pending_conflict = pending[1]
            matters.append(state)
        return matters, policy
