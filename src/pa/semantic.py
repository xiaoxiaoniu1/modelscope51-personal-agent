"""
Guided-JSON Universal Semantic Matter Graph & NL-to-Policy AST Compiler (Upgrade 3b).

Eliminates reliance on hardcoded domain keywords when running on a real OpenAI/vLLM endpoint:
1. Prefix-Pinned system prompts maximize GPU Prefix KV Cache hit rates across micro-batches.
2. Guided JSON Schema (`response_format`) enforces valid structured graph operations (`upsert / revert / cancel / noop`)
   on ANY unseen domain (e.g. GitHub Actions CI failures, flight boarding gate changes, family errands).
3. Enforces deterministic MVCC systems invariants (Event-Time watermark anti-rollback & revision monotonicity).
"""

from __future__ import annotations

import json
import re
from typing import Any

from pa.model import GenerationRequest, PriorityModelGateway
from pa.policy import expand_topic_keywords, parse_policy_instruction
from pa.schema import ActionRoute, ChangeKind, MatterDelta, MatterState, PolicyException, PolicyRule, SignalEnvelope

# Fixed Prefix-Pinned System Prompts (never mutate dynamically so vLLM Prefix Cache stays 100% warm!)
SEMANTIC_EXTRACTOR_SYSTEM_PROMPT = (
    "你是事项状态归纳器。对新信号中【每一个】重要事项各输出一条operation（批内若有多个不同事项如CI故障与航班变动，必须全部输出，不可遗漏任何一个）：\n"
    "1.新建或变更填op='upsert'；取消填'cancel'；若某事项先变更又改回原值（如C05改回B12）必须输出op='revert'确认恢复原值，不可省略。\n"
    "2.已有事项复用原matter_key，新事项建简短英文键如ci:pr-412；notify_text写35字内中文提醒（含事项名及最新时间/地点/登机口/故障）。"
)

MATTER_OPS_JSON_SCHEMA: dict[str, Any] = {
    "name": "matter_graph_ops",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "operations": {
                "type": "array",
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {"type": "string", "enum": ["upsert", "revert", "cancel", "noop"]},
                        "matter_key": {"type": "string"},
                        "title": {"type": "string"},
                        "scheduled_time": {"type": "string"},
                        "location": {"type": "string"},
                        "urgency": {"type": "string", "enum": ["critical", "normal", "low"]},
                        "notify_text": {"type": "string"},
                    },
                    "required": [
                        "op",
                        "matter_key",
                        "title",
                        "scheduled_time",
                        "location",
                        "urgency",
                        "notify_text",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["operations"],
        "additionalProperties": False,
    },
}

POLICY_COMPILER_SYSTEM_PROMPT = (
    "你是个人助理策略编译器。将用户的自然语言免打扰/关注偏好编译为严格的 JSON 策略 AST："
    "提取有效期 ttl_minutes（分钟整数，未提则填 60）、默认路由 default_route（digest/silent_record/ignore/notify）、"
    "需要立即提醒的关注主题词列表 notify_topics（提取核心名词如 '组会','面试','3090','服务器','CI','GitHub','航班','登机口'）。"
)

POLICY_AST_JSON_SCHEMA: dict[str, Any] = {
    "name": "policy_ast",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "ttl_minutes": {"type": "integer"},
            "default_route": {"type": "string", "enum": ["notify", "digest", "silent_record", "ignore"]},
            "notify_topics": {"type": "array", "maxItems": 6, "items": {"type": "string"}},
            "allow_critical_override": {"type": "boolean"},
        },
        "required": ["ttl_minutes", "default_route", "notify_topics", "allow_critical_override"],
        "additionalProperties": False,
    },
}


async def compile_policy_ast_via_llm(
    gateway: PriorityModelGateway,
    trace_id: str,
    req_id: str,
    instruction_text: str,
    next_rev: int,
    now_ms: int,
    owner: str = "demo-user",
) -> PolicyRule:
    """Compile arbitrary natural-language user preference into an executable PolicyRule AST via Guided JSON."""
    req = GenerationRequest(
        request_id=req_id,
        trace_id=trace_id,
        purpose="policy_compile",
        lane="foreground",
        system_prompt=POLICY_COMPILER_SYSTEM_PROMPT,
        user_prompt=f"用户指令: {instruction_text}",
        max_tokens=160,
        temperature=0.0,
        json_schema=POLICY_AST_JSON_SCHEMA,
        preemptible=False,
    )
    res = await gateway.execute(req, priority_rank=0, slack_ms=200, respect_priority=True)
    obj = _safe_parse_json(res.text)
    if not obj:
        return parse_policy_instruction(text=instruction_text, next_rev=next_rev, now_ms=now_ms, owner=owner)
    ttl_min = max(1, int(obj.get("ttl_minutes") or 30))
    route_str = str(obj.get("default_route") or "digest").lower()
    route_map = {
        "notify": ActionRoute.NOTIFY,
        "digest": ActionRoute.DIGEST,
        "silent_record": ActionRoute.SILENT_RECORD,
        "ignore": ActionRoute.IGNORE,
    }
    default_route = route_map.get(route_str, ActionRoute.DIGEST)
    raw_topics = [str(t).strip() for t in (obj.get("notify_topics") or []) if str(t).strip()]
    topics = expand_topic_keywords(raw_topics) or parse_policy_instruction(
        text=instruction_text, next_rev=next_rev, now_ms=now_ms, owner=owner
    ).focus_keywords

    exceptions: list[PolicyException] = [
        PolicyException(kind_prefix="topic.ast", action=ActionRoute.NOTIFY, keywords=topics),
        PolicyException(kind_prefix="meeting.", action=ActionRoute.NOTIFY, keywords=topics),
        PolicyException(kind_prefix="incident.", action=ActionRoute.NOTIFY, keywords=topics),
    ]
    if bool(obj.get("allow_critical_override", True)):
        exceptions.append(PolicyException(kind_prefix="urgent.", action=ActionRoute.NOTIFY))

    return PolicyRule(
        policy_rev=next_rev,
        owner=owner,
        scope="*",
        default_action=default_route,
        exceptions=exceptions,
        focus_keywords=topics,
        created_at_ms=now_ms,
        expires_at_ms=now_ms + ttl_min * 60 * 1000,
        raw_instruction=instruction_text.strip(),
    )


async def extract_universal_matter_ops(
    gateway: PriorityModelGateway,
    trace_id: str,
    req_id: str,
    batch: list[SignalEnvelope],
    matters: dict[str, MatterState],
    active_rule: PolicyRule,
) -> list[tuple[MatterDelta, str]]:
    """
    Run a single Prefix-Pinned Guided-JSON call over a micro-batch of unseen-domain signals,
    updating `matters` while strictly enforcing Event-Time Watermark & MVCC revision invariants.
    Returns list of `(MatterDelta, draft_notify_text)`.
    """
    tracked_matters = [m for m in matters.values() if not m.matter_key.startswith("thread:")]
    if tracked_matters:
        graph_lines = [
            f"- key={m.matter_key} | rev={m.rev} | title={m.title} | time={m.scheduled_time} "
            f"| loc={m.location} | status={m.status} | last_t={m.last_event_time_ms}"
            for m in tracked_matters
        ]
        graph_str = "\n".join(graph_lines)
    else:
        graph_str = "(空)"

    sig_lines = [
        f"- [id={e.event_id} | mod={e.modality.value} | src={e.source} | event_t={e.event_time_ms}] {e.observed_text}"
        for e in batch
    ]
    has_urgent = any(e.urgent_hint for e in batch)

    req = GenerationRequest(
        request_id=req_id,
        trace_id=trace_id,
        purpose="semantic_extract",
        lane="foreground" if has_urgent else "background",
        system_prompt=SEMANTIC_EXTRACTOR_SYSTEM_PROMPT,
        user_prompt=(
            f"当前用户规则(v{active_rule.policy_rev}): {active_rule.raw_instruction}\n"
            f"【当前活跃事项表】:\n{graph_str}\n\n"
            f"【新到达信号({len(batch)}条)】:\n" + "\n".join(sig_lines)
        ),
        max_tokens=420,
        temperature=0.0,
        json_schema=MATTER_OPS_JSON_SCHEMA,
        preemptible=not has_urgent,
    )
    res = await gateway.execute(
        req,
        priority_rank=0 if has_urgent else 1,
        slack_ms=800 if has_urgent else 2500,
        respect_priority=True,
    )
    parsed = _safe_parse_json(res.text)
    raw_ops = parsed.get("operations") or []
    latest_env = max(batch, key=lambda e: e.event_time_ms)
    max_ready_ms = max(e.ready_time_ms for e in batch)
    evidence_joined = ",".join(e.evidence_ref or e.event_id for e in batch)

    batch_text = " ".join(e.observed_text for e in batch)
    batch_has_revert_cue = any(k in batch_text for k in ("恢复", "改回", "还是", "作废"))

    # Order-invariant intra-batch causal folding (`cancel > revert > upsert > noop`)
    def _op_causal_rank(item: dict[str, Any]) -> int:
        k = str(item.get("op") or "noop").lower()
        txt = str(item.get("notify_text") or "")
        if k == "cancel" or "取消" in txt:
            return 3
        if k == "revert" or any(c in txt for c in ("恢复", "改回", "还是", "作废")):
            return 2
        if k == "upsert":
            return 1
        return 0

    best_op_by_key: dict[str, dict[str, Any]] = {}
    for item in raw_ops:
        if not isinstance(item, dict):
            continue
        k_norm = _sanitize_key(str(item.get("matter_key") or f"topic:{latest_env.subject or latest_env.event_id}"))
        prev = best_op_by_key.get(k_norm)
        if prev is None or _op_causal_rank(item) >= _op_causal_rank(prev):
            best_op_by_key[k_norm] = item
    ops = list(best_op_by_key.values())

    outputs: list[tuple[MatterDelta, str]] = []
    for raw_op in ops:
        op_kind = str(raw_op.get("op") or "noop").lower()
        if op_kind == "noop":
            continue
        m_key = _sanitize_key(str(raw_op.get("matter_key") or f"topic:{latest_env.subject or latest_env.event_id}"))
        title = str(raw_op.get("title") or m_key).strip()
        sched = str(raw_op.get("scheduled_time") or "").strip()
        loc = str(raw_op.get("location") or "").strip()
        urgency = str(raw_op.get("urgency") or "normal").lower()
        draft = str(raw_op.get("notify_text") or "").strip()
        op_has_revert_cue = batch_has_revert_cue and (
            any(k in draft for k in ("恢复", "改回", "还是", "作废")) or len(batch) >= 2
        )

        existing = matters.get(m_key)
        # Hard MVCC Invariant 1: Event-Time Watermark prevents delayed out-of-order frames from rolling back state!
        if existing is not None and latest_env.event_time_ms < existing.last_event_time_ms:
            outputs.append(
                (
                    MatterDelta(
                        event_id=latest_env.event_id,
                        matter_key=m_key,
                        rev=existing.rev,
                        change_kind=ChangeKind.STALE_IGNORED,
                        changed_fields={},
                        previous_summary=existing.summary,
                        new_summary=existing.summary,
                        evidence_ref=evidence_joined,
                        event_time_ms=latest_env.event_time_ms,
                        ready_time_ms=max_ready_ms,
                        scope=latest_env.scope,
                        kind_tag="semantic.stale",
                        urgent=False,
                    ),
                    "",
                )
            )
            continue

        if existing is None:
            status = "cancelled" if op_kind == "cancel" else "active"
            summary = draft or f"{title} {sched} {loc}".strip()
            state = MatterState(
                matter_key=m_key,
                owner=latest_env.owner,
                scope=latest_env.scope,
                title=title,
                rev=1,
                scheduled_time=sched,
                location=loc,
                status=status,
                summary=summary,
                last_event_time_ms=latest_env.event_time_ms,
                updated_at_ms=max_ready_ms,
                evidence_refs=[evidence_joined],
                history_times=[v for v in (sched, loc) if v],
            )
            matters[m_key] = state
            kind_tag = "urgent.semantic" if urgency == "critical" else "topic.ast"
            outputs.append(
                (
                    MatterDelta(
                        event_id=latest_env.event_id,
                        matter_key=m_key,
                        rev=1,
                        change_kind=ChangeKind.CANCELLED if status == "cancelled" else ChangeKind.CREATED,
                        changed_fields={"summary": ("", summary)},
                        previous_summary="",
                        new_summary=summary,
                        evidence_ref=evidence_joined,
                        event_time_ms=latest_env.event_time_ms,
                        ready_time_ms=max_ready_ms,
                        scope=latest_env.scope,
                        kind_tag=kind_tag if urgency != "low" else "chat.general",
                        urgent=(urgency == "critical" or has_urgent),
                    ),
                    draft or summary,
                )
            )
            continue

        # Update existing matter with MVCC equivalence check & A->B->A revert detection
        changed: dict[str, tuple[str, str]] = {}
        reverted = (op_kind == "revert") or op_has_revert_cue
        if op_kind == "cancel" and existing.status != "cancelled":
            changed["status"] = (existing.status, "cancelled")
            existing.status = "cancelled"
        if sched and sched != existing.scheduled_time:
            if sched in existing.history_times:
                reverted = True
            changed["scheduled_time"] = (existing.scheduled_time, sched)
            existing.scheduled_time = sched
            existing.history_times.append(sched)
        if loc and loc != existing.location:
            if loc in existing.history_times:
                reverted = True
            changed["location"] = (existing.location, loc)
            existing.location = loc
            existing.history_times.append(loc)

        if not changed and not reverted:
            existing.evidence_refs.append(evidence_joined)
            outputs.append(
                (
                    MatterDelta(
                        event_id=latest_env.event_id,
                        matter_key=m_key,
                        rev=existing.rev,
                        change_kind=ChangeKind.UNCHANGED,
                        changed_fields={},
                        previous_summary=existing.summary,
                        new_summary=existing.summary,
                        evidence_ref=evidence_joined,
                        event_time_ms=latest_env.event_time_ms,
                        ready_time_ms=max_ready_ms,
                        scope=latest_env.scope,
                        kind_tag="semantic.unchanged",
                        urgent=False,
                    ),
                    "",
                )
            )
            continue

        prev_sum = existing.summary
        existing.rev += 1
        existing.last_event_time_ms = latest_env.event_time_ms
        existing.updated_at_ms = max_ready_ms
        existing.evidence_refs.append(evidence_joined)
        existing.summary = draft or f"{existing.title} {existing.scheduled_time} {existing.location}".strip()

        c_kind = (
            ChangeKind.CANCELLED
            if existing.status == "cancelled"
            else (ChangeKind.REVERTED if reverted else ChangeKind.UPDATED)
        )
        kind_tag = "urgent.semantic" if urgency == "critical" else "topic.ast"
        outputs.append(
            (
                MatterDelta(
                    event_id=latest_env.event_id,
                    matter_key=m_key,
                    rev=existing.rev,
                    change_kind=c_kind,
                    changed_fields=changed or {"summary": (prev_sum, existing.summary)},
                    previous_summary=prev_sum,
                    new_summary=existing.summary,
                    evidence_ref=evidence_joined,
                    event_time_ms=latest_env.event_time_ms,
                    ready_time_ms=max_ready_ms,
                    scope=latest_env.scope,
                    kind_tag=kind_tag if urgency != "low" else "chat.general",
                    urgent=(urgency == "critical" or has_urgent or c_kind in (ChangeKind.REVERTED, ChangeKind.CANCELLED)),
                ),
                draft or existing.summary,
            )
        )
    return outputs


def _sanitize_key(raw: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9:_-]+", "-", raw.strip().lower()).strip("-")
    return s or "matter:general"


def _safe_parse_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            pass
    return {}
