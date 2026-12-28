"""Guided JSON extraction of source-bound matter operations and user policy rules."""

from __future__ import annotations

import json
import re
from typing import Any

from pa.model import GenerationRequest, PriorityModelGateway
from pa.policy import expand_topic_keywords, parse_policy_instruction, topic_exception
from pa.reducer import (
    _ALERT_RE, _CANCEL_CUES, _CODE_RE, _DAY_RE, _REOPEN_CUES, _REVERT_CUES, _SCHEDULE_RE,
    apply_versioned_op, extract_location, extract_times, match_tracked_matter, perception_confidence,
    select_effective_time, strip_ui,
)
from pa.schema import ActionRoute, ChangeKind, MatterDelta, MatterState, Modality, PolicyException, PolicyRule, SignalEnvelope

SEMANTIC_EXTRACTOR_SYSTEM_PROMPT = (
    "你是事项状态归纳器。按时间顺序逐条提取所有独立事项的每次变更，保留同一事项的中间步骤。"
    "每个操作的source_event_ids只填写直接支持该操作的信号别名。无关信号填noop。\n"
    "新建或变更用upsert，取消用cancel，恢复原值用revert，取消后重开用reopen，无法消解的矛盾用conflict。\n"
    "低置信audio/image可能含同音误识或错字，仅当句法和上下文明确支持时间地点变更、取消、恢复或核验失败时更新，"
    "有歧义用conflict，静音和噪声用noop，不得臆造事实。\n"
    "同一事项必须沿用已有matter_key；新事项依据具体主体生成唯一短键，严禁不同主体共用同一键。"
    "notify_text写35字内中文提醒，包含事项名、最新状态及已知的时间和地点。\n"
    '仅输出合法JSON对象，包含字段operations（元素含op,source_event_ids,matter_key,title,'
    'scheduled_time,location,urgency,notify_text），不要输出多余解释。'
)

_OP_KINDS = ["upsert", "revert", "cancel", "reopen", "conflict", "noop"]
MATTER_OPS_JSON_SCHEMA: dict[str, Any] = {
    "name": "matter_graph_ops",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "operations": {
                "type": "array",
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {"type": "string", "enum": _OP_KINDS},
                        "source_event_ids": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
                        "matter_key": {"type": "string", "maxLength": 64},
                        "title": {"type": "string", "maxLength": 64},
                        "scheduled_time": {"type": "string", "maxLength": 32},
                        "location": {"type": "string", "maxLength": 64},
                        "urgency": {"type": "string", "enum": ["critical", "normal", "low"]},
                        "notify_text": {"type": "string", "maxLength": 96},
                    },
                    "required": [
                        "op",
                        "source_event_ids",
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
    "提取需要提醒的主题名词notify_topics和排除的主题excluded_topics。"
    "condition_polarity填any（不限）、failure（失败或异常）、success（成功）或cancelled（取消）。"
    "仅用户允许紧急事项例外时将allow_critical_override设为true。\n"
    '仅输出合法JSON对象：{"ttl_minutes":60,"default_route":"digest","notify_topics":[],'
    '"condition_polarity":"any","excluded_topics":[],"allow_critical_override":false}。'
)

_POLICY_ROUTES = ["notify", "digest", "silent_record", "ignore"]
POLICY_AST_JSON_SCHEMA: dict[str, Any] = {
    "name": "policy_ast",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "ttl_minutes": {"type": "integer"},
            "default_route": {"type": "string", "enum": _POLICY_ROUTES},
            "notify_topics": {"type": "array", "maxItems": 6, "items": {"type": "string"}},
            "condition_polarity": {"type": "string", "enum": ["any", "failure", "success", "cancelled"]},
            "excluded_topics": {"type": "array", "items": {"type": "string"}},
            "allow_critical_override": {"type": "boolean"},
        },
        "required": ["ttl_minutes", "default_route", "notify_topics", "condition_polarity",
                     "excluded_topics", "allow_critical_override"],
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
        max_tokens=256,
        temperature=0.0,
        json_schema=POLICY_AST_JSON_SCHEMA,
        preemptible=False,
    )
    res = await gateway.execute(req, priority_rank=0, slack_ms=200, respect_priority=True)
    obj = _safe_parse_json(res.text)
    rule = parse_policy_instruction(instruction_text, next_rev, now_ms, owner)
    if not obj:
        return rule
    ttl_min = max(1, int(obj.get("ttl_minutes") or 60))
    rule.expires_at_ms = now_ms + ttl_min * 60 * 1000
    route = obj.get("default_route")
    if route in _POLICY_ROUTES:
        rule.default_action = ActionRoute(route)
    rule.focus_keywords = expand_topic_keywords(obj.get("notify_topics") or []) or rule.focus_keywords
    rule.excluded_keywords = expand_topic_keywords(obj.get("excluded_topics") or []) or rule.excluded_keywords
    polarity = obj.get("condition_polarity")
    if not polarity or polarity == "any":
        polarity = next((e.required_polarity for e in rule.exceptions if e.required_polarity), None)
    rule.exceptions = []
    if rule.focus_keywords or polarity:
        rule.exceptions.append(topic_exception(rule.focus_keywords, polarity))
    if obj.get("allow_critical_override"):
        rule.exceptions.append(PolicyException(kind_prefix="urgent.", action=ActionRoute.NOTIFY))
    return rule


def _source_score(op: dict, env: SignalEnvelope) -> int:
    """Legacy outputs without IDs may only bind to a uniquely matching observation."""
    text = env.observed_text.lower()
    loc = (op.get("location") or "").strip().lower()
    sched = (op.get("scheduled_time") or "").strip()
    title = (op.get("title") or "").strip().lower()
    # A correction often repeats the old value in the clause it invalidates.
    current = re.sub(r"[^，,。；;]*作废", "", text)
    location_hit = bool(loc and re.search(r"(?<![a-z0-9])" + re.escape(loc) + r"(?![a-z0-9])", current))
    effective_time = select_effective_time(current) if sched else None
    time_hit = bool(sched and (sched == effective_time if effective_time else sched in current))
    score = 8 * (location_hit + time_hit)
    if title and title in text:
        score += 4
    elif title:
        title_tokens = set(re.findall(r"[a-z0-9]+", title))
        score += min(3, len(title_tokens.intersection(re.findall(r"[a-z0-9]+", text))))
    if op["op"] == "cancel":
        score += 5 * any(c in text for c in _CANCEL_CUES)
    elif op["op"] == "revert":
        score += 3 * any(c in text for c in _REVERT_CUES)
    elif op["op"] == "reopen" or (op["op"] == "upsert" and (location_hit or time_hit or not (sched or loc))):
        score += 3 * any(c in text for c in _REOPEN_CUES)
    return score


def _source_indices(op: dict, aliases: dict[str, int], batch: list[SignalEnvelope]) -> list[int]:
    ids = op.get("source_event_ids")
    if ids:
        lookup = {e.event_id: i for i, e in enumerate(batch)} | aliases
        if not isinstance(ids, list) or any(not isinstance(k, str) or k not in lookup for k in ids):
            return []
        return sorted({lookup[k] for k in ids})
    if len(batch) == 1:
        return [0]
    scores = [_source_score(op, e) for e in batch]
    best = max(scores)
    if best and scores.count(best) == 1:
        return [scores.index(best)]
    return []


async def extract_universal_matter_ops(
    gateway: PriorityModelGateway,
    trace_id: str,
    req_id: str,
    batch: list[SignalEnvelope],
    matters: dict[str, MatterState],
    active_rule: PolicyRule,
    event_alias_map: dict[str, str] | None = None,
    stats_out: dict | None = None,
    reasons_out: dict[str, str] | None = None,
) -> list[tuple[MatterDelta, str]]:
    """Bind operations to their evidence before applying them in event-time order."""
    stats = stats_out if stats_out is not None else {}
    for name in ("parse_error", "truncated_json", "explicit_noop", "unchanged", "stale_ignored", "unresolved_source"):
        stats.setdefault(name, 0)
    if not batch:
        return []
    if len(batch) > 4:
        outputs = []
        ordered = sorted(batch, key=lambda e: e.event_time_ms)
        for start in range(0, len(ordered), 3):
            outputs.extend(await extract_universal_matter_ops(
                gateway, trace_id, f"{req_id}-{start // 3 + 1}", ordered[start:start + 3],
                matters, active_rule, event_alias_map, stats, reasons_out,
            ))
        return outputs

    graph_lines = [
        f"- key={m.matter_key} | rev={m.rev} | title={m.title} | time={m.scheduled_time} "
        f"| loc={m.location} | status={m.status} | scope={m.scope}"
        + (f" | {m.pending_conflict}" if m.pending_conflict else "")
        for m in matters.values() if not m.matter_key.startswith("thread:")
    ]
    graph_str = "\n".join(graph_lines) or "(空)"
    aliases: dict[str, int] = {}
    sig_lines = []
    for i, e in enumerate(batch):
        alias = (event_alias_map or {}).get(e.event_id) or e.metadata.get("opaque_event_id")
        if not isinstance(alias, str) or not re.fullmatch(r"ev#\d+", alias) or alias in aliases:
            alias = f"ev#{i + 1:03d}"
            while alias in aliases:
                alias = f"ev#{int(alias[3:]) + 1:03d}"
        aliases[alias] = i
        confidence, minimum = perception_confidence(e)
        quality = (f" | 低置信 confidence={confidence} min={minimum} scope={e.scope}"
                   if confidence < 0.82 or minimum < 0.35 else "")
        sig_lines.append(f"- [id={alias} | mod={e.modality.value} | seq={i + 1}{quality}] {e.observed_text}")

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
        max_tokens=min(420, 140 + 95 * len(batch)),
        temperature=0.0,
        json_schema=MATTER_OPS_JSON_SCHEMA,
        preemptible=not has_urgent,
    )
    res = await gateway.execute(
        req, priority_rank=0 if has_urgent else 1, slack_ms=800 if has_urgent else 2500, respect_priority=True,
    )
    reasons = reasons_out if reasons_out is not None else {}

    def mark_unbound(reason: str) -> None:
        for e in batch:
            reasons.setdefault(e.event_id, reason)

    truncated_before = stats["truncated_json"]
    parsed = _safe_parse_json(res.text, stats)
    if not parsed:
        mark_unbound("truncated_json" if stats["truncated_json"] > truncated_before else "parse_error")
        return []
    raw_ops = parsed.get("operations")
    if not isinstance(raw_ops, list):
        stats["parse_error"] += 1
        mark_unbound("parse_error")
        return []
    if not raw_ops:
        stats["explicit_noop"] += 1
        mark_unbound("explicit_noop")
    bound = []
    for index, op in enumerate(raw_ops):
        if not isinstance(op, dict) or op.get("op") not in _OP_KINDS or (
            op["op"] != "noop" and not (op.get("matter_key") or op.get("title"))
        ) or any(
            not isinstance(op.get(field, ""), str)
            for field in ("matter_key", "title", "scheduled_time", "location", "notify_text")
        ):
            stats["parse_error"] += 1
            # A malformed operation may still identify the affected observations.
            indices = _source_indices(op, aliases, batch) if isinstance(op, dict) and op.get("source_event_ids") else []
            if indices:
                for i in indices:
                    reasons[batch[i].event_id] = "parse_error"
            else:
                mark_unbound("parse_error")
            continue
        indices = _source_indices(op, aliases, batch)
        if not indices:
            stats["unresolved_source"] += 1
            mark_unbound("unresolved_source")
            continue
        if op["op"] == "noop":
            stats["explicit_noop"] += 1
            for i in indices:
                reasons[batch[i].event_id] = "explicit_noop"
            continue
        sources = [batch[i] for i in indices]
        bound.append((max(e.event_time_ms for e in sources), indices[0], index, sources, op))

    outputs = []
    for _, _, _, sources, op in sorted(bound):
        raw_key = (op.get("matter_key") or "").strip()
        if not raw_key or any(p in raw_key.lower() for p in ("entity-slug", ":slug", "category:")):
            raw_key = f"topic:{_sanitize_key(op.get('title') or '')}"
        key = _sanitize_key(raw_key)
        if key not in matters and matters:
            probe = f"{op.get('title', '')} {op.get('notify_text', '')} {' '.join(e.observed_text for e in sources)}"
            matched = match_tracked_matter(
                probe, ((m.matter_key, m.title, m.scope) for m in matters.values()), sources[0].scope
            )
            if matched and not matched[2]:
                key = matched[0]
            elif len(sources) == 1 and sources[0].metadata.get("matter_key") in matters:
                key = sources[0].metadata["matter_key"]
        urgency = op.get("urgency")
        tag = "urgent.semantic" if urgency == "critical" else "topic.ast"
        src_text = " ".join(strip_ui(e.observed_text) for e in sources).strip()
        raw_sched = (op.get("scheduled_time") or "").strip()
        if raw_sched.isdigit() or (raw_sched and not extract_times(raw_sched) and not _DAY_RE.search(raw_sched)):
            sched = select_effective_time(src_text) or ""
        else:
            sched = raw_sched
        raw_loc = (op.get("location") or "").strip()
        other_text = " ".join(e.observed_text for e in batch if e not in sources).lower()
        if raw_loc and len(batch) > 1 and raw_loc.lower() not in src_text.lower() and raw_loc.lower() in other_text:
            loc = extract_location(src_text) or ""
        else:
            loc = raw_loc
        op_kind = op["op"]
        if op_kind == "upsert" and any(c in src_text.lower() for c in _CANCEL_CUES) and not any(
            c in src_text.lower() for c in (*_REVERT_CUES, *_REOPEN_CUES)
        ):
            op_kind = "cancel"
        summary = (op.get("notify_text") or "").strip()
        if not sched:
            summary = re.sub(r"(?:[，,；;·]\s*)?时间\s*\d{3,5}(?![\d:：点分])", "", summary).strip(" ，,；;·")
        if op_kind == "revert" and (loc or sched):
            # A draft can quote a superseded value or attach a negation to the new value.
            summary = ""
            venue = extract_location(src_text)
            if loc.isdigit() and venue and re.search(rf"(?<!\d){loc}(?!\d)", venue):
                loc = venue
        alert = op_kind == "upsert" and (
            bool(_ALERT_RE.search(summary)) or (key.startswith("incident:") and bool(summary))
        )
        # Unidentified OCR can repeat a field already confirmed by a newer observation.
        # Only use this fallback for a unique stale match, never to write a new value.
        source = sources[0]
        if (key not in matters and len(sources) == 1 and source.modality == Modality.IMAGE
                and perception_confidence(source)[0] < 0.50 and op_kind == "upsert" and not alert
                and (sched or loc) and not (_SCHEDULE_RE.search(src_text) or _CODE_RE.search(src_text))):
            repeated = [m.matter_key for m in matters.values()
                        if m.owner == source.owner and m.scope == source.scope and not m.matter_key.startswith("thread:")
                        and source.event_time_ms < m.last_event_time_ms
                        and (not sched or sched == m.scheduled_time) and (not loc or loc == m.location)]
            if len(repeated) == 1:
                key = repeated[0]
        if alert:
            # Retain a user-selected topic when a terse alert omits its channel.
            topics = [kw for kw in active_rule.focus_keywords if kw.lower() not in summary.lower()
                      and any(kw.lower() in re.findall(r"\w+", e.scope.lower()) for e in sources)]
            if topics:
                summary = f"{' '.join(topics)} · {summary}"
        confirmed = op_kind != "conflict" and bool(sched or loc or alert or op_kind in ("cancel", "reopen"))
        delta = apply_versioned_op(
            matters, sources, matter_key=key, title=(op.get("title") or key).strip(),
            op=op_kind, sched=sched, loc=loc, summary=summary,
            kind_tag="incident.alert" if alert else "chat.general" if urgency == "low" else tag,
            urgent=urgency == "critical" or any(e.urgent_hint for e in sources),
            stage_b_confirmed=confirmed,
        )
        if delta.change_kind in (ChangeKind.STALE_IGNORED, ChangeKind.UNCHANGED):
            stats[delta.change_kind.value] += 1
        # Sliced batches have distinct ledger request IDs.
        delta.draft_request_id = req_id
        outputs.append((delta, delta.new_summary if delta.changed_fields else ""))
    return outputs


def _sanitize_key(raw: str) -> str:
    return re.sub(r"[^\w:-]+", "-", raw.strip().lower()).strip("-") or "matter:general"


def _safe_parse_json(text: str, stats: dict | None = None) -> dict[str, Any]:
    start = text.find("{")
    reason = "parse_error"
    if start >= 0:
        payload = text[start:].strip()
        try:
            result, _ = json.JSONDecoder().raw_decode(payload)
            if result:
                return result
        except json.JSONDecodeError as exc:
            if exc.pos == len(payload) or exc.msg.startswith("Unterminated string"):
                reason = "truncated_json"
    if stats is not None:
        stats[reason] += 1
    return {}
