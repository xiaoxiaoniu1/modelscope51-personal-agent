"""L1 low-value noise filter and L2 cross-modal MatterReducer with version & out-of-order protection."""

from __future__ import annotations

import re

from pa.schema import ChangeKind, MatterDelta, MatterState, Modality, SignalEnvelope

_ACK_PATTERNS = re.compile(
    r"^\s*(收到|好的|好滴|明白|了解|ok|okay|\+1|1+|👌|👍|收到谢谢|好的收到)[！!。.~～\s]*$",
    re.IGNORECASE,
)

_CN_TIME_MAP = {
    "八点半": "08:30",
    "八点": "08:00",
    "九点半": "09:30",
    "九点": "09:00",
    "十点半": "10:30",
    "十点": "10:00",
    "十一点半": "11:30",
    "十一点": "11:00",
    "两点半": "14:30",
    "十四点半": "14:30",
    "两点": "14:00",
    "三点半": "15:30",
    "十五点半": "15:30",
    "三点": "15:00",
    "四点半": "16:30",
    "四点": "16:00",
    "十六点": "16:00",
}

_DIGIT_TIME_RE = re.compile(r"(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)(?!\d)")
_ROOM_RE = re.compile(
    r"(科研楼\s*\d{3}(?:会议室)?|[A-Za-z]?\d{3}\s*会议室|会议室\s*[A-Za-z0-9]+|线上(?:腾讯)?会议|腾讯会议(?:\s*\d{6,9})?)"
)
_CANCEL_CUES = ("取消", "不开了", "暂停本周")
_REVERT_CUES = ("作废", "还是", "恢复", "改回", "维持原")
_MEETING_CUES = ("组会", "会议", "例会", "评审会", "一面", "二面", "面试", "那个会", "开会")

_TOPIC_ALIASES: list[tuple[str, str, tuple[str, ...]]] = [
    ("meeting:group-weekly", "组会", ("组会", "周一组会", "本周例会")),
    ("meeting:interview", "实习一面", ("一面", "二面", "实习面试", "研发实习", "Agent实习", "腾讯会议")),
    ("meeting:review", "评审会", ("评审会", "方案评审")),
    (
        "incident:server-3090",
        "3090服务器告警",
        ("3090", "CUDA", "out of memory", "爆显存", "共享盘", "gpu-node3"),
    ),
    (
        "incident:docker-container",
        "容器服务告警",
        ("omnidesk-postgres", "Exited (137)", "OOMKilled", "容器告警", "数据库容器异常"),
    ),
    ("urgent:advisor", "导师急事", ("导师私聊", "消融实验对比表")),
    ("urgent:delivery", "生鲜快递急取", ("顺丰冷链", "生鲜快递", "冰袋快化")),
]


def is_low_value_ack(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return bool(_ACK_PATTERNS.match(stripped))


def extract_times(text: str) -> list[str]:
    """Extract normalized HH:MM times in order of appearance (supporting both digits and spoken Chinese)."""
    # Ignore HH:MM:SS log timestamps such as 09:00:01 when extracting schedule HH:MM
    scrubbed = re.sub(r"\b\d{1,2}:\d{2}:\d{2}\b", " ", text)
    hits: list[tuple[int, str]] = []
    for m in _DIGIT_TIME_RE.finditer(scrubbed):
        hh = int(m.group(1))
        mm = int(m.group(2))
        hits.append((m.start(), f"{hh:02d}:{mm:02d}"))

    occupied: list[tuple[int, int]] = []
    for phrase in sorted(_CN_TIME_MAP, key=len, reverse=True):
        norm = _CN_TIME_MAP[phrase]
        start = 0
        while True:
            idx = scrubbed.find(phrase, start)
            if idx == -1:
                break
            end = idx + len(phrase)
            if not any(not (end <= s or idx >= e) for s, e in occupied):
                occupied.append((idx, end))
                hits.append((idx, norm))
            start = end
    hits.sort(key=lambda x: x[0])
    ordered: list[str] = []
    for _, t in hits:
        if not ordered or ordered[-1] != t:
            ordered.append(t)
    return ordered


def select_effective_time(text: str) -> str | None:
    """Pick the effective target time when both old/revoked time and new time appear in one sentence."""
    # Strip parenthetical historical remarks like "（原定 10:00）" before picking effective time
    cleaned = re.sub(r"[（(][^）)]*原定[^）)]*[）)]", "", text)
    times = extract_times(cleaned)
    if not times:
        return None
    if len(times) == 1:
        return times[0]
    for cue in ("还是", "改到", "改至", "改为", "调整至", "调整为", "恢复到", "恢复为", "定在", "定于"):
        pos = cleaned.rfind(cue)
        if pos != -1:
            tail_times = extract_times(cleaned[pos:])
            if tail_times:
                return tail_times[-1]
    return times[0]


def extract_location(text: str) -> str | None:
    m = _ROOM_RE.search(text)
    if not m:
        return None
    loc = re.sub(r"\s+", "", m.group(1))
    if loc.startswith("腾讯会议"):
        return "线上会议"
    return loc


class MatterReducer:
    """Maintains the Active Matter Working Set and folds multimodal observations into versioned deltas."""

    def __init__(self, initial_matters: list[MatterState] | None = None) -> None:
        self.matters: dict[str, MatterState] = {}
        self._last_frame_hash_by_source: dict[str, str] = {}
        self._last_active_meeting_key: str | None = None
        for m in initial_matters or []:
            if m.scheduled_time and m.scheduled_time not in m.history_times:
                m.history_times.append(m.scheduled_time)
            self.matters[m.matter_key] = m
            if m.matter_key.startswith("meeting:"):
                self._last_active_meeting_key = m.matter_key

    def active_working_set_summary(self) -> str:
        tracked = [m for m in self.matters.values() if not m.matter_key.startswith("thread:")]
        if not tracked:
            return "(当前无活跃事项)"
        lines = []
        for m in tracked:
            loc = f" @ {m.location}" if m.location else ""
            time_part = f" {m.scheduled_time}" if m.scheduled_time else ""
            lines.append(
                f"- [{m.matter_key} rev={m.rev}] {m.title}{time_part}{loc} | {m.summary} "
                f"(status={m.status}, acks={m.ack_count}, evidence={','.join(m.evidence_refs[-2:]) or 'init'})"
            )
        return "\n".join(lines)

    def resolve_matter(self, env: SignalEnvelope) -> tuple[str, str, bool]:
        """Resolve (matter_key, title, ambiguous) via explicit IDs, topic aliases, or working-set back-reference."""
        explicit_key = env.metadata.get("matter_key")
        if isinstance(explicit_key, str) and explicit_key:
            existing = self.matters.get(explicit_key)
            return explicit_key, (existing.title if existing else explicit_key), False

        text = env.observed_text
        text_lower = text.lower()
        for key, title, aliases in _TOPIC_ALIASES:
            if any(a.lower() in text_lower for a in aliases):
                return key, title, False

        mentioned_times = set(extract_times(text))
        has_schedule_cue = any(c in text for c in _MEETING_CUES) or any(c in text for c in _REVERT_CUES)
        if has_schedule_cue or mentioned_times:
            candidates: list[MatterState] = []
            for m in self.matters.values():
                if not m.matter_key.startswith("meeting:"):
                    continue
                known_times = set(m.history_times) | ({m.scheduled_time} if m.scheduled_time else set())
                if mentioned_times & known_times or has_schedule_cue:
                    candidates.append(m)
            if len(candidates) == 1:
                return candidates[0].matter_key, candidates[0].title, False
            if len(candidates) > 1:
                candidates.sort(key=lambda c: c.last_event_time_ms, reverse=True)
                return candidates[0].matter_key, candidates[0].title, True

        thread = env.subject or env.scope or "general"
        return f"thread:{thread}", f"会话消息({thread})", False

    def apply(self, env: SignalEnvelope) -> MatterDelta:
        text = env.observed_text.strip()

        # L1-a: Two-tier image frame-hash deduplication (covers both pixel SHA match and OCR semantic hash match)
        if env.modality == Modality.IMAGE and env.frame_hash:
            prev_hash = self._last_frame_hash_by_source.get(env.source)
            if prev_hash == env.frame_hash:
                key = self._last_active_meeting_key or f"screen:{env.source}"
                rev = self.matters[key].rev if key in self.matters else 0
                return MatterDelta(
                    event_id=env.event_id,
                    matter_key=key,
                    rev=rev,
                    change_kind=ChangeKind.NOISE_FOLDED,
                    changed_fields={},
                    previous_summary="",
                    new_summary="静止或无文字变化截图已折叠",
                    evidence_ref=env.evidence_ref or env.event_id,
                    event_time_ms=env.event_time_ms,
                    ready_time_ms=env.ready_time_ms,
                    scope=env.scope,
                    kind_tag="screen.unchanged",
                )
            self._last_frame_hash_by_source[env.source] = env.frame_hash

        # L1-b: Empty VAD silence audio or high-frequency group chat ack storm ("收到", "+1", "好的")
        if not text or (env.modality == Modality.TEXT and is_low_value_ack(text)):
            target_key = self._last_active_meeting_key or f"thread:{env.scope}"
            if target_key in self.matters and text:
                self.matters[target_key].ack_count += 1
                rev = self.matters[target_key].rev
            else:
                rev = 0
            return MatterDelta(
                event_id=env.event_id,
                matter_key=target_key,
                rev=rev,
                change_kind=ChangeKind.NOISE_FOLDED,
                changed_fields={},
                previous_summary="",
                new_summary="静音段或群聊附和已折叠",
                evidence_ref=env.evidence_ref or env.event_id,
                event_time_ms=env.event_time_ms,
                ready_time_ms=env.ready_time_ms,
                scope=env.scope,
                kind_tag="noise.folded",
            )

        matter_key, title, ambiguous = self.resolve_matter(env)
        evidence = env.evidence_ref or f"{env.source}#{env.event_id}"

        # Structured incident / urgent alert matter (e.g. 3090 OOM, Docker exited, Advisor DM, Cold-chain delivery)
        if matter_key.startswith(("incident:", "urgent:")):
            kind_prefix = "incident.alert" if matter_key.startswith("incident:") else "urgent.task"
            state = self.matters.get(matter_key)
            if state is None:
                state = MatterState(
                    matter_key=matter_key,
                    owner=env.owner,
                    scope=env.scope,
                    title=title,
                    rev=1,
                    status="alert",
                    summary=f"{title}: {text[:220]}",
                    last_event_time_ms=env.event_time_ms,
                    updated_at_ms=env.ready_time_ms,
                    evidence_refs=[evidence],
                )
                self.matters[matter_key] = state
                return MatterDelta(
                    event_id=env.event_id,
                    matter_key=matter_key,
                    rev=1,
                    change_kind=ChangeKind.CREATED,
                    changed_fields={"status": ("", "alert")},
                    previous_summary="",
                    new_summary=state.summary,
                    evidence_ref=evidence,
                    event_time_ms=env.event_time_ms,
                    ready_time_ms=env.ready_time_ms,
                    scope=env.scope,
                    kind_tag=kind_prefix,
                    urgent=True,
                )
            # Subsequent cross-modal confirmation of the same active incident folds into existing rev!
            if evidence not in state.evidence_refs:
                state.evidence_refs.append(evidence)
            return MatterDelta(
                event_id=env.event_id,
                matter_key=matter_key,
                rev=state.rev,
                change_kind=ChangeKind.UNCHANGED,
                changed_fields={},
                previous_summary=state.summary,
                new_summary=state.summary,
                evidence_ref=evidence,
                event_time_ms=env.event_time_ms,
                ready_time_ms=env.ready_time_ms,
                scope=env.scope,
                kind_tag=f"{kind_prefix}_dup",
                urgent=False,
            )

        # General discussion / non-meeting notification item
        if not matter_key.startswith("meeting:"):
            state = self.matters.get(matter_key)
            if state is None:
                state = MatterState(
                    matter_key=matter_key,
                    owner=env.owner,
                    scope=env.scope,
                    title=title,
                    rev=1,
                    summary=text,
                    last_event_time_ms=env.event_time_ms,
                    updated_at_ms=env.ready_time_ms,
                    evidence_refs=[evidence],
                )
                self.matters[matter_key] = state
                change_kind = ChangeKind.CREATED
                prev_sum = ""
            elif state.summary == text:
                change_kind = ChangeKind.UNCHANGED
                prev_sum = state.summary
            else:
                prev_sum = state.summary
                state.rev += 1
                state.summary = text
                state.last_event_time_ms = max(state.last_event_time_ms, env.event_time_ms)
                state.updated_at_ms = env.ready_time_ms
                state.evidence_refs.append(evidence)
                change_kind = ChangeKind.UPDATED
            return MatterDelta(
                event_id=env.event_id,
                matter_key=matter_key,
                rev=state.rev,
                change_kind=change_kind,
                changed_fields={"summary": (prev_sum, text)} if change_kind != ChangeKind.UNCHANGED else {},
                previous_summary=prev_sum,
                new_summary=text,
                evidence_ref=evidence,
                event_time_ms=env.event_time_ms,
                ready_time_ms=env.ready_time_ms,
                scope=env.scope,
                kind_tag="chat.general",
                urgent=env.urgent_hint,
            )

        # Structured meeting / interview schedule state machine
        self._last_active_meeting_key = matter_key
        new_time = select_effective_time(text)
        new_loc = extract_location(text)
        is_cancel = any(c in text for c in _CANCEL_CUES) and not any(r in text for r in _REVERT_CUES)

        state = self.matters.get(matter_key)
        if state is None:
            sched = new_time or ""
            loc = new_loc or ""
            status = "cancelled" if is_cancel else "active"
            summary = self._format_meeting_summary(title, sched, loc, status)
            state = MatterState(
                matter_key=matter_key,
                owner=env.owner,
                scope=env.scope,
                title=title,
                rev=1,
                scheduled_time=sched,
                location=loc,
                status=status,
                summary=summary,
                last_event_time_ms=env.event_time_ms,
                updated_at_ms=env.ready_time_ms,
                evidence_refs=[evidence],
                history_times=[sched] if sched else [],
            )
            self.matters[matter_key] = state
            kind_tag = "meeting.cancelled" if is_cancel else "meeting.created"
            return MatterDelta(
                event_id=env.event_id,
                matter_key=matter_key,
                rev=1,
                change_kind=ChangeKind.CANCELLED if is_cancel else ChangeKind.CREATED,
                changed_fields={"status": ("", status), "scheduled_time": ("", sched)},
                previous_summary="",
                new_summary=summary,
                evidence_ref=evidence,
                event_time_ms=env.event_time_ms,
                ready_time_ms=env.ready_time_ms,
                scope=env.scope,
                kind_tag=kind_tag,
                urgent=True,
                needs_model_disambiguation=ambiguous,
            )

        # Out-of-order stale evidence check
        if env.event_time_ms < state.last_event_time_ms:
            return MatterDelta(
                event_id=env.event_id,
                matter_key=matter_key,
                rev=state.rev,
                change_kind=ChangeKind.STALE_IGNORED,
                changed_fields={},
                previous_summary=state.summary,
                new_summary=state.summary,
                evidence_ref=evidence,
                event_time_ms=env.event_time_ms,
                ready_time_ms=env.ready_time_ms,
                scope=env.scope,
                kind_tag="meeting.stale",
                urgent=False,
            )

        prev_summary = state.summary
        changed: dict[str, tuple[str, str]] = {}
        reverted = False

        if is_cancel and state.status != "cancelled":
            changed["status"] = (state.status, "cancelled")
            state.status = "cancelled"
        elif not is_cancel and any(r in text for r in _REVERT_CUES) and state.status == "cancelled":
            changed["status"] = ("cancelled", "active")
            state.status = "active"
            reverted = True

        if new_time and new_time != state.scheduled_time:
            if new_time in state.history_times:
                reverted = True
            changed["scheduled_time"] = (state.scheduled_time, new_time)
            state.scheduled_time = new_time
            state.history_times.append(new_time)

        if new_loc and new_loc != state.location:
            # Normalize e.g. "科研楼201会议室" vs "201会议室" only if room digits actually changed
            old_digits = re.findall(r"\d{3}", state.location)
            new_digits = re.findall(r"\d{3}", new_loc)
            if not (old_digits and old_digits == new_digits):
                changed["location"] = (state.location, new_loc)
                state.location = new_loc

        if not changed:
            if evidence not in state.evidence_refs:
                state.evidence_refs.append(evidence)
            return MatterDelta(
                event_id=env.event_id,
                matter_key=matter_key,
                rev=state.rev,
                change_kind=ChangeKind.UNCHANGED,
                changed_fields={},
                previous_summary=prev_summary,
                new_summary=state.summary,
                evidence_ref=evidence,
                event_time_ms=env.event_time_ms,
                ready_time_ms=env.ready_time_ms,
                scope=env.scope,
                kind_tag="meeting.duplicate",
                urgent=False,
            )

        state.rev += 1
        state.last_event_time_ms = env.event_time_ms
        state.updated_at_ms = env.ready_time_ms
        state.evidence_refs.append(evidence)
        state.summary = self._format_meeting_summary(
            state.title, state.scheduled_time, state.location, state.status
        )

        if state.status == "cancelled":
            change_kind = ChangeKind.CANCELLED
            kind_tag = "meeting.cancelled"
        elif reverted:
            change_kind = ChangeKind.REVERTED
            kind_tag = "meeting.time_reverted"
        elif "scheduled_time" in changed:
            change_kind = ChangeKind.UPDATED
            kind_tag = "meeting.time_changed"
        else:
            change_kind = ChangeKind.UPDATED
            kind_tag = "meeting.location_changed"

        return MatterDelta(
            event_id=env.event_id,
            matter_key=matter_key,
            rev=state.rev,
            change_kind=change_kind,
            changed_fields=changed,
            previous_summary=prev_summary,
            new_summary=state.summary,
            evidence_ref=evidence,
            event_time_ms=env.event_time_ms,
            ready_time_ms=env.ready_time_ms,
            scope=env.scope,
            kind_tag=kind_tag,
            urgent=True,
            needs_model_disambiguation=ambiguous,
        )

    @staticmethod
    def _format_meeting_summary(title: str, sched: str, loc: str, status: str) -> str:
        if status == "cancelled":
            return f"{title} 已取消"
        parts = [title]
        if sched:
            parts.append(f"时间 {sched}")
        if loc:
            parts.append(f"地点 {loc}")
        return " · ".join(parts)
