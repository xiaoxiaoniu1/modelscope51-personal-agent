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
    r"([\u4e00-\u9fff]{1,5}楼\s*\d{3}(?:会议室)?|[A-Za-z]?\d{3}\s*会议室|会议室\s*[A-Za-z0-9]+|线上会议)"
)
_CANCEL_CUES = ("取消", "不开了", "暂停本周", "cancel")
_REVERT_CUES = ("作废", "还是", "恢复", "改回", "维持原", "revert")
_REOPEN_CUES = ("重新", "恢复", "重开", "照常", "改在", "改到", "reopen", "resume")
_SCHEDULE_RE = re.compile(
    r"组会|例会|评审会|研讨会|会议(?!室)|面试|一面|二面|排练|课程|门诊|预约|车次|列车|航班"
    r"|(?<![a-z])(?:meeting|interview|rehearsal|appointment|class|train|flight)(?![a-z])", re.I
)
_ALERT_RE = re.compile(r"error|failed|exited|(?<![a-z])oom|killed|崩溃|异常退出|告警|故障|漏水|超限|报错|失败", re.I)
_URGENT_RE = re.compile(r"急用|加急|紧急|urgent", re.I)


def _slug(value: str) -> str:
    return re.sub(r"[^\w-]+", "-", value.lower()).strip("-")


def _schedule_title(text: str, cue: re.Match[str]) -> str:
    """Keep a name/number prefix but strip dates and instructions from the entity."""
    prefix = re.split(
        r"[,，。:：|！\n]|本周|下周|周[一二三四五六日天]|今天|明天|上午|下午|今晚|重新确认|重新|取消|恢复|重开|照常|通知",
        _DIGIT_TIME_RE.sub(" ", text[:cue.start()]),
    )[-1].strip()
    prefix = prefix.removesuffix("的").strip()
    separator = " " if prefix and cue.group().isascii() else ""
    return prefix + separator + cue.group()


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
    is_pm = bool(re.search(r"下午|傍晚|今晚|晚上", scrubbed))
    for m_num in re.finditer(r"(?<!\d)([0-2]?\d)\s*[点點](?:(半)|([0-5]?\d)\s*分?)?", scrubbed):
        hh = int(m_num.group(1))
        if hh > 23:
            continue
        if is_pm and 1 <= hh <= 11:
            hh += 12
        mm = 30 if m_num.group(2) else (int(m_num.group(3)) if m_num.group(3) else 0)
        occupied.append((m_num.start(), m_num.end()))
        hits.append((m_num.start(), f"{hh:02d}:{mm:02d}"))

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
    if m:
        return re.sub(r"\s+", "", m[1])
    m = re.search(r"(?:地点(?:为|是|改为)?|改到|在|至|at )\s*([A-Za-z0-9_-]+)(?![\w:：])", text, re.I)
    return m[1] if m else None


def apply_versioned_op(
    matters: dict[str, MatterState], sources: list[SignalEnvelope], *,
    matter_key: str, title: str, op: str, kind_tag: str,
    sched: str = "", loc: str = "", summary: str = "", urgent: bool = False,
) -> MatterDelta:
    """Apply one bound operation. Only its own sources advance the watermark."""
    latest = max(sources, key=lambda e: e.event_time_ms)
    ready = max(e.ready_time_ms for e in sources)
    refs = [e.evidence_ref or e.event_id for e in sources]
    state = matters.get(matter_key)
    previous = state.summary if state else ""
    delta = MatterDelta(
        event_id=latest.event_id, matter_key=matter_key, rev=state.rev if state else 0,
        change_kind=ChangeKind.UNCHANGED, changed_fields={}, previous_summary=previous,
        new_summary=previous, evidence_ref=latest.evidence_ref or latest.event_id,
        event_time_ms=latest.event_time_ms, ready_time_ms=ready, scope=latest.scope,
        kind_tag=kind_tag, source_event_ids=[e.event_id for e in sources], evidence_refs=refs,
    )
    if state and latest.event_time_ms < state.last_event_time_ms:
        delta.change_kind = ChangeKind.STALE_IGNORED
        return delta
    if op == "conflict":
        delta.change_kind = ChangeKind.CONFLICT
        delta.needs_model_disambiguation = True
        return delta

    created = state is None
    if state is None:
        state = MatterState(matter_key, latest.owner, latest.scope, title, rev=0)
        matters[matter_key] = state
    changed = delta.changed_fields
    reopen = state.status == "cancelled" and op in ("upsert", "reopen", "revert") and (
        op == "reopen" or bool(sched or loc)
        or any(c in e.observed_text.lower() for e in sources for c in _REOPEN_CUES)
    )
    if op == "cancel":
        status = "cancelled"
    elif created and kind_tag in ("incident.alert", "urgent.task"):
        status = "alert"
    else:
        status = "active" if reopen else state.status
    if created or status != state.status:
        changed["status"] = ("" if created else state.status, status)
        state.status = status

    reverted = op == "revert"
    for field, value, history in (
        ("scheduled_time", sched, state.history_times),
        ("location", loc, state.history_locations),
    ):
        old = getattr(state, field)
        if not value or value == old:
            continue
        if old and old not in history:
            history.append(old)
        if value in history:
            reverted = True
        changed[field] = (old, value)
        setattr(state, field, value)
        history.append(value)

    state.evidence_refs.extend(ref for ref in refs if ref not in state.evidence_refs)
    state.last_event_time_ms = latest.event_time_ms
    state.updated_at_ms = ready
    if not changed and not sched and not loc and summary and summary != previous and status != "cancelled":
        changed["summary"] = (previous, summary)
    if not changed:
        return delta

    if status == "cancelled":
        delta.change_kind = ChangeKind.CANCELLED
    elif created:
        delta.change_kind = ChangeKind.CREATED
    elif reopen:
        delta.change_kind = ChangeKind.REOPENED
    elif reverted:
        delta.change_kind = ChangeKind.REVERTED
    else:
        delta.change_kind = ChangeKind.UPDATED
    state.rev += 1
    state.summary = summary or _format_summary(state)
    delta.rev = state.rev
    delta.new_summary = state.summary
    delta.urgent = urgent or delta.change_kind in (ChangeKind.CANCELLED, ChangeKind.REOPENED, ChangeKind.REVERTED)
    return delta


def _format_summary(state: MatterState) -> str:
    if state.status == "cancelled":
        return f"{state.title} 已取消"
    parts = [state.title]
    if state.scheduled_time:
        parts.append(f"时间 {state.scheduled_time}")
    if state.location:
        parts.append(f"地点 {state.location}")
    return " · ".join(parts)


class MatterReducer:
    """Maintains the Active Matter Working Set and folds multimodal observations into versioned deltas."""

    def __init__(
        self, initial_matters: list[MatterState] | None = None,
        domain_aliases: list[tuple[str, str, tuple[str, ...]]] | None = None,
    ) -> None:
        self.domain_aliases = domain_aliases or []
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
                f"(status={m.status}, acks={m.ack_count})"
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
        for key, title, aliases in self.domain_aliases:
            if any(a.lower() in text_lower for a in aliases):
                return key, title, False

        cue = _SCHEDULE_RE.search(text)
        if cue:
            title = _schedule_title(text, cue)
            if title == cue.group():
                candidates = [
                    m for m in self.matters.values()
                    if cue.group().lower() in m.title.lower() and not m.matter_key.startswith("thread:")
                ]
                if candidates:
                    scoped = [m for m in candidates if m.scope == env.scope]
                    chosen = scoped if len(scoped) == 1 and len(candidates) == 1 else candidates
                    if len(scoped) == 1 and len({m.title for m in candidates}) == 1:
                        chosen = scoped
                    return chosen[0].matter_key, chosen[0].title, len(chosen) > 1
                if env.subject:
                    title = env.subject if title in env.subject else f"{env.subject} {title}"
            else:
                candidates = [m for m in self.matters.values() if _slug(m.title) == _slug(title)]
                if candidates:
                    return candidates[0].matter_key, candidates[0].title, len(candidates) > 1
            return f"meeting:{_slug(title)}", title, False

        alert = _ALERT_RE.search(text)
        urgent = _URGENT_RE.search(text)
        if alert or urgent:
            category = "incident" if alert else "urgent"
            subject = env.subject or env.source
            return f"{category}:{_slug(subject)}", subject, False

        mentioned_times = set(extract_times(text))
        if mentioned_times or any(c in text_lower for c in (*_REVERT_CUES, *_REOPEN_CUES, *_CANCEL_CUES)):
            candidates = [m for m in self.matters.values() if m.matter_key.startswith("meeting:")]
            timed = [m for m in candidates if mentioned_times.intersection(m.history_times)]
            candidates = timed or candidates
            if candidates:
                return candidates[0].matter_key, candidates[0].title, len(candidates) > 1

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
                    source_event_ids=[env.event_id],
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
                source_event_ids=[env.event_id],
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
        existing = self.matters.get(matter_key)
        is_schedule = matter_key.startswith("meeting:") or bool(_SCHEDULE_RE.search(text))
        if existing and (existing.location or existing.scheduled_time or existing.status == "cancelled"):
            is_schedule = True
        is_alert = matter_key.startswith(("incident:", "urgent:"))
        op = "upsert"
        if ambiguous:
            op = "conflict"
        elif not matter_key.startswith("thread:"):
            if any(c in text.lower() for c in _CANCEL_CUES) and not any(c in text for c in _REVERT_CUES):
                op = "cancel"
            elif any(c in text.lower() for c in _REVERT_CUES):
                op = "revert"

        if is_schedule:
            tag = "meeting."
            if not ambiguous:
                self._last_active_meeting_key = matter_key
        elif is_alert:
            tag = "incident.alert" if matter_key.startswith("incident:") else "urgent.task"
        else:
            tag = "chat.general"
        delta = apply_versioned_op(
            self.matters, [env], matter_key=matter_key, title=title, op=op, kind_tag=tag,
            sched=(select_effective_time(text) or "") if is_schedule else "",
            loc=(extract_location(text) or "") if is_schedule else "",
            summary="" if is_schedule else (f"{title}: {text[:220]}" if is_alert else text),
            urgent=is_schedule or is_alert or env.urgent_hint,
        )
        if is_schedule:
            if delta.change_kind == ChangeKind.UPDATED:
                delta.kind_tag = "meeting.time_changed" if "scheduled_time" in delta.changed_fields else "meeting.location_changed"
            elif delta.change_kind == ChangeKind.REVERTED:
                delta.kind_tag = "meeting.time_reverted"
            else:
                delta.kind_tag += delta.change_kind.value
        return delta
