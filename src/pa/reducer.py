"""L1 low-value noise filter and L2 cross-modal MatterReducer with version & out-of-order protection."""

from __future__ import annotations

import re
from collections.abc import Iterable

from pa.schema import ChangeKind, MatterDelta, MatterState, Modality, SignalEnvelope

_ACK_PATTERNS = re.compile(
    r"^\s*(收到|好的|好滴|明白|了解|ok|okay|\+1|1+|👌|👍|收到谢谢|好的收到)[！!。.~～\s]*$",
    re.IGNORECASE,
)

_CN_DIGITS = str.maketrans("零一二两三四五六七八九", "01223456789")
_DIGIT_TIME_RE = re.compile(r"(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)(?!\d)")
_SPOKEN_TIME_RE = re.compile(
    r"(?<!\d)(\d{1,2}|[零一二两三四五六七八九十]{1,3})\s*[点點]"
    r"(?:\s*(半|\d{1,2}|[零一二三四五六七八九十]{1,3})\s*分?)?"
)
_PERIOD_RE = re.compile(r"(下午|傍晚|今晚|晚上|\bpm\b)|上午|早上|清晨|\bam\b|[。！？；;\n]", re.I)
_DAY_RE = re.compile(r"今天|明天|后天|(?:下周|本周|周|星期)[一二三四五六日天]")
_ROOM_RE = re.compile(
    r"([\u4e00-\u9fff]{2,6}\s*\d{1,4}\s*号(?:站台|检票口|登机口|窗口|诊室|会议室|报告厅|台|间|室|区|柜|店|厅|场)?"
    r"|(?:报告厅|会议室|展厅|诊室)\s*[A-Za-z0-9]{1,4}(?:号)?"
    r"|(?:[\u4e00-\u9fff]{1,5}楼|[A-Za-z]座)\s*\d{2,4}(?:室|会议室)?"
    r"|[A-Za-z]?\d{3}\s*会议室|线上会议|\d+\s*诊室|\d+\s*室)"
    r"(?![A-Za-z0-9:：]|\s*\d+点)"
)
_GATE_RE = re.compile(
    r"(?:[检檢减简验]票口|登机口|站台|候车口)\s*(?:已)?(?:最终改为|恢复为|恢复到|改回|变更为|调整至|调整为|改为|改到|改至|换到|变为|为|是)?"
    r"\s*([A-Za-z0-9]{1,5}(?:\s*号(?:站台|检票口|登机口))?)(?![A-Za-z0-9:：])"
)
_PLACE_RE = re.compile(
    r"(?:(?:集合地点|取件地点|取件门店|报到地点|就诊地点|试衣地点|领取地点|活动地点|地点|位置|门店)\s*[:：]?\s*(?:已)?"
    r"(?:确认在|最终改为|恢复为|变更为|调整至|调整为|改为|改到|改至|换到|移至|迁至|定在|定于|约在|设在|更新为|为|是|在)?"
    r"|改到|改至|换到|移至|迁至|确认在|设在|定在|定于|约在|挪到|改在)\s*"
    r"([\u4e00-\u9fffA-Za-z0-9_:：-]{2,22}?)(?=集合|碰面|见面|上门|举行|上课|开会|办理|领取|试衣|就诊|报到|$|[\s，,。！!；;|])"
)
_DIRECTION_RE = re.compile(
    r"(?:请到|请前往|前往|请去|请至|移步至|移步)\s*([\u4e00-\u9fffA-Za-z0-9_-]{2,16}?)"
    r"(?=领取|取表|取件|取货|试衣|报到|就诊|候车|登机|乘车|办理|集合|举行|上课|开会|参加|$|[\s，,。！!；;|])"
)
_INVALID_PLACE_RE = re.compile(r"\d+月\d+号|\d+号\d+点|(?:版本|v)\s*\d+|听比|订阅|已?同步", re.I)
_PLACE_CODE_RE = re.compile(r"(?:地点(?:为|是|改为)?|改到|在|至|at )\s*([A-Za-z0-9_-]+)(?![\w:：])", re.I)
_CANCEL_CUES = ("取消", "撤回", "不开了", "暂停本周", "cancel")
_REVERT_CUES = ("作废", "还是", "恢复", "改回", "维持原", "revert")
_REOPEN_CUES = ("重新", "恢复", "重开", "照常", "改在", "改到", "reopen", "resume")
_SCHEDULE_RE = re.compile(
    r"组会|例会|评审(?:会)?|研讨会|会议(?!室)|面试|一面|二面|排练|课程(?:答疑)?|门诊|预约|车次|列车|高铁|航班|班车|接驳车|工作坊|沙龙|讲座|答疑"
    r"|定制|集训|寄养|维修|碰头|读书会|实训|答辩|预演|取件"
    r"|(?<![a-z0-9_.-])(?:meeting|interview|rehearsal|appointment|class|train|flight)(?![a-z0-9_.-])", re.I
)
_ALERT_RE = re.compile(r"error|failed|exited|(?<![a-z])oom|killed|崩溃|异常退出|告警|故障|漏水|超限|报错|失败", re.I)
_URGENT_RE = re.compile(r"急用|加急|紧急|urgent|半小时内|尽快|立即|马上|限时|务必|急需", re.I)
_PROMO_RE = re.compile(r"优惠券|福利|满减|折扣|特惠|促销|领券|立减|抢购|返现|会员日", re.I)
_CODE_MOVE_RE = re.compile(r"[a-z]+\d+\s*改\s*([a-z]+\d+|\d+[a-z]+)(?![a-z0-9])", re.I)
_ASSIGN_RE = re.compile(
    r"改到|改至|改为|换到|移至|迁至|提前|推迟|延后|确认在|定在|定于|设在|最终改为|恢复为|重新开放|变更为|调整至|调整为|更新为"
    r"|请于|请在|窗口定在|挪到|改在"
)
_CODE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{1,3}\d{2,4})(?![A-Za-z0-9])")
_ALNUM_RE = re.compile(r"(?<![a-z0-9])(?:[a-z]+\d+|\d+[a-z]+)(?![a-z0-9])", re.I)
_CHROME_RE = re.compile(r"^(?:(?:[SU]\d{1,3}\s*[•·]\s*)|(?:(?:消息中心|实时动态|提醒|更正|通知|转发)[\s•·|:：-]*))+")
_STATUS_RE = re.compile(r"(?:提醒|更正|通知|转发)+$")


def strip_ui(text: str) -> str:
    return _CHROME_RE.sub("", text.strip())


def clean_title(title: str) -> str:
    return _STATUS_RE.sub("", strip_ui(title)).strip()


def _normalized(text: str) -> str:
    return re.sub(r"[^\u4e00-\u9fffa-z0-9]", "", clean_title(text).lower())


def _bigrams(text: str) -> set[str]:
    return {text[i:i+2] for i in range(len(text) - 1)}


def _conflicting_codes(incoming: set[str], known: set[str]) -> bool:
    # A separate short location code can coexist with a longer matter identifier.
    for a in incoming - known:
        for b in known:
            left, right = a.rstrip("0123456789"), b.rstrip("0123456789")
            if left == right or (len(left) == len(right) and len(a) == len(b)):
                return True
    return False


def _slug(value: str) -> str:
    return re.sub(r"[^\w-]+", "-", value.lower()).strip("-")


def _schedule_title(text: str, cue: re.Match[str]) -> str:
    """Keep a name/number prefix but strip dates and instructions from the entity."""
    prefix = re.split(
        r"[,，。:：|！\n•·]|本周|下周|周[一二三四五六日天]|今天|明天|上午|下午|今晚|重新确认|重新|取消|恢复|重开|照常"
        r"|通知|提醒|更正|转发|原定|刚才|您的|你的|这次|那个",
        _SPOKEN_TIME_RE.sub(" ", _DIGIT_TIME_RE.sub(" ", text[:cue.start()])),
    )[-1].strip()
    prefix = prefix.removesuffix("的").strip()
    separator = " " if prefix and cue.group().isascii() else ""
    return prefix + separator + cue.group()


def match_tracked_matter(
    text: str, known: Iterable[tuple[str, str, str]], scope: str,
) -> tuple[str, str, bool] | None:
    """Match (key, title, scope) records without guessing between tied identities."""
    lower = text.lower()
    codes = set(_CODE_RE.findall(lower))
    grams = _bigrams(_normalized(text))
    cues = list(_SCHEDULE_RE.finditer(text))
    cue = cues[0] if cues else None
    noun = cue[0].lower() if cue else ""
    nouns = {n for c in cues for n in (("一面", "面试") if c[0].lower() in ("一面", "面试") else (c[0].lower(),))}
    prefixes = [
        p for c in cues
        if (p := _normalized(_schedule_title(text, c))[:-len(c[0])])
    ]
    prefix = prefixes[0] if prefixes else ""
    identifiers = []
    ranked = []
    schedules = []
    for key, title, matter_scope in known:
        if key.startswith("thread:"):
            continue
        scoped = matter_scope == scope
        other_codes = set(_CODE_RE.findall(f"{key} {title}".lower()))
        shared = codes & other_codes
        if _conflicting_codes(codes, other_codes) or (not shared and any(c in lower for c in other_codes)):
            continue
        if shared:
            identifiers.append((key, title))
        name = _normalized(title)
        if cue and (match := next((n for n in nouns if n in name), None)):
            other_prefix = name.partition(match)[0]
            if prefixes and other_prefix and not any(
                p in other_prefix or other_prefix in p
                or (bool(_bigrams(other_prefix)) and len(_bigrams(other_prefix) & _bigrams(p)) / len(_bigrams(other_prefix)) >= 0.60)
                for p in prefixes
            ):
                continue
            if not prefixes or other_prefix in prefixes:
                schedules.append((key, title, scoped))
        if len(name) < (2 if scoped else 3):
            continue
        pairs = _bigrams(name)
        recall = len(pairs & grams) / len(pairs)
        if recall >= 0.60:
            ranked.append(((recall, scoped, len(name)), key, title))
    if identifiers:
        return *identifiers[0], len(identifiers) > 1
    if ranked:
        ranked.sort(reverse=True)
        score, key, title = ranked[0]
        return key, title, len(ranked) > 1 and ranked[1][0] == score
    if schedules:
        chosen = [m for m in schedules if m[2]] or schedules
        return chosen[0][0], chosen[0][1], len(chosen) > 1
    return None


def is_low_value_ack(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return bool(_ACK_PATTERNS.match(stripped))


def is_promotion(text: str) -> bool:
    return bool(_PROMO_RE.search(text) and not _ALERT_RE.search(text))


def _time_number(value: str) -> int:
    if value == "半":
        return 30
    tens, sep, ones = value.translate(_CN_DIGITS).partition("十")
    if not sep:
        return int(tens or 0)
    if len(tens) > 1 or len(ones) > 1 or "十" in ones:
        return -1
    return int(tens or 1) * 10 + int(ones or 0)


def extract_times(text: str, *, keep_repeats: bool = False) -> list[str]:
    """Extract normalized HH:MM times in order of appearance (supporting both digits and spoken Chinese)."""
    # Ignore HH:MM:SS log timestamps such as 09:00:01 when extracting schedule HH:MM
    scrubbed = re.sub(r"(?<!\d)\d{1,2}:\d{2}:\d{2}(?!\d)|(?:周|星期)[一二三四五六日天]", " ", text)
    hits = [*_DIGIT_TIME_RE.finditer(scrubbed), *_SPOKEN_TIME_RE.finditer(scrubbed)]
    ordered: list[str] = []
    previous = 0
    is_pm = False
    for m in sorted(hits, key=lambda hit: hit.start()):
        for period in _PERIOD_RE.finditer(scrubbed, previous, m.start()):
            is_pm = bool(period[1])
        previous = m.end()
        hh, mm = _time_number(m[1]), _time_number(m[2] or "")
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            continue
        if is_pm and 1 <= hh <= 11:
            hh += 12
        t = f"{hh:02d}:{mm:02d}"
        if keep_repeats or not ordered or ordered[-1] != t:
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
    transition = re.search(r"还是|恢复到|" + _ASSIGN_RE.pattern, cleaned)
    if transition and extract_times(cleaned[transition.end():]):
        return times[-1]
    return times[0]


def _strip_leading_time_and_particles(raw_loc: str) -> str:
    """Strip leading day/period/HH:MM prefix and trailing conversational particles when time+venue are glued."""
    s = raw_loc.strip()
    s = _DAY_RE.sub("", s, count=1).strip()
    s = re.sub(r"^(?:上午|早上|清晨|下午|傍晚|今晚|晚上)", "", s).strip()
    s = _DIGIT_TIME_RE.sub("", s, count=1).strip()
    if s == raw_loc.strip():
        m = _SPOKEN_TIME_RE.match(s)
        if m:
            s = s[m.end():].strip()
    s = re.sub(r"^(?:在|到|去|于)", "", s).strip()
    s = re.sub(r"(?:碰面|见面|上门|集合|[吧呢哈啦呀哦])+$", "", s).strip()
    return s


def extract_location(text: str) -> str | None:
    if move := _CODE_MOVE_RE.search(text):
        return move[1]
    for pattern in (_GATE_RE, _PLACE_RE, _DIRECTION_RE, _ROOM_RE, _PLACE_CODE_RE):
        for match in reversed(list(pattern.finditer(text))):
            if pattern in (_PLACE_RE, _DIRECTION_RE):
                # OCR may insert spaces between the venue, number and suffix.
                room = _ROOM_RE.match(text, match.start(1))
                if room and room.end() > match.end():
                    match = room
            location = re.sub(r"\s+", "", match[1])
            if pattern in (_PLACE_RE, _DIRECTION_RE) and extract_times(location):
                stripped = _strip_leading_time_and_particles(location)
                if len(stripped) >= 2 and not extract_times(stripped):
                    location = stripped
            elif pattern in (_PLACE_RE, _DIRECTION_RE):
                stripped = re.sub(r"(?:碰面|见面|上门|集合|[吧呢哈啦呀哦])+$", "", location)
                if len(stripped) >= 2:
                    location = stripped
            if (_INVALID_PLACE_RE.search(location) or _ASSIGN_RE.fullmatch(location)
                    or (location.isdigit() and pattern in (_PLACE_RE, _DIRECTION_RE))):
                continue
            rest = _DAY_RE.sub("", location)
            if rest and not (_PERIOD_RE.fullmatch(rest) or extract_times(location)):
                return location
    return None


def perception_confidence(env: SignalEnvelope) -> tuple[float, float]:
    return float(env.metadata.get("confidence", 1.0)), float(env.metadata.get("asr_min_confidence", 1.0))


def _assigned_code(text: str) -> str:
    assignment = _ASSIGN_RE.search(text)
    if assignment and (code := _ALNUM_RE.match(text[assignment.end():].lstrip(" ：:"))):
        return code[0]
    return ""


def is_corroborated_audio_update(
    env_or_sources: SignalEnvelope | list[SignalEnvelope], matters: dict[str, MatterState],
    key: str, op: str, sched: str, loc: str,
) -> bool:
    """Require explicit identity and independent support for a weak ASR token."""
    tracked = matters.get(key)
    if not tracked or key.startswith("thread:") or not (sched or loc):
        return False
    sources = [env_or_sources] if isinstance(env_or_sources, SignalEnvelope) else env_or_sources
    if not sources:
        return False
    identifiers = set(_CODE_RE.findall(tracked.title.lower()))
    for env in sources:
        if (env.modality != Modality.AUDIO or not perception_confidence(env)[0] >= 0.75
                or env.metadata.get("asr_rechecked")):
            return False
        text = strip_ui(env.observed_text)
        # Fuzzy title recall can bind a candidate from the digits alone.
        if identifiers and identifiers.isdisjoint(_CODE_RE.findall(text.lower())):
            return False
        match = match_tracked_matter(text, ((m.matter_key, m.title, m.scope) for m in matters.values()), env.scope)
        if not match or match[2] or match[0] != key:
            return False

    if ((not sched or sched == tracked.scheduled_time)
            and (not loc or loc == tracked.location or loc.lower() in _ALNUM_RE.findall(tracked.location.lower()))):
        return True
    if op == "revert" and ((sched and sched in tracked.history_times) or (loc and any(
        loc.lower() == h.lower() or loc.lower() in _ALNUM_RE.findall(h.lower()) for h in tracked.history_locations
    ))):
        return True
    codes = re.findall(r"[a-z0-9]{2,}", loc.lower())
    for env in sources:
        text = env.observed_text
        if sched and extract_times(text, keep_repeats=True).count(sched) >= 2:
            return True
        mentions = re.findall(r"[a-z0-9]+", text.lower())
        if any(mentions.count(code) >= 2 for code in codes):
            return True
    return False


def _pending_evidence(state: MatterState, text: str, op: str, loc: str, sched: str,
                      uncertain_cue: bool) -> str:
    """A proposed value is evidence, not permission to replace a confirmed field."""
    loc = loc or extract_location(text) or _assigned_code(text)
    sched = sched or select_effective_time(text)
    known = f"{state.matter_key} {state.title} {state.location} {state.scheduled_time}"
    known_codes = set(_ALNUM_RE.findall(known.lower()))
    changes = []
    if loc and loc != state.location and loc.lower() not in _ALNUM_RE.findall(state.location.lower()):
        changes.append(loc)
    if sched and sched != state.scheduled_time:
        changes.append(sched)
    if _ALNUM_RE.search(state.location):
        changes.extend(c for c in _ALNUM_RE.findall(text) if c.lower() not in known_codes and c not in loc)
    if not changes and (op in ("conflict", "cancel") or (
        uncertain_cue and not (loc or sched) and _ASSIGN_RE.search(text)
    )):
        changes.append(" ".join(text.split())[:80])
    return "、".join(dict.fromkeys(changes))


def apply_versioned_op(
    matters: dict[str, MatterState], sources: list[SignalEnvelope], *,
    matter_key: str, title: str, op: str, kind_tag: str,
    sched: str = "", loc: str = "", summary: str = "", urgent: bool = False,
    stage_b_confirmed: bool = False,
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
    min_conf, min_tok_conf = map(min, zip(*(perception_confidence(e) for e in sources)))
    image_only = all(e.modality == Modality.IMAGE for e in sources)
    weak = (min_conf < 0.25) if image_only else (min_conf < 0.50 or min_tok_conf < 0.35)
    if weak and state and is_corroborated_audio_update(sources, matters, matter_key, op, sched, loc):
        weak = False
        if loc and loc.lower() in _ALNUM_RE.findall(state.location.lower()):
            loc = state.location
    if state and not state.matter_key.startswith("thread:") and weak and not stage_b_confirmed:
        text = " ".join(e.observed_text for e in sources)
        candidate = _pending_evidence(state, text, op, loc, sched, min_conf < 0.50 or min_tok_conf < 0.25)
        if not candidate:
            return delta
        pending = f"低置信新证据提及 {candidate} 待核实"
        if pending == state.pending_conflict:
            return delta
        base = previous.removesuffix(" | " + state.pending_conflict)
        delta.changed_fields["pending_conflict"] = (state.pending_conflict, pending)
        state.pending_conflict = pending
        state.summary = f"{complete_summary(state, base)} | {pending}"
        state.last_event_time_ms = latest.event_time_ms
        state.updated_at_ms = ready
        state.evidence_refs.extend(ref for ref in refs if ref not in state.evidence_refs)
        state.rev += 1
        delta.rev, delta.new_summary = state.rev, state.summary
        delta.change_kind = ChangeKind.CONFLICT
        delta.needs_model_disambiguation = True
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
    if state.pending_conflict:
        if not stage_b_confirmed and min_conf < (0.25 if image_only else 0.75):
            return delta
        if stage_b_confirmed or sched or loc or op in ("cancel", "reopen") or (summary and summary != previous):
            changed["pending_conflict"] = (state.pending_conflict, "")
            state.pending_conflict = ""
    reopen = state.status == "cancelled" and op in ("upsert", "reopen", "revert") and (
        op == "reopen" or bool(sched or loc)
        or any(c in e.observed_text.lower() for e in sources for c in _REOPEN_CUES)
    )
    if op == "cancel":
        status = "cancelled"
    elif (created or stage_b_confirmed) and kind_tag in ("incident.alert", "urgent.task"):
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
        if field == "location" and value and (gate := _GATE_RE.fullmatch(old)) and gate[1] == value:
            continue
        if not value or value == old:
            continue
        if old and old not in history:
            history.append(old)
        if value in history:
            reverted = True
        changed[field] = (old, value)
        setattr(state, field, value)
        history.append(value)

    prev_event_ms = state.last_event_time_ms
    state.last_event_time_ms = latest.event_time_ms
    has_structured = bool(state.scheduled_time or state.location)
    if (not stage_b_confirmed and not created and has_structured and op != "cancel" and not sched and not loc
            and (min_conf < 0.82 or min_tok_conf < 0.35
                 or (latest.modality == Modality.AUDIO and latest.metadata.get("asr_rechecked")
                     and not _ALERT_RE.search(latest.observed_text)))):
        summary = ""
    if (not created and (matter_key.startswith("incident:") or kind_tag == "incident.alert") and op == "upsert"
            and previous and summary and summary != previous and previous not in summary
            and any(e.modality == Modality.AUDIO for e in sources)
            and (stage_b_confirmed or min_tok_conf < 0.35)
            and len(previous) + len(summary) <= 440):
        summary = f"{previous} | 补充：{summary}"
    if not changed and summary and summary != previous and (
        op == "cancel" or (
            not sched and not loc and status != "cancelled"
            and (not has_structured or latest.event_time_ms > prev_event_ms)
        )
    ):
        changed["summary"] = (previous, summary)
    if not changed:
        return delta

    state.evidence_refs.extend(ref for ref in refs if ref not in state.evidence_refs)
    state.updated_at_ms = ready
    # A partial update does not reconfirm a low-confidence field inherited from a prior revision.
    inherited = (state.location and not loc) or (state.scheduled_time and not sched)
    state.confidence = min(state.confidence, min_conf) if inherited else min_conf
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
    if status != "cancelled" and has_structured and (sched or loc):
        summary = complete_summary(state, summary)
    state.summary = summary or _format_summary(state)
    delta.rev = state.rev
    delta.new_summary = state.summary
    delta.urgent = urgent or delta.change_kind in (ChangeKind.CANCELLED, ChangeKind.REOPENED, ChangeKind.REVERTED)
    return delta


def _format_summary(state: MatterState) -> str:
    if state.status == "cancelled":
        return f"{state.title} 已取消"
    return complete_summary(state, "")


def complete_summary(state: MatterState, summary: str) -> str:
    """Keep details supplied by the source, filling in unchanged structured fields."""
    parts = [summary] if summary else []
    if state.title and state.title not in summary:
        parts.insert(0, state.title)
    if state.scheduled_time and state.scheduled_time not in summary:
        parts.append(f"时间 {state.scheduled_time}")
    if state.location and state.location not in summary:
        role = re.search(r"检票口|登机口|站台", state.summary)
        label = role[0] if role and role[0] not in state.location else "地点"
        parts.append(f"{label} {state.location}")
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

        text = strip_ui(env.observed_text)
        text_lower = text.lower()
        thread = env.subject or env.scope or "general"
        if is_promotion(text):
            return f"thread:{thread}", f"会话消息({thread})", False
        for key, title, aliases in self.domain_aliases:
            if any(a.lower() in text_lower for a in aliases):
                return key, title, False

        known = ((m.matter_key, m.title, m.scope) for m in self.matters.values())
        matched = match_tracked_matter(text, known, env.scope)
        if matched:
            return matched

        # An unnamed reassignment can refer to a single coded location in this channel.
        code = _assigned_code(text)
        if code and not _CODE_RE.search(text.split(code, 1)[0]) and not _SCHEDULE_RE.search(text):
            scoped = [m for m in self.matters.values() if m.owner == env.owner and m.scope == env.scope
                      and not m.matter_key.startswith("thread:") and _ALNUM_RE.search(m.location)]
            if len(scoped) == 1:
                return scoped[0].matter_key, scoped[0].title, False

        def new_schedule(title: str) -> tuple[str, str, bool]:
            # A generated key must not bypass a rejected identity match.
            key = f"meeting:{_slug(title)}"
            return key, title, key in self.matters

        subject = clean_title(env.subject)
        if move := _CODE_MOVE_RE.search(text):
            return new_schedule(move[0].partition("改")[0].strip())
        cue = _SCHEDULE_RE.search(text)
        mentioned_times = set(extract_times(text))
        assignment = _ASSIGN_RE.search(text)
        bound = assignment is not None and bool(mentioned_times or extract_location(text))
        # An instruction can omit the appointment name and mention a schedule noun only in the venue.
        if (bound and assignment[0] in ("请于", "请在", "窗口定在", "挪到", "改在")
                and (not cue or cue.start() > assignment.start()) and not _CODE_RE.search(text)):
            scoped = [m for m in self.matters.values() if m.scope == env.scope and m.owner == env.owner
                      and m.matter_key.startswith("meeting:")]
            if len(scoped) == 1:
                return scoped[0].matter_key, scoped[0].title, False
        if cue:
            title = _schedule_title(text, cue)
            if cue.group() in ("班车", "接驳车") and not _CODE_RE.search(title):
                code = _CODE_RE.match(text[cue.end():].lstrip(" ：:"))
                if code:
                    title = f"{code[0]} {title}"
            if title == cue.group() and subject:
                title = subject if title in subject else f"{subject} {title}"
            return new_schedule(title)

        if assignment and bound:
            title = ""
            for seg in reversed(re.split(r"[|｜\n]", text[:assignment.start()])):
                cand = _SPOKEN_TIME_RE.sub("", _DIGIT_TIME_RE.sub("", seg))
                cand = re.split(r"[,，。:：！•·]", cand)[-1]
                cand = clean_title(re.sub(r"(?:先暂|暂|已|时间|地点|位置|从|原定)+$", "", cand.strip()))
                if cand:
                    title = cand
                    break
            if title:
                return new_schedule(title)

        alert = _ALERT_RE.search(text)
        urgent = _URGENT_RE.search(text)
        if not bound and (alert or urgent):
            category = "incident" if alert else "urgent"
            if not subject:
                topic = re.sub(r"^(?:[\u4e00-\u9fff]{2,4}(?:通知|提醒|告警)[，,:：\s]*)?"
                               r"(?:请(?:马上|立即|尽快)?(?:去|到|前往)?)?", "", text)
                subject = (topic.strip("，,。！! ") or text)[:16]
            return f"{category}:{_slug(subject)}", subject, False

        reference = bound or any(c in text_lower for c in (*_REVERT_CUES, *_REOPEN_CUES, *_CANCEL_CUES))
        if reference or mentioned_times:
            has_code = _CODE_RE.search(text)
            candidates = [m for m in self.matters.values() if m.matter_key.startswith("meeting:")
                          and not (has_code and _CODE_RE.search(f"{m.matter_key} {m.title}"))]
            timed = [m for m in candidates if mentioned_times.intersection(m.history_times)]
            candidates = timed or (candidates if reference else [])
            if candidates:
                return candidates[0].matter_key, candidates[0].title, len(candidates) > 1
            if bound:
                return new_schedule(subject or env.scope)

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
        sched = select_effective_time(text) or ""
        loc = extract_location(text) or ""
        if not loc and existing and _ALNUM_RE.search(existing.location):
            loc = _assigned_code(text)
        is_schedule = not matter_key.startswith("thread:") and (
            matter_key.startswith("meeting:") or bool(_SCHEDULE_RE.search(text))
            or existing is not None
            or bool((sched or loc) and _ASSIGN_RE.search(text))
        )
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
            summary = ""
            if op == "cancel" and len(text) <= 100:
                detail = text.replace(title, "").strip(" 已，,。！!").lower()
                if detail not in _CANCEL_CUES:
                    summary = text if title in text and "取消" in text else f"{title} 已取消：{text}"
            elif not (sched or loc):
                snippet = text[-320:] if len(text) > 360 else text
                summary = snippet if title in snippet else f"{title}: {snippet}"
            elif (role_m := re.search(r"检票口|登机口|站台", text)) and loc:
                role = role_m[0]
                loc_display = loc if role in loc else f"{role} {loc}"
                parts = [title, *( [f"时间 {sched}"] if sched else [] ), loc_display]
                summary = " · ".join(parts)
            if not ambiguous:
                self._last_active_meeting_key = matter_key
        elif is_alert:
            tag = "incident.alert" if matter_key.startswith("incident:") else "urgent.task"
            snippet = text[-320:] if len(text) > 360 else text
            summary = snippet if title in snippet else f"{title}: {snippet}"
        else:
            tag = "chat.general"
            summary = text
        delta = apply_versioned_op(
            self.matters, [env], matter_key=matter_key, title=title, op=op, kind_tag=tag,
            sched=sched if is_schedule else "", loc=loc if is_schedule else "", summary=summary,
            urgent=is_schedule or is_alert or env.urgent_hint,
        )
        if is_schedule:
            if delta.change_kind == ChangeKind.UPDATED and "summary" not in delta.changed_fields:
                delta.kind_tag = "meeting.time_changed" if "scheduled_time" in delta.changed_fields else "meeting.location_changed"
            elif delta.change_kind == ChangeKind.REVERTED:
                delta.kind_tag = "meeting.time_reverted"
            else:
                delta.kind_tag += delta.change_kind.value
        return delta
