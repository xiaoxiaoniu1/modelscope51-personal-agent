"""Post-run scoring only. Runtime code must never import gold or this module."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Iterable

from pa.schema import ActionRoute, OutboxEntry


@dataclass(slots=True)
class EvaluationResult:
    critical_recall: float | None
    on_time_critical_recall: float | None
    eventual_critical_recall: float | None
    late_critical_count: int
    missed_critical_count: int
    critical_notify_latency_ms: list[int]
    wrong_fact_notifications: int
    false_interruptions: int
    false_interruption_rate: float | None
    correction_count: int
    on_time_correction_count: int
    delivered_notify_count: int
    delivered_digest_count: int
    chat_accuracy: float | None
    chat_ttft_p50_ms: int | None
    chat_first_correct_fact_p50_ms: int | None
    digest_recall: float | None


@dataclass(frozen=True, slots=True)
class Clause:
    text: str
    historical: bool


_SPLIT = re.compile(
    r"[，,；;。.!！?？\n()（）]|但是|但|不过|而是|改为|改到|改至|恢复为|变更为|调整至|调整为|"
    r"(?=现在|目前|最终|请到|现为|已恢复正常)"
)
_HISTORY = re.compile(
    r"作废|取消(?:了)?(?:此前|之前|原|改期|调整)|(?:改期|调整)(?:已)?取消|"
    r"原定|原本|原来|此前|之前|先前|刚才|旧的|^旧|不再是|不是|并非|已失效|误报|"
    r"^原(?:为|是|\s|[a-z0-9])|(?<![a-z])(?:previously|formerly|obsolete|revoked)\b"
)
_FAILURE = re.compile(
    r"失败|报错|(?<!无)异常|禁止合并|故障|告警|报警|退出|宕机|爆显存|显存不足|未通过|"
    r"\b(?:fail(?:ed|ure|ing)?|error|oom|down|crashed)\b"
)
_SUCCESS = re.compile(
    r"全部通过|测试通过|构建成功|成功|(?:已)?恢复正常|无异常|正常运行|运行正常|"
    r"\b(?:(?:all )?passed|succeeded|success(?:ful)?|resolved)\b"
)
_CANCEL = re.compile(r"取消|不开了|暂停|\bcancel(?:l)?ed\b")
_TIME = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)|[零一二两三四五六七八九十]+点半?")
_GATE = re.compile(r"(?<![a-z0-9])[a-z]\d{1,3}(?![a-z0-9])")
_ROOM = re.compile(r"\d+(?=\s*会议室)")
_PLACEHOLDER = re.compile(r"正在处理|请稍等|请稍候|已收到(?:您|你)?的?(?:提问|问题|请求)|稍后回复")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


def analyze_clauses(text: str) -> list[Clause]:
    """Keep historical values available for contradiction checks, never as positive evidence."""
    clauses = []
    for part in _SPLIT.split(_normalize(text)):
        part = part.strip()
        if not part:
            continue
        part = re.sub(r"(?:并?没有|并?未|不曾)(?:被)?取消", "照常", part)
        part = re.sub(r"(?:并?没有|并?未)(?:失败|报错|异常)", "无异常", part)
        part = re.sub(r"(?:并?没有|并?未)全部通过", "未通过", part)
        clauses.append(Clause(part, bool(_HISTORY.search(part))))
    return clauses


def _contains(text: str, value: str) -> bool:
    value = _normalize(value)
    if not value:
        return False
    if value == "异常":
        return "异常" in text.replace("无异常", "")
    if value == "fail":
        return bool(re.search(r"\bfail(?:ed|ure|ing)?\b", text))
    if value.isdigit():
        return bool(re.search(rf"(?<!\d){value}(?!\d)", text))
    if _TIME.fullmatch(value):
        return value in _TIME.findall(text)
    if value.isascii() and value.isalnum():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(value)}(?![a-z0-9])", text))
    return value in text


def _legacy_matter(item: dict, index: int) -> dict:
    """Recover fact dimensions from v1 alternatives, without consulting trace IDs or events."""
    mid = item.get("id", f"legacy-{index}")
    words = [_normalize(w) for w in item["must_contain_any"]]
    # A broad topic alone also occurs in unrelated report and lab announcements.
    if len(words) > 1 and "实验" in words:
        words.remove("实验")
    times = [w for w in words if _TIME.fullmatch(w)]
    numbers = [w for w in words if w.isdigit()]
    gates = [w for w in words if _GATE.fullmatch(w)]
    groups = [words]
    status = ""
    dimensions = []
    if times:
        groups = [times]
        dimensions.append((_TIME, times))
        if numbers:
            groups.append(numbers)
            dimensions.append((_ROOM, numbers))
        status = "active"
    elif gates or "flight" in mid.lower():
        groups = [gates or words]
        dimensions.append((_GATE, gates or words))
        words = [*words, "登机", "航班"]
        status = "active"
    elif "ci" in words or "github" in words or "ci" in mid.lower().split("-"):
        groups = [numbers or words]
        status = "failed"
    elif any(w in words for w in ("服务器", "容器", "显存", "cuda")):
        status = "alert"
    elif any(_CANCEL.fullmatch(w) for w in words):
        status = "cancelled"
    return {
        "matter_id": mid, "required_fields": groups, "effective_status": status,
        "_dimensions": dimensions, "_anchors": words,
    }


def load_gold(path: str | Path) -> dict:
    """Read the answer key only after the caller has finished replay."""
    path = Path(path)
    if path.is_dir():
        path = path / "gold.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_gold_optional(path: str | Path) -> dict:
    """Missing labels are distinct from a labelled trace with zero obligations."""
    try:
        return load_gold(path)
    except FileNotFoundError:
        return {"unscored": True}


def _groups(item: dict) -> list[list[str]]:
    groups = item.get("required_fields", [])
    if item.get("required_any"):
        groups = [*groups, item["required_any"]]
    return groups


def _anchors(item: dict) -> list[str]:
    if "_anchors" in item:
        return item["_anchors"]
    words = [w for group in _groups(item) for w in group]
    return [w for w in words if not any(p.fullmatch(_normalize(w)) for p in (_FAILURE, _SUCCESS, _CANCEL))] or words


def _contexts(clauses: list[Clause], matters: list[dict]) -> dict[str, list[Clause]]:
    """An unlabelled continuation belongs to the last explicitly mentioned subject."""
    contexts = {m["matter_id"]: [] for m in matters}
    subjects = {m["matter_id"]: _anchors(m) for m in matters}
    active = set()
    for clause in clauses:
        hits = {mid for mid, words in subjects.items() if any(_contains(clause.text, w) for w in words)}
        if hits:
            active = hits
        for mid in active:
            contexts[mid].append(clause)
    return contexts


def _verify(item: dict, clauses: list[Clause], context: list[Clause] | None = None) -> tuple[bool, bool]:
    """Return (complete and correct, contradicted). Missing evidence alone is not a false claim."""
    subject = clauses if context is None else context
    focus = [c.text for c in subject if not c.historical]
    groups = _groups(item)
    missing = [g for g in groups if not any(_contains(c, w) for c in focus for w in g)]
    revoked = any(c.historical and _contains(c.text, w) for g in missing for w in g for c in subject)
    forbidden = any(
        _contains(c.text, w) for c in clauses if not c.historical for w in item.get("forbidden_fields", [])
    )
    wrong_value = any(
        value not in allowed for pattern, allowed in item.get("_dimensions", [])
        for c in focus for value in pattern.findall(c)
    )
    if revoked or forbidden or wrong_value:
        return False, True

    status = {item.get("effective_status"), item.get("polarity"), item.get("expected_final_state", {}).get("status")}
    expects_failure = bool(status & {"failed", "failure", "alert"})
    expects_success = bool(status & {"success", "passed", "resolved"})
    cancelled = any(_CANCEL.search(c) for c in focus)
    if "active" in status and cancelled:
        return False, True
    if "cancelled" in status and not cancelled:
        return False, any("照常" in c or "正常举行" in c for c in focus)
    if expects_failure or expects_success:
        failures = [bool(_FAILURE.search(c)) for c in focus]
        successes = [bool(_SUCCESS.search(c)) for c in focus]
        wanted, opposite = (failures, successes) if expects_failure else (successes, failures)
        if any(bad and not good for good, bad in zip(wanted, opposite)):
            return False, True
        if not any(wanted):
            return False, False
    return not missing and bool(groups or focus), False


def _actual_ms(entry: dict) -> int:
    return entry["delivered_ms"] if entry.get("delivered_ms") is not None else entry.get("created_ms", 0)


def _forbidden(entry: dict, rules: list[dict]) -> bool:
    visible = [entry["content"], *entry.get("evidence_refs", [])]
    return any(
        _actual_ms(entry) >= rule.get("after_ms", 0)
        and any(_normalize(k) in _normalize(s) for s in visible for k in rule["keywords"])
        for rule in rules
    )


def _p50(values: list[int]) -> int | None:
    return int(median(values)) if values else None


def _score_chat(expected: list[dict], replies: list[dict]) -> tuple[float | None, int | None, int | None]:
    qa = [r for r in replies if not r.get("is_policy_update") and r.get("query_kind") != "policy"]
    if not qa:
        return None, None, None
    answers = {item["chat_id"]: item for item in expected}
    correct = set()
    ttfts, facts = [], []
    for reply in qa:
        text = reply.get("reply", "")
        if not text.strip() or _PLACEHOLDER.search(text):
            continue
        ttft = reply.get("ttft_ms")
        if ttft is None and reply.get("first_token_ms") is not None and "asked_ms" in reply:
            ttft = reply["first_token_ms"] - reply["asked_ms"]
        if ttft is not None:
            ttfts.append(max(0, ttft))
        if not answers:
            continue
        cid = reply["chat_id"]
        if cid not in answers or cid in correct or not _verify(answers[cid], analyze_clauses(text))[0]:
            continue
        correct.add(cid)
        # No first-fact timestamp can be inferred from a first token or final answer.
        if reply.get("first_correct_fact_ms") is not None:
            facts.append(max(0, reply["first_correct_fact_ms"] - reply.get("asked_ms", 0)))
    return len(correct) / len(answers) if answers else None, _p50(ttfts), _p50(facts)


def evaluate_run(
    gold: dict | str | Path | None, outbox: Iterable[dict | OutboxEntry], chat_replies: Iterable = ()
) -> EvaluationResult:
    """Score each matter once at its first valid user-visible delivery, regardless of outbox order."""
    if gold is not None and not isinstance(gold, dict):
        gold = load_gold(gold)
    entries = [e if isinstance(e, dict) else asdict(e) for e in outbox]
    delivered = [e for e in entries if e["status"] == "delivered"]
    notifies = [e for e in delivered if e["route"] == ActionRoute.NOTIFY]
    digest_entries = [e for e in delivered if e["route"] == ActionRoute.DIGEST]
    replies = [r if isinstance(r, dict) else asdict(r) for r in chat_replies]
    if gold is None or gold.get("unscored") is True:
        _, ttft, _ = _score_chat([], replies)
        return EvaluationResult(
            critical_recall=None, on_time_critical_recall=None, eventual_critical_recall=None,
            late_critical_count=0, missed_critical_count=0, critical_notify_latency_ms=[],
            wrong_fact_notifications=0, false_interruptions=0, false_interruption_rate=None,
            correction_count=0, on_time_correction_count=0,
            delivered_notify_count=len(notifies), delivered_digest_count=len(digest_entries),
            chat_accuracy=None, chat_ttft_p50_ms=ttft, chat_first_correct_fact_p50_ms=None,
            digest_recall=None,
        )

    expected = gold.get("expected_matters")
    if expected is None:
        expected = [_legacy_matter(m, i) for i, m in enumerate(gold.get("required_notifications", []))]
    matters = [m for m in expected if m.get("expected_action", "notify") == "notify"]
    digests = [analyze_clauses(e["content"]) for e in digest_entries]
    matched, needs_correction = set(), set()
    latencies = []
    wrong = false = corrections = on_time_corrections = 0
    for entry in sorted(notifies, key=_actual_ms):
        actual = _actual_ms(entry)
        clauses = analyze_clauses(entry["content"])
        contexts = _contexts(clauses, matters)
        candidates, contradictions = [], set()
        for matter in matters:
            mid = matter["matter_id"]
            ok, conflict = _verify(matter, clauses, contexts[mid] if len(matters) > 1 else None)
            if conflict:
                contradictions.add(mid)
            if not ok:
                continue
            if actual < matter.get("earliest_valid_time_ms", 0):
                needs_correction.add(mid)
                continue
            if all(ref in entry.get("evidence_refs", []) for ref in matter.get("evidence_requirements", [])):
                candidates.append(matter)

        # Validate the entire interruption before granting any of its component credits.
        groups = {m["allowed_merge_group"] for m in candidates if m.get("allowed_merge_group")}
        if contradictions:
            wrong += 1
            needs_correction.update(contradictions)
        if contradictions or not candidates or len(groups) > 1 or _forbidden(entry, gold.get("forbidden_notifications", [])):
            false += 1
            continue

        corrected = []
        for matter in candidates:
            mid = matter["matter_id"]
            deadline = matter.get("delivery_deadline_ms")
            on_time = deadline is None or actual <= deadline
            if mid in needs_correction or (entry.get("is_correction") and mid not in matched):
                corrected.append(on_time)
                needs_correction.discard(mid)
            if mid not in matched:
                matched.add(mid)
                if on_time:
                    latencies.append(max(0, actual - matter.get("earliest_valid_time_ms", 0)))
        if corrected:
            corrections += 1
            on_time_corrections += int(all(corrected))

    total = len({m["matter_id"] for m in matters})
    recall = len(latencies) / total if total else 1.0
    chat_accuracy, ttft, fact = _score_chat(gold.get("expected_chat_answers", []), replies)
    items = gold.get("expected_digest_items", [])
    covered = sum(any(_verify(item, clauses)[0] for clauses in digests) for item in items)
    return EvaluationResult(
        critical_recall=recall, on_time_critical_recall=recall,
        eventual_critical_recall=len(matched) / total if total else 1.0,
        late_critical_count=len(matched) - len(latencies), missed_critical_count=total - len(matched),
        critical_notify_latency_ms=latencies, wrong_fact_notifications=wrong, false_interruptions=false,
        false_interruption_rate=false / len(notifies) if notifies else 0.0,
        correction_count=corrections, on_time_correction_count=on_time_corrections,
        delivered_notify_count=len(notifies), delivered_digest_count=len(digests),
        chat_accuracy=chat_accuracy, chat_ttft_p50_ms=ttft, chat_first_correct_fact_p50_ms=fact,
        digest_recall=covered / len(items) if items else None,
    )


_CJK_ALNUM_SPACE = re.compile(
    r"(?<=[\u4e00-\u9fff])\s+(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])\s+(?=[\u4e00-\u9fff])"
)


def normalize_cjk_alnum_spacing(text: str) -> str:
    return _CJK_ALNUM_SPACE.sub("", text)


def _spacing_item(item: dict) -> dict:
    """Copy only match strings. IDs, provenance and status codes stay exact."""
    result = item.copy()
    if "required_fields" in item:
        result["required_fields"] = [
            [normalize_cjk_alnum_spacing(s) for s in group] for group in item["required_fields"]
        ]
    for key in ("required_any", "forbidden_fields", "must_contain_any", "keywords"):
        if key in item:
            result[key] = [normalize_cjk_alnum_spacing(s) for s in item[key]]
    return result


def evaluate_run_spacing_diagnostic(
    gold: dict | str | Path | None, outbox: Iterable[dict | OutboxEntry], chat_replies: Iterable = ()
) -> EvaluationResult:
    """Run the strict scorer on copies with CJK/ASCII boundary whitespace removed."""
    if gold is not None and not isinstance(gold, dict):
        gold = load_gold(gold)
    if gold is None or gold.get("unscored") is True:
        return evaluate_run(gold, outbox, chat_replies)
    key = gold.copy()
    for section in ("expected_matters", "required_notifications", "expected_chat_answers",
                    "expected_digest_items", "forbidden_notifications"):
        if gold.get(section):
            key[section] = [_spacing_item(item) for item in gold[section]]
    entries = [dict(e) if isinstance(e, dict) else asdict(e) for e in outbox]
    for entry in entries:
        if entry["status"] == "delivered":
            entry["content"] = normalize_cjk_alnum_spacing(entry["content"])
    replies = [dict(r) if isinstance(r, dict) else asdict(r) for r in chat_replies]
    for reply in replies:
        reply["reply"] = normalize_cjk_alnum_spacing(reply.get("reply", ""))
    return evaluate_run(key, entries, replies)


@dataclass(slots=True)
class SemanticDiagnosticReport:
    strict_eventual_recall: float | None = None
    spacing_eventual_recall: float | None = None
    format_only_notify_miss_count: int = 0
    strict_chat_accuracy: float | None = None
    spacing_chat_accuracy: float | None = None
    format_only_chat_miss_count: int = 0
    contradictory_chat_ids: list[str] = field(default_factory=list)
    contradictory_chat_count: int = 0
    non_contradictory_strict_chat_accuracy: float | None = None
    non_contradictory_spacing_chat_accuracy: float | None = None
    digest_claimed_evidence_count: int = 0
    expected_digest_count: int = 0
    strict_digest_body_covered: int = 0
    spacing_digest_body_covered: int = 0
    claimed_but_uncovered_digest_ids: list[str] = field(default_factory=list)


def _matched_notify_ids(gold: dict, entries: list[dict], *, spacing: bool) -> set[str]:
    """Recover identities, since net recall deltas can hide simultaneous gains and losses."""
    expected = gold.get("expected_matters")
    forbidden = gold.get("forbidden_notifications", [])
    if expected is None:
        expected = [_legacy_matter(_spacing_item(m) if spacing else m, i)
                    for i, m in enumerate(gold.get("required_notifications", []))]
    elif spacing:
        expected = [_spacing_item(m) for m in expected]
    if spacing:
        forbidden = [_spacing_item(r) for r in forbidden]
    matters = [m for m in expected if m.get("expected_action", "notify") == "notify"]
    matched = set()
    for entry in entries:
        if entry["status"] != "delivered" or entry["route"] != ActionRoute.NOTIFY:
            continue
        if spacing:
            entry = dict(entry, content=normalize_cjk_alnum_spacing(entry["content"]))
        if _forbidden(entry, forbidden):
            continue
        clauses = analyze_clauses(entry["content"])
        contexts = _contexts(clauses, matters)
        candidates = []
        for matter in matters:
            context = contexts[matter["matter_id"]] if len(matters) > 1 else None
            ok, conflict = _verify(matter, clauses, context)
            if conflict:
                break  # A contradiction invalidates the entire merged interruption.
            if (ok and _actual_ms(entry) >= matter.get("earliest_valid_time_ms", 0)
                    and all(ref in entry.get("evidence_refs", []) for ref in matter.get("evidence_requirements", []))):
                candidates.append(matter)
        else:
            groups = {m["allowed_merge_group"] for m in candidates if m.get("allowed_merge_group")}
            if len(groups) <= 1:
                matched.update(m["matter_id"] for m in candidates)
    return matched


_ABSENCE = re.compile(
    r"未在快照中?提供|(?P<snapshot>快照中?未(?:包含|提供|记录))|"
    r"(?:没有|暂无|无).{0,12}?(?:记录|时间|地点|位置|信息)|"
    r"(?:时间|地点|位置|信息|记录)(?:并)?未(?:提供|记录|给出)"
)
_SECONDARY_ATTRIBUTE = re.compile(
    r"结束时间|截止时间|持续时间|时长|联系方式|联系电话|联系人|费用|价格|新的?(?:变动|变更|变化)"
)


def _denies_answer(text: str, answer: dict) -> bool:
    """Check explicit absence in its own clause, independently of uncertainty elsewhere."""
    fields = [w for group in _groups(answer) for w in group]
    for clause in analyze_clauses(text):
        match = _ABSENCE.search(clause.text)
        if clause.historical or not match:
            continue
        # A named object after the verb limits the denial to that attribute.
        part = clause.text[match.end():].strip() if match["snapshot"] else clause.text
        if (match["snapshot"] and part and not re.search(r"时间|几点|地点|位置|领取|取件|记录|信息|安排", part)
                and not any(_contains(part, w) for w in fields)):
            continue
        secondary = _SECONDARY_ATTRIBUTE.search(part)
        if secondary and not any(secondary.group() in w for w in fields):
            part = _SECONDARY_ATTRIBUTE.sub("", part)
            if not re.search(r"时间|几点|地点|位置|领取|取件", part):
                continue
        time = re.search(r"时间|几点", part)
        place = re.search(r"地点|位置", part)
        if time and not place and not any(_TIME.search(_normalize(w)) or "时间" in w for w in fields):
            continue
        if place and not time and all(_TIME.fullmatch(_normalize(w)) for w in fields):
            continue
        return True
    return False


def evaluate_run_semantic_diagnostics(
    gold: dict | str | Path | None, outbox: Iterable[dict | OutboxEntry], chat_replies: Iterable = ()
) -> SemanticDiagnosticReport:
    """Post-run attribution only. Keep both original scores and their denominators intact."""
    if gold is not None and not isinstance(gold, dict):
        gold = load_gold(gold)
    if gold is None or gold.get("unscored") is True:
        return SemanticDiagnosticReport()

    entries = [e if isinstance(e, dict) else asdict(e) for e in outbox]
    replies = [r if isinstance(r, dict) else asdict(r) for r in chat_replies]
    strict = evaluate_run(gold, entries, replies)
    spacing = evaluate_run_spacing_diagnostic(gold, entries, replies)
    report = SemanticDiagnosticReport(
        strict_eventual_recall=strict.eventual_critical_recall,
        spacing_eventual_recall=spacing.eventual_critical_recall,
        strict_chat_accuracy=strict.chat_accuracy,
        spacing_chat_accuracy=spacing.chat_accuracy,
    )
    if strict.missed_critical_count:
        report.format_only_notify_miss_count = len(
            _matched_notify_ids(gold, entries, spacing=True) - _matched_notify_ids(gold, entries, spacing=False)
        )

    answers = {a["chat_id"]: a for a in gold.get("expected_chat_answers", [])}
    exact_ids, spaced_ids, contradictory = set(), set(), set()
    for reply in replies:
        cid = reply.get("chat_id")
        if cid not in answers:
            continue
        answer = answers[cid]
        text = reply.get("reply", "")
        normalized = dict(reply, reply=normalize_cjk_alnum_spacing(text))
        exact = _score_chat([answer], [reply])[0]
        spaced = _score_chat([_spacing_item(answer)], [normalized])[0]
        if exact:
            exact_ids.add(cid)
        if spaced:
            spaced_ids.add(cid)
        if (exact or spaced) and _denies_answer(text, answer):
            contradictory.add(cid)
    report.format_only_chat_miss_count = len(spaced_ids - exact_ids)
    report.contradictory_chat_ids = [cid for cid in answers if cid in contradictory]
    report.contradictory_chat_count = len(contradictory)
    if strict.chat_accuracy is not None:
        report.non_contradictory_strict_chat_accuracy = len(exact_ids - contradictory) / len(answers)
        report.non_contradictory_spacing_chat_accuracy = len(spaced_ids - contradictory) / len(answers)

    digests = [e for e in entries if e["status"] == "delivered" and e["route"] == ActionRoute.DIGEST]
    refs = {ref for entry in digests for ref in entry.get("evidence_refs", [])}
    bodies = [analyze_clauses(e["content"]) for e in digests]
    spaced_bodies = [analyze_clauses(normalize_cjk_alnum_spacing(e["content"])) for e in digests]
    items = gold.get("expected_digest_items", [])
    report.digest_claimed_evidence_count = len(refs)
    report.expected_digest_count = len(items)
    for i, item in enumerate(items):
        spaced_item = _spacing_item(item)
        covered = any(_verify(item, clauses)[0] for clauses in bodies)
        spaced_covered = any(_verify(spaced_item, clauses)[0] for clauses in spaced_bodies)
        report.strict_digest_body_covered += int(covered)
        report.spacing_digest_body_covered += int(spaced_covered)
        required = item.get("evidence_requirements", [])
        if not (covered or spaced_covered) and refs and (not required or refs.intersection(required)):
            report.claimed_but_uncovered_digest_ids.append(item.get("matter_id") or f"digest_item_{i}")
    return report
