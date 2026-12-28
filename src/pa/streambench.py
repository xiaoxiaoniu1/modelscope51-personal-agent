"""PA-StreamBench text adapters. Keep source data and generated streams outside Git."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import fields
from datetime import datetime
from pathlib import Path

from pa import evaluator, replay
from pa.schema import ChatTurn, SignalEnvelope

AMI_SHA256 = "214c40433a118eba1d6caf986b3fa5bcb690eb725203997a8c7f31b3840e5594"
PITCH_SHA256 = "02684a4355eb3bf716fe157a66330d2241233504ebe630b8870f263e08a14471"
AMI_LICENSE = "GPL-3.0 repository; upstream README requests academic citation"
PITCH_LICENSE = "MIT"
LOADS = (3, 17, 29)
AmiRow = tuple[bytes, int, bytes, bytes]
Window = tuple[bytes, int]
Groups = dict[str, list[tuple[int, str, str]]]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check(path: Path, expected: str) -> None:
    if _sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def ami(path: Path) -> list[AmiRow]:
    """Read four columns in file order without extracting or executing the dump."""
    _check(path, AMI_SHA256)
    pattern = re.compile(rb"\('([^']+)', \d+, (-?\d+), -?\d+, '([^']*)', (\d+),")
    rows = []
    with zipfile.ZipFile(path) as archive, archive.open("elton_notifications.sql") as data:
        for line in data:
            if line.startswith(b"("):
                match = pattern.match(line)
                if not match:
                    raise ValueError("Unexpected AmI record")
                uid, nid, app, second = match.groups()
                rows.append((uid, int(second), nid, app))
    if len(rows) != 176195:
        raise ValueError("Unexpected AmI row count")
    return rows


def windows(rows: Iterable[AmiRow]) -> dict[Window, list[int]]:
    by_user: dict[Window, list[int]] = defaultdict(list)
    for user, second, _, _ in rows:
        by_user[user, second // 300].append(second % 300)
    # Stable chronological order, including repeated notifications at the same second.
    return {key: sorted(times) for key, times in by_user.items()}


def timing(rows: Iterable[AmiRow]) -> dict:
    bins = windows(rows)
    sizes = sorted(map(len, bins.values()))
    return {
        "rows": sum(sizes), "users": len({user for user, _ in bins}),
        "nonempty_user_5min": len(sizes),
        "quantile_nearest_rank": {
            str(p): sizes[math.ceil(len(sizes) * p / 100) - 1] for p in (50, 90, 95, 99, 100)
        },
        "at_least": {
            str(k): dict(windows=sum(n >= k for n in sizes), rows=sum(n for n in sizes if n >= k),
                         users=len({u for (u, _), v in bins.items() if len(v) >= k}))
            for k in (75, 210, 420)
        },
    }


def pitch(path: Path) -> tuple[Groups, list[dict]]:
    _check(path, PITCH_SHA256)
    records = json.loads(path.read_bytes())
    conversations = {}
    for item in records:
        turns = item["turns"]
        if conversations.setdefault(item["conversation_id"], turns) != turns:
            raise ValueError("Inconsistent PITCH transcript")
    groups = {
        key: [(t["turn_number"], t["speaker"], t["text"]) for t in turns]
        for key, turns in conversations.items()
    }
    return groups, records


def pitch_summary(path: Path) -> dict:
    groups, records = pitch(path)
    votes = [r["ground_truth"] for r in records]
    multi = [v["acceptable_windows"] for v in votes if v["n_place"] >= 2]
    return dict(
        source_sha256=PITCH_SHA256, license=PITCH_LICENSE,
        conversations=len(groups), turns=sum(map(len, groups.values())),
        candidate_items=len(records), annotations=sum(len(r["individual_annotations"]) for r in records),
        both_show_and_dont_show=sum(bool(v["n_dns"] and v["n_place"]) for v in votes),
        two_or_more_show=len(multi),
        no_common_turn_among_show_voters=sum(max(a for a, _ in w) > min(b for _, b in w) for w in multi),
    )


# Frame the flat JSON arrays on bytes. Hashing needs the entire file, but the JSON
# decoder must never receive speaker/text from a future turn. Ignore brackets in strings.
_JSON_STRING = rb'"(?:[^"\\]++|\\.)*"'
_GROUP = re.compile(rb"\s*(" + _JSON_STRING + rb")\s*:\s*\[")
_ROW = re.compile(rb'\s*(\[\s*(\d+)\s*,(?:[^"\[\]]++|' + _JSON_STRING + rb')*\])\s*([,\]])')
_END = re.compile(rb"\s*([,}])")


def _context_prefixes(data: bytes, cutoffs: dict[str, int] | None) -> Groups:
    data = data.strip()
    if not data.startswith(b"{") or not data.endswith(b"}"):
        raise ValueError("Expected GroupAssistBench contexts object")
    groups: Groups = {}
    pos = 1
    while header := _GROUP.match(data, pos):
        group = json.loads(header[1])
        if group in groups:
            raise ValueError("Duplicate group")
        limit = None
        if cutoffs is not None:
            limits = [v for k, v in cutoffs.items() if k.startswith(group + "-")]
            if not limits:
                raise ValueError("Missing cutoff for a group")
            limit = min(limits)
        prefix: list[tuple[int, str, str]] = []
        groups[group] = prefix
        pos = header.end()
        while True:
            row = _ROW.match(data, pos)
            if not row:
                empty = re.compile(rb"\s*\]").match(data, pos)
                if pos != header.end() or not empty:
                    raise ValueError("Malformed contexts array")
                pos = empty.end()
                break
            turn = int(row[2])
            contiguous = turn == prefix[-1][0] + 1 if prefix else turn in (0, 1)
            if not contiguous or (limit is not None and turn >= limit):
                limit = 0  # Never resume a prefix after a gap or the first withheld turn.
            else:
                record = json.loads(row[1])
                if len(record) != 3 or not isinstance(record[2], str):
                    raise ValueError("Expected [turn, speaker, text]")
                prefix.append((turn, str(record[1]), record[2]))
            pos = row.end()
            if row[3] == b"]":
                break
        end = _END.match(data, pos)
        if not end:
            raise ValueError("Malformed contexts object")
        pos = end.end()
        if end[1] == b"}" and pos == len(data):
            return groups
    raise ValueError("Malformed GroupAssistBench contexts")


def load_tencent(path: Path, cutoffs: Path | None = None) -> tuple[Groups, dict]:
    if cutoffs is None:
        names = [path.name.replace("contexts.json", "cutoffs.json"), "cutoffs.json"]
        cutoffs = next((p for name in names if (p := path.with_name(name)) != path and p.is_file()), None)
    limits = json.loads(cutoffs.read_bytes()) if cutoffs else None
    if cutoffs and (not isinstance(limits, dict) or any(type(v) is not int or v < 0 for v in limits.values())):
        raise ValueError("Expected nonnegative integer cutoffs")
    data = path.read_bytes()
    groups = _context_prefixes(data, limits)
    return groups, dict(
        license="CC BY-NC 4.0", semi_synthetic=True, source_sha256=hashlib.sha256(data).hexdigest(),
        cutoff_enforced=cutoffs is not None, cutoffs_sha256=_sha(cutoffs) if cutoffs else None,
        groups=len(groups), prefix_turns=sum(map(len, groups.values())),
        eligible_groups={str(n): sum(len(g) >= n for g in groups.values()) for n in LOADS},
    )


def audit_public(*, ami_path: Path | None = None, pitch_path: Path | None = None,
                 tencent: Path | None = None, cutoffs: Path | None = None) -> dict:
    stats = {}
    if ami_path:
        rows = ami(ami_path)
        stats["ami_raw"] = dict(timing(rows), source_sha256=AMI_SHA256, license=AMI_LICENSE)
        stats["ami_collapse_same_user_second_nid_app_sensitivity"] = timing(dict.fromkeys(rows))
    if pitch_path:
        stats["pitch"] = pitch_summary(pitch_path)
    if tencent:
        _, stats["tencent"] = load_tencent(tencent, cutoffs)
    return stats


def _rank(value: object) -> str:
    return hashlib.sha256(("pa51-20261225-" + str(value)).encode()).hexdigest()


def _save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _private_output(path: Path) -> None:
    dest = path.resolve()
    if any((parent / ".git").exists() for parent in (dest, *dest.parents)):
        raise ValueError("Keep generated streams and replay logs outside Git repositories")
    path.mkdir(mode=0o700, parents=True, exist_ok=False)


def _event(index: int, at: int, source: str, text: str) -> dict:
    return dict(event_id=f"e{index:04d}", source=source, scope="group-chat", modality="text",
                observed_text=text, evidence_ref=f"obs://{index:04d}",
                event_time_ms=at, ingest_time_ms=at, ready_time_ms=at)


def _write_trace(root: Path, trace_id: str, duration_ms: int, events: list[dict],
                 chats: list[dict], *, semi_synthetic: bool) -> None:
    folder = root / "streams" / trace_id
    folder.mkdir(parents=True)
    for name, rows in (("events", events), ("chat", chats)):
        with (folder / f"{name}.jsonl").open("x", encoding="utf-8") as dest:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=dest)
    _save(folder / "manifest.json", dict(
        trace_id=trace_id, duration_ms=duration_ms, counted_in_suite=False, initial_matters=[],
        requires_live_perception=False, unscored=True, semi_synthetic=semi_synthetic,
    ))


def prepare_public(ami_path: Path, out: Path, *, pitch_path: Path | None = None,
                   tencent: Path | None = None, cutoffs: Path | None = None,
                   n: int = 1, focus: bool = False) -> dict:
    if not 1 <= n <= 10:
        raise ValueError("Use 1 to 10 windows per load")
    if tencent is not None and pitch_path is None:
        groups, metadata = load_tencent(tencent, cutoffs)
        content = "GroupAssistBench"
    elif pitch_path is not None and tencent is None and cutoffs is None:
        groups, _ = pitch(pitch_path)
        metadata = dict(source_sha256=PITCH_SHA256, license=PITCH_LICENSE, semi_synthetic=True)
        content = "PITCH"
    else:
        raise ValueError("Select either PITCH or GroupAssistBench with optional cutoffs")
    bins = windows(ami(ami_path))
    # Reserve long prefixes first, so short conversations remain usable at lower loads.
    remaining = sorted(groups, key=_rank)
    selected = {}
    for count in reversed(LOADS):
        ids = [key for key in remaining if len(groups[key]) >= count][:n]
        keys = sorted((k for k, v in bins.items() if len(v) == count), key=_rank)[:n]
        if len(ids) != n or len(keys) != n:
            raise ValueError("Insufficient distinct prefixes or timing windows. Reduce --n")
        selected[count] = list(zip(keys, ids))
        remaining = [key for key in remaining if key not in ids]

    _private_output(out)
    entries = []
    for count in LOADS:
        for key, group in selected[count]:
            speakers: dict[str, int] = {}
            events = []
            for i, (second, (_, who, text)) in enumerate(zip(bins[key], groups[group]), 1):
                speaker = speakers.setdefault(who, len(speakers) + 1)
                events.append(_event(i, second * 1000, "im:public", f"U{speaker} · {text}"))
            chats = []
            if focus:
                chats.append(dict(chat_id="q1", at_ms=0, injected_origin="scripted_focus_probe",
                                  text="我在专注工作，普通群消息晚点汇总，只提醒与我有关的紧急改期。"))
            tid = f"t{len(entries) + 1:03d}"
            _write_trace(out, tid, 300000, events, chats, semi_synthetic=True)
            entries.append(dict(trace_id=tid, number=count, group_order_hash=_rank(group),
                                timing_order_hash=_rank(key), timing_second_resolution=True))
    index = dict(metadata, content=content, timeline="AmI 2018", timing_sha256=AMI_SHA256,
                 focus_probe=focus, unscored=True, traces=entries)
    _save(out / "index.json", index)
    return index


def prepare_diary(path: Path, out: Path) -> dict:
    doc = json.loads(path.read_bytes())
    coverage = doc["coverage"]
    if (doc["version"] != 1 or doc["duration_s"] != 1800 or coverage not in ("complete", "partial", "missing")
            or not isinstance(doc["events"], list) or (coverage == "missing" and doc["events"])):
        raise ValueError("Expected one diary v1 window")
    start = datetime.strptime(doc["date"] + " " + doc["start"], "%Y-%m-%d %H:%M")
    tid = "w" + _rank(start.isoformat())[:12]
    events, chats, mapping = [], [], {}
    for i, row in enumerate(sorted(doc["events"], key=lambda r: r["at_s"]), 1):
        source, at, text = row["source"], row["at_s"], row["text"].strip()
        action, deadline = row["action"], row.get("deadline_s")
        if not row["id"] or row["id"] in mapping or type(at) is not int or not 0 <= at < 1800:
            raise ValueError("Invalid diary ID or timestamp")
        if not text or source not in ("im", "mail", "system", "audio", "image", "chat"):
            raise ValueError("Invalid diary source or empty text")
        if (action not in ("notify", "digest", "silent_record", "ignore", "uncertain", "chat")
                or (action == "chat") != (source == "chat")):
            raise ValueError("Invalid diary action")
        if (action == "notify" or deadline is not None) and (type(deadline) is not int or deadline < 0):
            raise ValueError("Invalid diary deadline")
        # Explicit projection: no private notes, context, matter IDs, actions or deadlines.
        if source == "chat":
            chats.append(dict(chat_id=f"q{i:04d}", at_ms=at * 1000, text=text))
            mapping[row["id"]] = chats[-1]["chat_id"]
        else:
            events.append(_event(i, at * 1000, "local:" + source, text))
            mapping[row["id"]] = events[-1]["event_id"]
    _private_output(out)
    index = dict(date=doc["date"], start=doc["start"], coverage=coverage, trace_id=tid,
                 id_mapping=mapping, events=len(events), chats=len(chats))
    _save(out / "private-index.json", index)
    if coverage == "complete" and mapping:
        _write_trace(out, tid, 1800000, events, chats, semi_synthetic=False)
    return index


def stream_folders(root: Path) -> list[Path]:
    if (root / "manifest.json").is_file():
        return [root]
    if (root / "streams").is_dir():
        root = root / "streams"
    folders = sorted(p.parent for p in root.glob("*/manifest.json"))
    if not folders:
        raise ValueError("No stream manifests found")
    return folders


def _rows(path: Path, allowed: set[str], required: set[str]) -> Iterator[dict]:
    with path.open(encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            row = json.loads(line)
            if (not isinstance(row, dict) or not required <= row.keys() <= allowed
                    or any(not isinstance(row[k], str) or not row[k].strip()
                           for k in row if not k.endswith("_ms"))):
                raise ValueError(f"Invalid schema or leaked label in {path.name} line {i}")
            yield row


def validate_trace(folder: Path) -> dict:
    """Check file order before the replay loader sorts. Event time may be stale."""
    manifest = json.loads((folder / "manifest.json").read_bytes())
    allowed_manifest = {"trace_id", "duration_ms", "counted_in_suite", "requires_live_perception",
                        "initial_matters", "semi_synthetic", "unscored", "split", "label_origin",
                        "modalities", "files_sha256", "sha256"}
    if not isinstance(manifest, dict) or not manifest.keys() <= allowed_manifest:
        raise ValueError("Invalid manifest or leaked label")
    duration = manifest.get("duration_ms")
    if (type(duration) is not int or duration <= 0 or not isinstance(manifest.get("trace_id"), str)
            or not manifest["trace_id"].strip() or type(manifest.get("unscored", False)) is not bool
            or manifest.get("counted_in_suite") is not False or manifest.get("requires_live_perception") is not False
            or manifest.get("initial_matters", []) != []):
        raise ValueError("Invalid StreamBench manifest")
    event_keys = {"event_id", "source", "modality", "observed_text", "event_time_ms",
                  "ingest_time_ms", "ready_time_ms"}
    allowed = event_keys | {"evidence_ref", "scope", "owner", "subject"}
    ids: set[str] = set()
    ingest = ready = 0
    for row in _rows(folder / "events.jsonl", allowed, event_keys):
        if any(type(row[k]) is not int for k in ("event_time_ms", "ingest_time_ms", "ready_time_ms")):
            raise ValueError("Expected integer timestamps")
        event = SignalEnvelope.from_dict(row)
        if event.event_id in ids or event.modality not in ("text", "system"):
            raise ValueError("Duplicate event ID or unsupported modality")
        if (not 0 <= event.event_time_ms <= event.ingest_time_ms <= event.ready_time_ms < duration
                or event.ingest_time_ms < ingest or event.ready_time_ms < ready):
            raise ValueError("Invalid event timestamps")
        ids.add(event.event_id)
        ingest, ready = event.ingest_time_ms, event.ready_time_ms

    chat_keys = {"chat_id", "at_ms", "text"}
    chats: set[str] = set()
    last = 0
    for row in _rows(folder / "chat.jsonl", chat_keys | {"owner", "injected_origin"}, chat_keys):
        if type(row["at_ms"]) is not int or not last <= row["at_ms"] < duration:
            raise ValueError("Invalid chat timestamps")
        chat = ChatTurn.from_dict(row)
        if chat.chat_id in chats or ("injected_origin" in row and (
                row["injected_origin"] != "scripted_focus_probe" or chat.at_ms != 0)):
            raise ValueError("Duplicate chat ID or invalid focus probe")
        chats.add(chat.chat_id)
        last = chat.at_ms
    return dict(trace_id=manifest["trace_id"], events=len(ids), chats=len(chats))


METHODS = {
    "B0": ("direct", False),
    "B3": ("deterministic_no_crc", False),
    "A-fix": ("matter", False),
    "A-preroute": ("matter", True),
    "A-short": ("matter", True),
}
DEFAULT_METHODS = ("B0", "B3", "A-fix", "A-preroute")


async def replay_streams(streams: Path, out: Path, *, methods: Sequence[str] = DEFAULT_METHODS,
                         variants: dict[str, replay.ReplayVariant] | None = None,
                         local_port: int | None = None, model: str = "qwen3.5-9b") -> None:
    local = local_port is not None
    if local_port is not None and not 1 <= local_port <= 65535:
        raise ValueError("Port out of range")
    supported = METHODS if variants is None else variants
    if not methods or not set(methods) <= supported.keys() or len(set(methods)) != len(methods):
        raise ValueError("Select distinct supported methods")
    short = "enable_urgent_short_path" in inspect.signature(replay.run_replay).parameters
    if "A-short" in methods and not short:
        raise ValueError("This run_replay version does not support A-short")
    config = (dict(backend_kind="openai", base_url=f"http://127.0.0.1:{local_port}/v1",
                   model_id=model, speedup=1.0, semantic_mode="hybrid")
              if local else dict(backend_kind="mock", speedup=1000.0, semantic_mode="rule"))
    folders = stream_folders(streams)
    _private_output(out)
    with (out / "cost.jsonl").open("x", encoding="utf-8") as dest:
        for i, folder in enumerate(folders):
            validate_trace(folder)
            digest = hashlib.sha256()
            for name in ("manifest.json", "events.jsonl", "chat.jsonl"):
                digest.update(name.encode() + b"\0" + (folder / name).read_bytes())
            offset = i % len(methods)
            for method in (*methods[offset:], *methods[:offset]):
                if variants is None:
                    mode, pre = METHODS[method]
                else:
                    mode = variants[method]
                    pre = mode.enable_policy_prerouting
                manifest, events, chats, _, stats = replay.load_trace_bundle(folder, live_perception=False)
                # None delegates to the runtime's post-run reader. Never preload a key.
                unscored = manifest.get("unscored") is True or not (folder / "gold.json").is_file()
                bundle = (manifest, events, chats, {"unscored": True} if unscored else None, stats)
                if short:
                    config["enable_urgent_short_path"] = method == "A-short"
                report = await replay.run_replay(
                    folder, mode, preloaded_bundle=bundle, concurrency=1, db_path=":memory:",
                    enable_policy_prerouting=pre, dataset_hash=digest.hexdigest(),
                    max_context_tokens=600, sample_interval_ms=1000, **config,
                )
                if local and report.mock_simulated_tokens != 0:
                    raise ValueError("Mock usage detected in a real-LLM replay")
                if report.total_signals != len(events) or report.stress["duration_ms"] != manifest["duration_ms"]:
                    raise ValueError("Incomplete replay")
                quality = "UNSCORED" if report.critical_recall is None else "SCORED"
                record = dict(
                    trace=folder.name, stream_hash=digest.hexdigest(), method=method, model=report.model_id,
                    backend=config["backend_kind"], speedup=config["speedup"], quality=quality,
                    probe="local_realtime" if local else "mock_wiring_only",
                    signals=report.total_signals, chat_inputs=len(chats), preroute_hits=report.preroute_hits,
                    calls=report.llm_calls_total, tokens=report.total_tokens, cached_tokens=report.cached_tokens,
                    uncached_prompt_tokens=report.uncached_prompt_tokens, completion_tokens=report.completion_tokens,
                    server_reported_tokens=report.server_reported_tokens, estimated_tokens=report.estimated_tokens,
                    mock_simulated_tokens=report.mock_simulated_tokens,
                    duration_ms=report.stress["duration_ms"], drain_ms=report.stress["drain_ms"],
                    background_starvation_count=report.stress["background_starvation_count"],
                    max_queue_depth=max((s["queue_depth"] for s in report.stress["samples"]), default=0),
                )
                record.update((f.name, getattr(report, f.name)) for f in fields(evaluator.EvaluationResult))
                print(json.dumps(record, ensure_ascii=False), file=dest, flush=True)
