"""StreamBench uses synthetic fixtures only; no corpus download or network required."""

import asyncio
import hashlib
import json
import runpy
import zipfile
from copy import deepcopy
from dataclasses import MISSING, fields
from pathlib import Path

import pytest

from pa import evaluator, replay
from pa import streambench as sb
from pa.evaluator import evaluate_run, evaluate_run_spacing_diagnostic as diagnostic

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/streambench"
CHALLENGES = sorted((BENCH / "challenge_v1").glob("ch*"))


def delivered(text, at=100, route="notify"):
    return dict(status="delivered", route=route, delivered_ms=at, content=text)


@pytest.mark.parametrize("gold", [None, {"unscored": True}])
def test_unscored_has_operational_counts_only(gold):
    outbox = [delivered("提醒"), delivered("汇总", route="digest"), dict(status="revoked")]
    replies = [dict(reply="收到", is_policy_update=True, ttft_ms=1),
               dict(reply="已更新", query_kind="policy", ttft_ms=2),
               dict(reply="请稍等", ttft_ms=3), dict(reply=" ", ttft_ms=4)]
    expected = evaluator.EvaluationResult(None, None, None, 0, 0, [], 0, 0, None, 0, 0, 1, 1,
                                          None, None, None, None)
    assert evaluate_run(gold, iter(outbox), iter(replies)) == diagnostic(gold, outbox, replies) == expected
    replies += [dict(chat_id="a", reply="甲", asked_ms=10, first_token_ms=50),
                dict(chat_id="b", reply="乙", ttft_ms=60, first_correct_fact_ms=80)]
    expected.chat_ttft_p50_ms = 50
    assert evaluate_run(gold, outbox, replies) == expected
    assert all(f.default is f.default_factory is MISSING for f in fields(evaluator.EvaluationResult))
    assert issubclass(replay.ReplayReport, evaluator.EvaluationResult)


def test_missing_gold_is_not_a_labelled_empty_target_set(tmp_path):
    path = tmp_path / "gold.json"
    assert evaluator.load_gold_optional(path) == evaluator.load_gold_optional(tmp_path) == {"unscored": True}
    path.write_text("{}", encoding="utf-8")
    assert evaluator.load_gold_optional(tmp_path) == {}
    assert evaluate_run(tmp_path, []).critical_recall == 1
    path.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        evaluator.load_gold_optional(path)


@pytest.mark.parametrize("text,score", [
    ("54 号站台", 1), ("55 号站台", 0), ("原为 54 号站台", 0),
])
def test_spacing_diagnostic_is_separate_and_non_mutating(text, score):
    facts = dict(required_fields=[["54号站台"]])
    gold = dict(expected_matters=[dict(facts, matter_id="m")], expected_digest_items=[facts],
                expected_chat_answers=[dict(facts, chat_id="q")])
    args = gold, [delivered(text), delivered(text, route="digest")], [dict(reply=text, chat_id="q")]
    original = deepcopy(args)
    strict = evaluate_run(*args)
    result = diagnostic(*args)
    assert strict.critical_recall == strict.chat_accuracy == strict.digest_recall == 0
    assert result.critical_recall == result.chat_accuracy == result.digest_recall == score
    assert original == args and evaluate_run(*args) == strict


def test_spacing_diagnostic_keeps_deadlines_polarity_and_forbidden_values():
    assert evaluator.normalize_cjk_alnum_spacing(" 甲 乙\tA B 1 2 号， 甲 ３ ") == " 甲 乙A B 1 2号， 甲 ３ "
    matter = dict(matter_id="m", required_fields=[["机房 A"]], effective_status="failed",
                  forbidden_fields=["节点 8"], earliest_valid_time_ms=20, delivery_deadline_ms=100)
    gold = dict(expected_matters=[matter], forbidden_notifications=[dict(keywords=["机组 5"])])
    for scorer in (diagnostic, evaluate_run):
        assert scorer(gold, [delivered("机房 A核验成功")]).critical_recall == 0
    assert diagnostic(gold, [delivered("机房A核验失败", 19)]).eventual_critical_recall == 0
    assert diagnostic(gold, [delivered("机房A核验失败", 101)]).late_critical_count == 1
    assert diagnostic(gold, [delivered("机房A核验失败")]).critical_recall == 1
    for item in ("节点8", "机组5"):
        assert diagnostic(gold, [delivered("机房A核验失败，" + item)]).false_interruptions == 1


def test_ami_archive_and_sensitivity(tmp_path, monkeypatch):
    path = tmp_path / "ami.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("elton_notifications.sql", b"INVALID SQL;\n" +
                         b"('u', 0, -3, 0, 'app', 301, 0)\n" * 176194 +
                         b"('u', 0, 5, 0, 'app', 300, 0)\n")
    with pytest.raises(ValueError, match="SHA-256"):
        sb.ami(path)
    monkeypatch.setattr(sb, "AMI_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    rows = sb.ami(path)
    assert len(rows) == 176195 and rows[0] == (b"u", 301, b"-3", b"app") and rows[-1][1] == 300
    assert sb.windows(dict.fromkeys(rows)) == {(b"u", 1): [0, 1]}
    assert sb.windows(rows)[b"u", 1][:3] == [0, 1, 1]
    assert not (tmp_path / "elton_notifications.sql").exists()


def test_pitch_unique_conversations_and_closed_intersections(tmp_path, monkeypatch):
    path = tmp_path / "pitch.json"
    item = dict(conversation_id="a", turns=[dict(turn_number=1, speaker="a", text="甲")],
                individual_annotations=[{}, {}, {}])
    data = [dict(item, ground_truth=dict(n_place=2, n_dns=1, acceptable_windows=w))
            for w in ([[1, 2], [2, 3]], [[1, 2], [3, 4]])]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SHA-256"):
        sb.pitch(path)
    monkeypatch.setattr(sb, "PITCH_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    result = sb.pitch_summary(path)
    assert result["conversations"] == result["turns"] == 1
    assert result["candidate_items"] == result["both_show_and_dont_show"] == 2
    assert result["annotations"] == 6 and result["no_common_turn_among_show_voters"] == 1
    data[1]["turns"] = []
    path.write_text(json.dumps(data))
    monkeypatch.setattr(sb, "PITCH_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="Inconsistent"):
        sb.pitch(path)


def test_public_audit_inventory():
    stats = json.loads((BENCH / "public_stats.json").read_bytes())
    raw, collapse = stats["ami_raw"], stats["ami_collapse_same_user_second_nid_app_sensitivity"]
    assert (raw["rows"], raw["users"], raw["nonempty_user_5min"]) == (176195, 14, 19320)
    assert raw["quantile_nearest_rank"] == {"50": 3, "90": 17, "95": 29, "99": 122, "100": 657}
    assert collapse["rows"] == 142384
    assert collapse["quantile_nearest_rank"] == {"50": 2, "90": 12, "95": 19, "99": 103, "100": 305}
    p = stats["pitch"]
    assert (p["conversations"], p["turns"], p["candidate_items"], p["annotations"]) == (35, 2194, 384, 1091)
    assert (p["both_show_and_dont_show"], p["no_common_turn_among_show_voters"]) == (37, 55)
    assert stats["tencent"]["cutoff_enforced"] and stats["tencent"]["license"] == "CC BY-NC 4.0"


def test_tencent_minimum_cutoff_gaps_and_no_future_decoding(tmp_path, monkeypatch):
    source = tmp_path / "contexts.json"
    cut = tmp_path / "cutoffs.json"
    source.write_text(json.dumps({"g": [[0, "s", '首条 ] " ['], [1, "s", "乙"], [2, "s", "future"]],
                                  "gg": [[1, "s", "丙"], [3, "s", "future"], [2, "s", "future"]],
                                  "x": [[2, "s", "future"]]}, indent=2))
    cut.write_text(json.dumps({"g-b": 3, "gg-x": 5, "g-a": 2, "x-z": 10}))
    loads = json.loads

    def guarded(data):
        assert b"future" not in data
        return loads(data)

    monkeypatch.setattr(json, "loads", guarded)
    groups, meta = sb.load_tencent(source)
    assert groups == {"g": [(0, "s", '首条 ] " ['), (1, "s", "乙")], "gg": [(1, "s", "丙")], "x": []}
    assert meta["cutoff_enforced"] and meta["semi_synthetic"] and meta["license"] == "CC BY-NC 4.0"
    assert meta["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert sb.load_tencent(source, cut) == (groups, meta)
    cut.write_text('{"g-a": 1}')
    with pytest.raises(ValueError, match="Missing cutoff"):
        sb.load_tencent(source)


def test_tencent_without_cutoffs_discloses_no_guard(tmp_path):
    path = tmp_path / "contexts.json"
    path.write_text(json.dumps({"one": [[1, "s", "甲"]], "two": []}))
    groups, meta = sb.load_tencent(path)
    assert groups == {"one": [(1, "s", "甲")], "two": []}
    assert meta["cutoff_enforced"] is False and meta["cutoffs_sha256"] is None


@pytest.fixture
def public(tmp_path, monkeypatch):
    source = tmp_path / "contexts.json"
    source.write_text(json.dumps({
        str(n): [[i, "speaker", f"第{i}轮"] for i in range(1, n + 1)] + [[n + 1, "s", "future"]]
        for n in sb.LOADS
    }))
    (tmp_path / "cutoffs.json").write_text(json.dumps({f"{n}-q": n + 1 for n in sb.LOADS}))
    rows = [(b"u", n * 300 + i // 2, b"n", b"a") for n in sb.LOADS for i in range(n)]
    monkeypatch.setattr(sb, "ami", lambda _: rows)
    out = tmp_path / "focus"
    sb.prepare_public(tmp_path / "ami.zip", out, tencent=source, focus=True)
    return out


def test_public_pairs_no_focus_stable_ties_and_outside_git(public, tmp_path):
    source = tmp_path / "contexts.json"
    out = tmp_path / "plain"
    index = sb.prepare_public(tmp_path / "ami.zip", out, tencent=source)
    assert index["traces"] == json.loads((public / "index.json").read_bytes())["traces"]
    assert len({t["group_order_hash"] for t in index["traces"]}) == 3
    for folder, plain, n in zip(sb.stream_folders(public), sb.stream_folders(out), sb.LOADS, strict=True):
        assert sb.validate_trace(folder)["events"] == n and sb.validate_trace(plain)["chats"] == 0
        manifest, events, chats, gold, _ = replay.load_trace_bundle(folder)
        assert manifest["duration_ms"] == 300000 and manifest["unscored"] and manifest["semi_synthetic"]
        assert gold is None and not (folder / "gold.json").exists()
        assert chats[0].at_ms == 0
        assert json.loads((folder / "chat.jsonl").read_bytes())["injected_origin"] == "scripted_focus_probe"
        assert (folder / "events.jsonl").read_bytes() == (plain / "events.jsonl").read_bytes()
        assert [e.observed_text for e in events] == [f"U1 · 第{i+1}轮" for i in range(n)]
        assert [e.ready_time_ms for e in events] == [i // 2 * 1000 for i in range(n)]
    (tmp_path / ".git").touch()
    with pytest.raises(ValueError, match="outside Git"):
        sb.prepare_public(tmp_path / "ami.zip", tmp_path / "unsafe", tencent=source)
    assert not (tmp_path / "unsafe").exists()


def test_diary_projection_and_coverage(tmp_path):
    path = tmp_path / "window.json"
    doc = dict(version=1, duration_s=1800, date="2026-12-25", start="10:15", context="private",
               coverage="complete", events=[
                   dict(id="e1", at_s=1799, source="chat", text="什么时间？", action="chat", note="private"),
                   dict(id="e2", at_s=12, source="image", text="开会", matter="private", action="notify", deadline_s=8),
                   dict(id="e3", at_s=0, source="audio", text="转写", action="uncertain"),
               ])
    path.write_text(json.dumps(doc))
    out = tmp_path / "complete"
    index = sb.prepare_diary(path, out)
    folder, = sb.stream_folders(out)
    assert sb.validate_trace(folder) == dict(trace_id=index["trace_id"], events=2, chats=1)
    manifest, events, chats, _, stats = replay.load_trace_bundle(folder)
    assert not stats and manifest["unscored"] and manifest["duration_ms"] == 1800000
    assert [(e.modality, e.ready_time_ms) for e in events] == [("text", 0), ("text", 12000)]
    assert chats[0].at_ms == 1799000 and chats[0].text == "什么时间？"
    assert all(b"private" not in p.read_bytes() for p in folder.iterdir())
    doc["coverage"] = "partial"
    path.write_text(json.dumps(doc))
    sb.prepare_diary(path, tmp_path / "partial")
    assert not (tmp_path / "partial/streams").exists()
    doc["coverage"] = "missing"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        sb.prepare_diary(path, tmp_path / "missing")
    for coverage in ("missing", "complete"):
        path.write_text(json.dumps(dict(doc, events=[], coverage=coverage)))
        empty = tmp_path / ("empty-" + coverage)
        assert sb.prepare_diary(path, empty)["coverage"] == coverage
        assert not (empty / "streams").exists()


@pytest.mark.parametrize("name,changes", [
    ("events", {"ready_time_ms": 300000}), ("events", {"ingest_time_ms": -1}),
    ("events", {"event_time_ms": 1}), ("events", {"metadata": {"expected_action": "notify"}}),
    ("events", {"action": "notify"}), ("chat", {"related_matters": ["private"]}),
    ("chat", {"query_kind": "policy"}), ("chat", {"deadline_s": 8}), ("chat", {"at_ms": 300000}),
])
def test_validation_rejects_leaks_and_invalid_times(public, name, changes):
    folder = sb.stream_folders(public)[0]
    path = folder / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0].update(changes)
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        sb.validate_trace(folder)


def test_validation_checks_arrival_order_before_sort(public):
    folder = sb.stream_folders(public)[0]
    path = folder / "events.jsonl"
    path.write_text("\n".join(reversed(path.read_text().splitlines())))
    with pytest.raises(ValueError, match="timestamps"):
        sb.validate_trace(folder)


def test_validation_rejects_manifest_labels(public):
    folder = sb.stream_folders(public)[0]
    path = folder / "manifest.json"
    path.write_text(json.dumps(dict(json.loads(path.read_bytes()), expected_matters=[])))
    with pytest.raises(ValueError, match="leaked label"):
        sb.validate_trace(folder)


def test_frozen_challenge_hashes_and_inputs():
    dataset_sha = runpy.run_path(str(ROOT / "scripts/run_v2_experiments.py"))["dataset_sha"]
    assert [p.name[:4] for p in CHALLENGES] == [f"ch{i:02}" for i in range(1, 7)]
    for folder, count in zip(CHALLENGES, (8, 8, 2, 2, 3, 1), strict=True):
        assert sb.validate_trace(folder)["events"] == count
        manifest, events, chats, gold, stats = replay.load_trace_bundle(folder)
        assert gold is None and not stats and manifest["trace_id"] == folder.name
        assert manifest["split"] == "challenge_v1" and manifest["label_origin"] == "authored_frozen_probe_v1"
        assert not manifest.get("unscored") and manifest["sha256"] == dataset_sha(manifest, folder)
        assert manifest["files_sha256"] == {
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ("events.jsonl", "chat.jsonl", "gold.json")
        }
        key = evaluator.load_gold(folder)
        assert {a["chat_id"] for a in key["expected_chat_answers"]} <= {c.chat_id for c in chats}
        assert len(events) == count
    assert (CHALLENGES[0] / "events.jsonl").read_bytes() == (CHALLENGES[1] / "events.jsonl").read_bytes()
    _, events, _, _, _ = replay.load_trace_bundle(CHALLENGES[4])
    assert [(e.event_time_ms, e.ready_time_ms) for e in events] == [(300, 300), (900, 900), (250, 1300)]


def test_challenge_gold_discriminates_policies_and_updates():
    first, second, promo, reading, location, dnd = CHALLENGES
    failure = delivered("归档服务核验失败", 9200)
    assert evaluate_run(first, [failure]).critical_recall == 1
    assert evaluate_run(first, [delivered("检索服务核验成功", 1900)]).false_interruptions == 1
    assert evaluate_run(second, [failure]).false_interruptions == 1
    _, events, _, _, _ = replay.load_trace_bundle(first)
    digest = delivered("。".join(e.observed_text for e in events), 5000, "digest")
    assert evaluate_run(first, [digest]).digest_recall == evaluate_run(second, [digest]).digest_recall == 1
    assert evaluate_run(promo, [delivered("课题组15:40到北楼214，紧急福利", 950)]).false_interruptions == 1
    for folder, right, wrong in [(reading, "照常，19:30活动室308", "取消"), (location, "图书馆报告厅3号", "科研楼502")]:
        assert evaluate_run(folder, [], [dict(chat_id="q1", reply=right)]).chat_accuracy == 1
        assert evaluate_run(folder, [], [dict(chat_id="q1", reply=right + "，" + wrong)]).chat_accuracy == 0
    assert [evaluate_run(dnd, [delivered("实训16:00实验楼106", t)]).critical_recall
            for t in (1399, 1400, 9400, 9401)] == [0, 1, 1, 0]


def test_accelerated_replay_scored_and_unscored(public, tmp_path):
    out = tmp_path / "cost"
    asyncio.run(sb.replay_streams(sb.stream_folders(public)[0], out, methods=["B0"]))
    row = json.loads((out / "cost.jsonl").read_bytes())
    assert row["quality"] == "UNSCORED" and row["critical_recall"] is row["chat_ttft_p50_ms"] is None
    assert row["duration_ms"] == 300000 and row["signals"] == 3
    assert row["tokens"] == row["mock_simulated_tokens"] and row["drain_ms"] >= 0
    assert "outbox_items" not in row and "chat_replies" not in row
    out = tmp_path / "scored"
    asyncio.run(sb.replay_streams(CHALLENGES[1], out, methods=["A-preroute"]))
    row = json.loads((out / "cost.jsonl").read_bytes())
    assert row["quality"] == "SCORED" and row["critical_recall"] == 1


def test_real_replay_config_rotation_and_mock_guard(public, tmp_path, monkeypatch):
    calls = []
    original = replay.run_replay

    async def capture(folder, mode, *, enable_urgent_short_path=False, **kwargs):
        assert kwargs["sample_interval_ms"] == 1000 and kwargs["speedup"] == 1.0
        assert kwargs["backend_kind"] == "openai" and kwargs["base_url"] == "http://127.0.0.1:18147/v1"
        assert kwargs["db_path"] == ":memory:" and kwargs["concurrency"] == 1 and kwargs["max_context_tokens"] == 600
        assert kwargs["preloaded_bundle"][3] == {"unscored": True}
        calls.append((mode, kwargs["enable_policy_prerouting"], enable_urgent_short_path))
        # Only the adapter is under test. Reuse a mock report to avoid opening a socket.
        if len(calls) == 1:
            capture.report = await original(folder, mode, preloaded_bundle=kwargs["preloaded_bundle"],
                                            speedup=1000, sample_interval_ms=1000, semantic_mode="rule")
        capture.report.total_signals = len(kwargs["preloaded_bundle"][1])
        capture.report.mock_simulated_tokens = int(len(calls) == 6)
        return capture.report

    monkeypatch.setattr(replay, "run_replay", capture)
    with pytest.raises(ValueError, match="Mock usage"):
        asyncio.run(sb.replay_streams(public, tmp_path / "run", methods=["B0", "A-short"], local_port=18147))
    direct, short = ("direct", False, False), ("matter", True, True)
    assert calls == [direct, short, short, direct, direct, short]
