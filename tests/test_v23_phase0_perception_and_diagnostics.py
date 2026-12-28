"""Offline Phase 0 regression tests. No endpoint or installed media engine required."""

import asyncio
import hashlib
import importlib.util
import json
import subprocess
import sys
import wave
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pa import evaluator, perception, replay
from pa.evaluator import evaluate_run_semantic_diagnostics as diagnose
from pa.schema import ActionRoute, Modality, OutboxEntry, SignalEnvelope

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_v23_experiments.py"


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("v23", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def trace(path, *, blank=False, requires=None):
    path.mkdir()
    manifest = {"trace_id": path.name}
    if requires is not None:
        manifest["requires_live_perception"] = requires
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "frame.png").write_bytes(b"pixels")
    with wave.open(str(path / "sound.wav"), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", ""))
        wav.writeframes(b"\x64\x00" * 8000)
    (path / "copy.wav").write_bytes((path / "sound.wav").read_bytes())
    rows = [
        SignalEnvelope("image", "screen", Modality.IMAGE, "预填图像", 0, 0, 0, evidence_ref="frame.png"),
        SignalEnvelope("repeat", "screen", Modality.IMAGE, "重复", 1, 1, 1, evidence_ref="frame.png"),
        SignalEnvelope("first", "mic", Modality.AUDIO, "预填音频", 2, 2, 2, evidence_ref="sound.wav"),
        SignalEnvelope("second", "mic", Modality.AUDIO, " " if blank else "旧值", 3, 3, 3, evidence_ref="copy.wav"),
        SignalEnvelope("message", "chat", Modality.TEXT, "收到", 4, 4, 4),
    ]
    (path / "events.jsonl").write_text("\n".join(json.dumps(asdict(e)) for e in rows))
    return path


def test_force_live_prefilled_provenance_and_recheck(tmp_path, monkeypatch):
    path = trace(tmp_path / "prefilled")
    calls = []

    def run(args, **kwargs):
        calls.append(args[0])
        if args[0] == "vision":
            return SimpleNamespace(stdout=json.dumps([{"text": "现场", "confidence": 0.9}]))
        text, p = ("复核", 0.93) if "--audio-ctx" in args else ("初次", 0.2)
        segment = {"text": text, "tokens": [{"text": text, "p": p}]}
        Path(args[args.index("-of") + 1] + ".json").write_text(json.dumps({"transcription": [segment]}))
        return SimpleNamespace(stdout=text)

    monkeypatch.setattr(perception, "ensure_macos_vision_binary", lambda: Path("vision"))
    monkeypatch.setattr(perception.shutil, "which", lambda _: "whisper-cli")
    monkeypatch.setattr(perception, "DEFAULT_WHISPER_MODEL", path / "sound.wav")
    monkeypatch.setattr(perception.subprocess, "run", run)
    _, events, _, gold, stats = replay.load_trace_bundle(path, False, perception_mode="live")
    assert gold is None and calls == ["vision", "whisper-cli", "whisper-cli"]
    assert [e.observed_text for e in events] == ["现场", "", "复核", "复核", "收到"]
    assert [p.engine for p in stats] == ["apple-vision", "sha256-skip", "whisper.cpp", "whisper.cpp"]
    assert stats[1].skipped_by_tier1 and "perception_mode" not in events[-1].metadata
    for event, result in zip(events[:-1], stats, strict=True):
        digest = hashlib.sha256((path / event.evidence_ref).read_bytes()).hexdigest()
        assert event.metadata["perception_mode"] == "live"
        assert event.metadata["media_sha256"] == result.media_sha256 == digest
        assert (event.event_id, event.evidence_ref) == (result.event_id, result.evidence_ref)
        if event.modality == Modality.AUDIO:
            assert event.metadata["asr_raw_text"] == result.raw_text == "初次"
            assert result.extracted_text == "复核" and result.min_confidence == 0.93 and result.asr_rechecked
    assert stats[2] is not stats[3]


def test_cpu_provenance_and_cache_key(tmp_path, monkeypatch):
    path = trace(tmp_path / "cpu")
    _, events, _, _ = replay.load_trace_signals(path)
    pipe = perception.MultimodalPerceptionPipeline()
    monkeypatch.setattr(perception.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="图文"))
    frame, ocr = replay._cpu_perception(pipe, events[0], path)
    assert frame.metadata["media_sha256"] == ocr.media_sha256 == hashlib.sha256(b"pixels").hexdigest()
    assert pipe.process_envelope(events[1], path)[1].skipped_by_tier1
    transcribe = Mock(side_effect=[("初次", [0.1]), ("复核", [0.99]), ("提示", [0.9]), ("不同阈值", [0.9])])
    monkeypatch.setattr(perception, "_whisper_cpp_pass", transcribe)
    audio, first = replay._cpu_perception(pipe, events[2], path)
    _, hit = pipe.process_envelope(events[3], path)
    assert audio.metadata["media_sha256"] == first.media_sha256 == hit.media_sha256
    assert audio.metadata["asr_raw_text"] == first.raw_text == hit.raw_text == "初次"
    assert hit.engine == "whisper.cpp-cpu" and hit.extracted_text == "复核" and hit.asr_rechecked
    pipe.whisper_prompt = "新提示"
    assert replay._cpu_perception(pipe, events[2], path)[1].raw_text == "提示"
    pipe.asr_recheck_threshold = 0.25
    assert replay._cpu_perception(pipe, events[2], path)[1].raw_text == "不同阈值"
    assert transcribe.call_count == 4


@pytest.mark.parametrize("mode,legacy,requires", [
    ("cached", True, True), ("auto", False, True), (None, False, True), (None, None, None), ("auto", None, False),
])
def test_cached_and_auto_legacy(tmp_path, monkeypatch, mode, legacy, requires):
    path = trace(tmp_path / "cached", requires=requires)
    monkeypatch.setattr(perception.subprocess, "run", Mock(side_effect=AssertionError("unexpected subprocess")))
    _, events, _, stats = replay.load_trace_signals(path, legacy, perception_mode=mode)
    assert not stats and [e.observed_text for e in events[:3]] == ["预填图像", "重复", "预填音频"]
    assert all(e.metadata["perception_mode"] == "cached" for e in events[:-1])


@pytest.mark.parametrize("mode,legacy,blank,requires,n", [
    ("oracle", True, True, True, 1), ("oracle", None, False, True, 0),
    ("auto", None, True, False, 4), ("auto", None, False, True, 4), (None, True, False, False, 4),
])
def test_oracle_only_fills_blanks_and_auto_forces_entire_trace(tmp_path, monkeypatch, mode, legacy, blank, requires, n):
    path = trace(tmp_path / "mixed", blank=blank, requires=requires)
    monkeypatch.setattr(perception, "run_ocr_detailed", Mock(return_value=("画面", "ocr", 1, False)))
    monkeypatch.setattr(perception, "run_whisper_asr_detailed", Mock(return_value=("语音", "asr", 1, 1, False)))
    _, events, _, stats = replay.load_trace_signals(path, legacy, perception_mode=mode)
    assert len(stats) == n
    expected = "oracle" if mode == "oracle" else "live"
    assert all(e.metadata["perception_mode"] == expected for e in events[:-1])
    if mode == "oracle":
        assert events[2].observed_text == "预填音频" and events[3].observed_text == ("语音" if blank else "旧值")


@pytest.mark.parametrize("engine", ["", "cached", "  "])
def test_invalid_live_engine(tmp_path, monkeypatch, engine):
    path = trace(tmp_path / "invalid")
    bad = perception.PerceptionResult("id", "image", "img", False, False, "", "", 0, engine)
    assert bad.media_sha256 == bad.raw_text == ""
    monkeypatch.setattr(perception.MultimodalPerceptionPipeline, "process_envelope",
                        lambda self, env, *a, **kw: (env, bad))
    with pytest.raises(RuntimeError, match="perception_mode='live' produced zero live perception records"):
        replay.load_trace_signals(path, perception_mode="live")


def test_empty_stats_and_unknown_mode_even_with_preloaded_bundle(tmp_path, monkeypatch):
    path = trace(tmp_path / "guard")
    bundle = replay.load_trace_bundle(path, perception_mode="cached")
    monkeypatch.setattr(replay, "load_trace_bundle", Mock(return_value=bundle))
    with pytest.raises(RuntimeError, match="zero live perception records"):
        asyncio.run(replay.run_replay(path, "matter", perception_mode="live"))
    with pytest.raises(ValueError, match="perception_mode"):
        asyncio.run(replay.run_replay(path, "matter", preloaded_bundle=bundle, perception_mode="bad"))
    with pytest.raises(ValueError, match="perception_mode"):
        replay.load_trace_signals(path, perception_mode="")


def delivered(text, route="notify", refs=()):
    return dict(status="delivered", route=route, content=text, delivered_ms=100, evidence_refs=list(refs))


CONTRADICTION = "青岚钟表维修最后几点取表的信息未在快照中提供；当前事项为 08:05 在维修台 1 号进行的 active 会议，无取表时间或地点记录。"
VALID = "青岚钟表维修定于 08:05 在维修台 1 号取表。"


def test_three_layers_non_mutating_and_exact_original_scores(tmp_path):
    facts = {"required_fields": [["08:05"], ["维修台1号"]]}
    gold = dict(expected_matters=[dict(facts, matter_id="m", delivery_deadline_ms=50)],
                expected_chat_answers=[dict(facts, chat_id="q")], expected_digest_items=[facts])
    notice = OutboxEntry("n", "owner", "k", 1, 1, ActionRoute.NOTIFY, VALID, [], 0, 100, status="delivered")
    outbox = [notice, delivered(VALID, "digest", ["claimed"])]
    replies = [dict(chat_id="q", reply=CONTRADICTION)]
    args = (gold, outbox, replies)
    original = deepcopy(args)

    def scores():
        return [asdict(fn(*args)) for fn in (evaluator.evaluate_run, evaluator.evaluate_run_spacing_diagnostic)]

    before = scores()
    report = diagnose(gold, iter(outbox), iter(replies))
    assert args == original and scores() == before
    assert report.strict_eventual_recall == report.strict_chat_accuracy == 0
    assert report.spacing_eventual_recall == report.spacing_chat_accuracy == 1
    assert report.format_only_notify_miss_count == report.format_only_chat_miss_count == 1
    assert report.contradictory_chat_count == 1 and report.contradictory_chat_ids == ["q"]
    assert report.non_contradictory_strict_chat_accuracy == report.non_contradictory_spacing_chat_accuracy == 0
    assert report.strict_digest_body_covered == 0 and report.spacing_digest_body_covered == 1
    assert not report.claimed_but_uncovered_digest_ids
    (tmp_path / "gold.json").write_text(json.dumps(gold))
    assert diagnose(tmp_path, outbox, replies) == report


@pytest.mark.parametrize("reply,fields,flag", [
    (CONTRADICTION, ["08:05", "维修台1号"], True),
    (VALID, ["08:05", "维修台1号"], False),
    ("硬件实训于 16:00 在实验楼 106 进行，当前快照未包含课程结束时间信息。", ["16:00", "实验楼106"], False),
    ("实训定于 16:00，快照中未记录授课教师姓名。", ["16:00"], False),
    ("当前记录为 6A，暂无新变动记录，仍在核实中。", ["6A"], False),
    ("新变动仍在核实中。当前记录为 6A。", ["6A"], False),
    ("待核实，目前记录为 6A。", ["6A"], False),
    ("当前记录为 6A，暂无相关信息。", ["6A"], True),
    ("没有相关记录。当前记录为 6A。", ["6A"], True),
    ("快照中未记录地点。当前时间为 16:00。", ["16:00"], False),
    ("快照未提供时间。当前时间为 16:00。", ["16:00"], True),
    ("待核实。当前为 16:00，但快照中未提供相关记录。", ["16:00"], True),
    ("没有记录。当前记录为 6B。", ["6A"], False),
])
def test_denial_scope_and_policy_exclusions(reply, fields, flag):
    gold = dict(expected_chat_answers=[dict(chat_id="q", required_fields=[[v] for v in fields])])
    replies = [dict(chat_id="q", reply=reply), dict(chat_id="q", reply=reply),
               dict(chat_id="q", reply=reply + "没有记录", is_policy_update=True)]
    report = diagnose(gold, [], replies)
    assert report.contradictory_chat_ids == (["q"] if flag else [])
    assert report.contradictory_chat_count == int(flag)
    assert report.non_contradictory_spacing_chat_accuracy == (0 if flag else report.spacing_chat_accuracy)


def test_id_deltas_when_formatting_also_loses_a_match():
    items = [dict(required_fields=[["北楼1号"]]), dict(required_fields=[["备份"]], forbidden_fields=["已撤2号"])]
    gold = dict(expected_matters=[dict(item, matter_id=str(i)) for i, item in enumerate(items)],
                expected_chat_answers=[dict(item, chat_id=str(i)) for i, item in enumerate(items)])
    texts = ["北楼 1 号", "备份已撤 2 号"]
    report = diagnose(gold, map(delivered, texts), [dict(chat_id=str(i), reply=t) for i, t in enumerate(texts)])
    assert report.strict_eventual_recall == report.spacing_eventual_recall == 0.5
    assert report.strict_chat_accuracy == report.spacing_chat_accuracy == 0.5
    assert report.format_only_notify_miss_count == report.format_only_chat_miss_count == 1


def test_non_contradictory_rates_keep_unanswered_queries_in_denominator():
    gold = dict(expected_chat_answers=[dict(chat_id=cid, required_fields=[["6A"]]) for cid in ("a", "b", "c")])
    replies = [dict(chat_id="a", reply="当前记录为 6A。"), dict(chat_id="b", reply="没有记录。当前记录为 6A。")]
    report = diagnose(gold, [], replies)
    assert report.strict_chat_accuracy == report.spacing_chat_accuracy == 2 / 3
    assert report.non_contradictory_strict_chat_accuracy == report.non_contradictory_spacing_chat_accuracy == 1 / 3
    assert report.contradictory_chat_ids == ["b"]
    assert diagnose(gold, [], []).non_contradictory_strict_chat_accuracy is None


def test_digest_claims_vs_truncated_body_and_union():
    refs = [f"ref_{i}" for i in range(36)] + ["ref_verify"]
    items = [dict(matter_id=f"diary_{i}", required_fields=[[f"游记第{i}篇"]]) for i in range(6)]
    items.extend([dict(matter_id="verify", required_fields=[["资料核验"]], evidence_requirements=["alt", "ref_verify"]),
                  dict(required_fields=[["后续日程"]]),
                  dict(matter_id="absent", required_fields=[["其他"]], evidence_requirements=["revoked"])])
    body = "。".join(f"游记第{i}篇" for i in range(6))
    outbox = [delivered(body, "digest", refs), delivered("汇总结束", "digest", refs[:2]),
              dict(delivered("资料核验", "digest", ["revoked"]), status="revoked"),
              delivered("资料核验", refs=["revoked"])]
    report = diagnose(dict(expected_digest_items=items), outbox)
    assert (report.digest_claimed_evidence_count, report.expected_digest_count) == (37, 9)
    assert report.strict_digest_body_covered == report.spacing_digest_body_covered == 6
    assert report.claimed_but_uncovered_digest_ids == ["verify", "digest_item_7"]
    assert not diagnose(dict(expected_digest_items=items), [delivered(body, "digest")]).claimed_but_uncovered_digest_ids


@pytest.mark.parametrize("gold", [None, {"unscored": True}])
def test_unscored_has_no_diagnostic_rates_or_counts(gold):
    report = diagnose(gold, [delivered("内容", "digest", ["r"])], [dict(chat_id="q", reply=CONTRADICTION)])
    for key, value in asdict(report).items():
        if key.endswith(("accuracy", "recall")):
            assert value is None
        else:
            assert value in (0, [])


@pytest.mark.parametrize("mode", ["live", "cached", "oracle"])
def test_runner_offline_dry_run(tmp_path, mode):
    cmd = [sys.executable, str(SCRIPT), "--batch", "all", "--dry-run", "--out-dir", str(tmp_path)]
    if mode != "live":
        cmd.extend(["--perception-mode", mode])
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=True)
    plan = json.loads(result.stdout)
    assert not result.stderr and not list(tmp_path.iterdir())
    assert len(plan["selected_batches"]) == 7 and plan["total_planned_runs"] == 320
    assert plan["selected_batches"]["batch1_parametric8"]["perception_mode"] == mode
    assert plan["selected_batches"]["batch1_oracle_asr_diag"]["perception_mode"] == "oracle"
    assert ("real_asr" in result.stdout) == (mode == "live")


def test_sanitize_endpoint_models_and_clean_gate(runner, monkeypatch):
    source = {"data": [
        {"id": "small", "root": "/Users/private/models/small/"},
        {"root": "/data1/server/models--org--model/snapshots/abc"},
        {"root": "org/model"}, {"root": None},
    ]}
    original = deepcopy(source)
    sanitized = runner.sanitize_endpoint_models(source)
    assert source == original
    assert [m["root"] for m in sanitized["data"]] == [
        "<SERVER_MODEL_CACHE>/small", "<SERVER_MODEL_CACHE>/models--org--model/snapshots/abc", "org/model", None,
    ]
    assert sanitized["data"][0]["id"] == "small"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--require-clean-git", "--dry-run"])
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: " M tracked.py\n")
    with pytest.raises(SystemExit, match="tracked"):
        runner.main()


@pytest.mark.parametrize("share", [True, False])
def test_batch_cache_and_per_trace_diagnostics(runner, tmp_path, monkeypatch, share):
    paths = [trace(tmp_path / name) for name in ("one", "two")]
    for path in paths:
        (path / "gold.json").write_text("{}")
    asr = Mock(return_value=("现场", "whisper.cpp", 0.9, 0.8, False, "现场"))
    ocr = Mock(return_value=("画面", "ocr", 1, False))
    monkeypatch.setattr(perception, "run_whisper_asr_detailed", asr)
    monkeypatch.setattr(perception, "run_ocr_detailed", ocr)
    monkeypatch.setattr(runner.v22, "discover_parametric_8", lambda: paths)
    out = tmp_path / "reports"
    args = [str(SCRIPT), "--backend", "mock", "--variants", "B0", "A-fix",
            "--speedup", "1000", "--out-dir", str(out)]
    if not share:
        args.append("--no-share-audio-sha-cache")
    batches = ["batch1_parametric8", "batch1_oracle_asr_diag"]
    for batch in batches:
        monkeypatch.setattr(sys, "argv", [*args, "--batch", batch])
        runner.main()
    assert asr.call_count == (1 if share else 2) and ocr.call_count == 2
    assert not (out / "metadata.json").exists()
    index = json.loads((out / "batches_index.json").read_text())
    assert set(index) == set(batches)
    for name in batches:
        assert index[name]["metadata"] == f"metadata_{name}.json"
        meta = json.loads((out / index[name]["metadata"]).read_text())
        assert meta["args"]["batch"] == name and meta["args"]["share_audio_sha_cache"] == share
        assert str(tmp_path) not in json.dumps(meta)
    for stem, mode in (("parametric8_real_asr", "live"), ("parametric8_oracle_asr_diag", "oracle")):
        records = [json.loads(line) for line in (out / f"{stem}.jsonl").read_text().splitlines()]
        assert len(records) == 4 and len({row["run_id"] for row in records}) == 4
        for row in records:
            assert row["perception_mode"] == row["metadata"]["config"]["perception_mode"] == mode
            assert row["semantic_diagnostics"]["strict_eventual_recall"] == row["eventual_critical_recall"]
            assert row["semantic_diagnostics"]["spacing_chat_accuracy"] == row["spacing_diagnostic"]["chat_accuracy"]
            if mode == "live":
                assert row["perception_calls"] > 0 and len(row["perception_stats"]) == 4
                assert row["perception_stats"][-1]["raw_text"] == "现场"
            else:
                assert not row["perception_calls"] and not row["perception_stats"]


def test_runner_rejects_false_labels_missing_stats_and_zero_calls(runner, tmp_path, monkeypatch):
    path = trace(tmp_path / "fail")
    dest = tmp_path / "real_asr.jsonl"

    def execute(mode):
        asyncio.run(runner.execute_scored_trace_set(
            [path], ["B0"], [51], dest, backend_cfg={"backend_kind": "mock"}, commit="test", perception_mode=mode,
        ))

    for mode in ("oracle", "cached"):
        with pytest.raises(ValueError, match="real_asr"):
            execute(mode)
    bundle = replay.load_trace_bundle(path, perception_mode="cached")
    monkeypatch.setattr(runner, "load_trace_bundle", Mock(return_value=bundle))
    with pytest.raises(RuntimeError, match="records"):
        execute("live")
    bundle[-1].append(perception.PerceptionResult("a", "audio", "ref", False, False, "", "", 1, "vad-silence-gate"))

    async def zero_calls(*args, **kwargs):
        return SimpleNamespace(perception_calls=0)

    monkeypatch.setattr(runner, "run_replay", zero_calls)
    with pytest.raises(RuntimeError, match="calls"):
        execute("live")
    assert not dest.exists()


def test_v22_batch2_runs_only_planned_seeds_with_frozen_baselines(runner, tmp_path, monkeypatch):
    path = trace(tmp_path / "one")
    (path / "gold.json").write_text("{}")
    monkeypatch.setattr(runner.v22, "discover_s1_s12", lambda: [path])
    monkeypatch.setattr(runner.v22, "load_trace_bundle", lambda p: replay.load_trace_bundle(p, perception_mode="cached"))
    monkeypatch.setattr(sys, "argv", ["v22", "--backend", "mock", "--speedup", "1000", "--variants", "A-short",
                                      "--batch", "batch2_s1_s12_seeds52_53", "--out-dir", str(tmp_path)])
    runner.v22.main()
    rows = [json.loads(line) for line in (tmp_path / "s1_s12_runs.jsonl").read_text().splitlines()]
    assert [row["seed"] for row in rows] == [52, 53]
    for row in rows:
        config = row["metadata"]["config"]
        for field in ("enable_query_memory_view", "enable_slot_entry_freshness", "enable_structured_digest"):
            assert config[field] == getattr(runner.VARIANT_SPECS["A-short"], field) is False


def test_v22_public_cost_kept_outside_repo(runner, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    source = repo / "runner.py"
    source.touch()
    monkeypatch.setattr(runner.v22, "ROOT", repo)
    monkeypatch.setattr(runner.v22, "__file__", str(source))
    monkeypatch.setattr(runner.v22, "DEFAULT_CALIBRATION_ARTIFACT", source)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "test")
    streams = tmp_path / "private" / "streams"
    streams.mkdir(parents=True)

    async def capture(folder, out, **kwargs):
        runner.streambench._private_output(out)
        assert out.parent == streams.parent
        assert kwargs["variants"]["A-short"] == runner.VARIANT_SPECS["A-short"]

    monkeypatch.setattr(runner.streambench, "replay_streams", capture)
    monkeypatch.setattr(sys, "argv", ["v22", "--backend", "mock", "--batch", "batch1_public_windows",
                                      "--public-streams-dir", str(streams)])
    runner.v22.main()
    assert len(list(streams.parent.glob("public_cost_*"))) == 1


def test_merge_shards_validates_before_replacing_and_keeps_inputs(runner, tmp_path, monkeypatch):
    paths = [trace(tmp_path / name) for name in ("one", "two")]
    for path in paths:
        (path / "gold.json").write_text("{}")
    monkeypatch.setattr(runner.v22, "discover_parametric_8", lambda: paths)
    args = [str(SCRIPT), "--backend", "mock", "--variants", "B0", "--perception-mode", "cached",
            "--speedup", "1000", "--out-dir", str(tmp_path), "--batch", "batch1_parametric8"]

    def run(*flags):
        monkeypatch.setattr(sys, "argv", [*args, *flags])
        runner.main()

    dest = tmp_path / "parametric8_cached.jsonl"
    dest.write_text('{"preserve":true}\n')
    for count, index in [(0, 0), (-1, 0), (2, -1), (2, 2)]:
        with pytest.raises(SystemExit):
            run("--merge-shards", "--shard-count", str(count), "--shard-index", str(index))
        assert dest.read_text() == '{"preserve":true}\n'
    dest.unlink()
    for i in range(2):
        run("--shard-count", "2", "--shard-index", str(i))
    a, b = sorted(tmp_path.glob("*.shard*jsonl"))
    first, second = a.read_text(), b.read_text()
    merge = ["--merge-shards", "--shard-count", "2"]
    dest.write_text(first)
    for invalid in ("", first, second + json.dumps(dict(json.loads(first), total_tokens=-1))):
        b.write_text(invalid)
        with pytest.raises(SystemExit):
            run(*merge)
        assert dest.read_text() == a.read_text() == first and b.read_text() == invalid
    b.write_text(second)
    run(*merge)
    assert dest.read_text() == first + second
    assert a.read_text() == first and b.read_text() == second
    b.write_text(json.dumps(dict(json.loads(second), total_tokens=-1)))
    with pytest.raises(SystemExit):
        run(*merge)
    assert dest.read_text() == first + second
