"""Online perception, revision binding, single-slot delivery and read-only memory."""

import asyncio
import json
import wave
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from pa import perception, replay
from pa.cli import build_parser
from pa.memory import MemoryQuery, ReadOnlyMemoryView
from pa.model import GenerationResult, PriorityModelGateway, TokenizerAdapter
from pa.reducer import MatterReducer, extract_location
from pa.scheduler import PersonalAgentRuntime
from pa.schema import (
    ActionRoute, ChangeKind, ChatTurn, MatterState, Modality, OutboxEntry, PolicyRule, SignalEnvelope, UsageRecord,
)
from pa.store import SQLiteStore


def signal(i, text, modality=Modality.TEXT, **kwargs):
    return SignalEnvelope(f"event-{i}", "inbox", modality, text, i, i, i, **kwargs)


@pytest.mark.parametrize("text,expected", [
    ("地点维修台1号", "维修台1号"), ("请到试衣间37号", "试衣间37号"),
    ("| 装备站74号 |", "装备站74号"), ("请到北楼214", "北楼214"),
    ("请前往图书馆报告厅3号", "图书馆报告厅3号"), ("地点：报告厅3号", "报告厅3号"),
    ("请到寄养区85号", "寄养区85号"), ("请至南楼208办理", "南楼208"),
    ("展厅 C6", "展厅C6"), ("A座 201室", "A座201室"),
    ("地点为A座 203室", "A座203室"), ("请到维修台 7 号", "维修台7号"),
    ("地点调整为 14:15", None),
    ("12月26号", None), ("地点12月26号", None), ("会议26号9点开", None),
    ("v2.5", None), ("地点为v2.5", None), ("版本 3号", None),
    ("地点定在报告听比", None), ("地点已同步", None), ("地点订阅", None),
    ("地点今天下午", None),
])
def test_locations(text, expected):
    assert extract_location(text) == expected


def test_reschedule_and_revert_with_implicit_reference():
    reducer = MatterReducer()
    first = reducer.apply(signal(1, "钟表维修预约确认，08:05领取，地点维修台1号"))
    second = reducer.apply(signal(2, "请在08:15领取 | 维修台2号 |", Modality.IMAGE))
    last = reducer.apply(signal(3, "修好的表请于08:05领取，请到维修台1号"))
    assert first.matter_key == second.matter_key == last.matter_key
    assert second.changed_fields == {"scheduled_time": ("08:05", "08:15"), "location": ("维修台1号", "维修台2号")}
    assert last.change_kind == ChangeKind.REVERTED and last.rev == 3
    assert "08:05" in last.new_summary and "维修台1号" in last.new_summary


@pytest.mark.parametrize("mean,minimum", [(0.81, 0.5), (0.95, 0.266)])
def test_uncertain_speech_does_not_overwrite_structured_summary(mean, minimum):
    reducer = MatterReducer()
    first = reducer.apply(signal(1, "学术沙龙恢复举办，地点定在报告厅B。"))
    later = reducer.apply(signal(2, "学术沙龙恢复举办了,地点定在报告听比。", Modality.AUDIO,
                                 metadata={"confidence": mean, "asr_min_confidence": minimum}))
    state = reducer.matters[first.matter_key]
    assert later.change_kind == ChangeKind.UNCHANGED and later.changed_fields == {}
    assert state.rev == first.rev and state.location == "报告厅B" and "报告厅B" in state.summary


def test_urgent_title_cancellation_and_promotion_guard():
    reducer = MatterReducer()
    assert reducer.apply(signal(1, "【紧急福利】限时马上抢优惠券")).matter_key.startswith("thread:")
    assert reducer.apply(signal(2, "优惠券系统故障告警")).matter_key.startswith("incident:")
    first = reducer.apply(signal(3, "物业通知，请马上去值班室代领车证", scope="property"))
    assert first.matter_key.startswith("urgent:") and "代领车证" in reducer.matters[first.matter_key].title
    cancel = reducer.apply(signal(4, "物业代领车证已取消，不用再去值班室", scope="property"))
    assert cancel.matter_key == first.matter_key and cancel.change_kind == ChangeKind.CANCELLED
    assert reducer.matters[first.matter_key].status == "cancelled" and "不用再去" in cancel.new_summary


@pytest.mark.parametrize("duration,prob,expected,passes", [
    (1.0, 0.91, "失擺", 2), (1.0, 0.5, "掩饰摆", 2), (1.0, 0.3, "掩饰摆", 2),
    (0.29, 0.9, "掩饰摆", 1), (6.0, 0.9, "掩饰摆", 1),
])
@pytest.mark.parametrize("cpu", [True, False])
def test_whisper_probabilities_recheck_and_metadata(tmp_path, monkeypatch, duration, prob, expected, passes, cpu):
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\x64\x00" * int(duration * 16000))
    calls = []

    def transcribe(args, **kwargs):
        calls.append(args)
        assert "-ojf" in args and ("-ng" in args) == cpu
        if len(calls) == 1:
            assert args[-2:] == ["--prompt", "提示"]
            text, probs = "掩饰摆", [0.8, 0.2]
        else:
            assert "--prompt" not in args
            assert args[args.index("--audio-ctx"):][:8] == ["--audio-ctx", "128", "-mc", "0", "-bs", "5", "-bo", "5"]
            text, probs = "失擺", [prob]
        tokens = [{"text": "[_BEG_]", "p": 0}, *({"text": "字", "p": p} for p in probs)]
        data = {"transcription": [{"text": text, "tokens": tokens}]}
        Path(args[args.index("-of") + 1] + ".json").write_text(json.dumps(data))
        return SimpleNamespace(stdout=text)

    monkeypatch.setattr(perception.shutil, "which", lambda _: "whisper-cli")
    monkeypatch.setattr(perception.subprocess, "run", transcribe)
    pipeline = perception.MultimodalPerceptionPipeline(whisper_model_path=path, whisper_prompt="提示")
    env = signal(1, "", Modality.AUDIO, evidence_ref=path.name)
    process = replay._cpu_perception if cpu else perception.MultimodalPerceptionPipeline.process_envelope
    observed, result = process(pipeline, env, tmp_path)
    assert len(calls) == passes and observed.observed_text == result.extracted_text == expected
    mean, low = (prob, prob) if expected == "失擺" else (0.5, 0.2)
    assert observed.metadata["confidence"] == mean
    assert observed.metadata["asr_min_confidence"] == result.min_confidence == low
    assert observed.metadata["asr_rechecked"] == result.asr_rechecked == (passes == 2)


@pytest.mark.parametrize("cpu,confidence", [(False, 0.68), (True, 0.85)])
def test_image_confidence_including_repeated_frame(tmp_path, monkeypatch, cpu, confidence):
    path = tmp_path / "frame.png"
    path.write_bytes(b"frame")
    monkeypatch.setattr(perception, "run_ocr_detailed", lambda *a, **kw: ("内容", "ocr", confidence, True))
    monkeypatch.setattr(perception.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="内容"))
    pipe = perception.MultimodalPerceptionPipeline()
    env = signal(1, "", Modality.IMAGE, evidence_ref=path.name)
    process = replay._cpu_perception if cpu else perception.MultimodalPerceptionPipeline.process_envelope
    for observed, result in (process(pipe, env, tmp_path), pipe.process_envelope(env, tmp_path)):
        assert observed.metadata["confidence"] == observed.metadata["ocr_min_confidence"] == confidence
        assert result.min_confidence == confidence
    assert result.skipped_by_tier1


def test_whisper_without_json_and_legacy_api(monkeypatch):
    monkeypatch.setattr(perception, "compute_wav_rms", lambda _: 50)
    monkeypatch.setattr(perception.shutil, "which", lambda _: "whisper-cpp")
    monkeypatch.setattr(perception.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="语音"))
    path = Path(__file__)
    assert perception.run_whisper_asr_detailed(path, path) == ("语音", "whisper.cpp", 1.0, 1.0, False)
    assert perception.run_whisper_asr(path, path) == ("语音", "whisper.cpp")


@pytest.fixture
def store():
    with closing(SQLiteStore()) as db:
        yield db


class ControlledBackend:
    """Hold a real gateway slot until the test releases it, without timing the model."""

    def __init__(self, hold=None, incomplete=False):
        self.hold, self.incomplete = hold, incomplete
        self.started, self.release = asyncio.Event(), asyncio.Event()
        self.calls = []

    async def generate(self, req, submitted_ms, now_ms_fn, attempt, **kwargs):
        self.calls.append(req)
        if req.purpose == self.hold:
            self.started.set()
            await asyncio.wait_for(self.release.wait(), 3)
        usage = UsageRecord("local", req.request_id, attempt, req.purpose, req.lane, "mock", 10, 2, 0,
                            submitted_ms, now_ms_fn(), now_ms_fn(), usage_source="mock_simulated")
        text = '{"operations":[]}' if req.purpose == "semantic_extract" else "已确认"
        return GenerationResult(text, usage, incomplete=self.incomplete)


def runtime(store, backend, policy="matter", concurrency=1, **kwargs):
    def clock():
        return int(asyncio.get_running_loop().time() * 1000)

    gateway = PriorityModelGateway(backend, store, concurrency=concurrency, now_ms_fn=clock)
    return PersonalAgentRuntime(policy, gateway, store, clock, window_ms=10, speedup=1,
                                ablation={"no_wake_gate": True}, **kwargs)


def test_busy_chat_storm_short_delivery_supersession_and_correction(store):
    async def run():
        backend = ControlledBackend(hold="chat_qa")
        rt = runtime(store, backend, enable_urgent_short_path=True)
        chat = asyncio.create_task(rt.handle_chat(ChatTurn("c", rt.now_ms(), "附近天气怎么样？")))
        await asyncio.wait_for(backend.started.wait(), 1)
        start = rt.now_ms()
        await rt.ingest_signal(signal(start, "摄影讲座定在09:00，地点南楼212"))
        updated = signal(start + 1, "摄影讲座改到10:30")
        await rt.ingest_signal(updated)
        await rt.ingest_signal(updated)
        for i in range(40):
            await rt.ingest_signal(signal(start + 2 + i, "收到"))
        await asyncio.wait_for(rt.flush_and_drain(), 1)
        notice, = store.list_outbox()
        assert not chat.done() and notice["status"] == "delivered" and notice["delivered_ms"] - start < 1000
        assert notice["matter_rev"] == 2 and notice["evidence_refs"] == [updated.event_id]
        assert all(word in notice["content"] for word in ("摄影讲座", "10:30", "南楼212"))
        assert "09:00" not in notice["content"] and "[降级模板]" not in notice["content"]
        assert not store.list_usage() and [req.purpose for req in backend.calls] == ["chat_qa"]
        assert rt.metrics.short_urgent_triggered_count == rt.metrics.short_urgent_saved_calls == 1
        assert rt.metrics.fallback_template_count == 0
        fast, = [row for row in store.list_decisions() if row["stage"] == "short_urgent_fastpath"]
        assert (fast["decision"], fast["matter_rev"], fast["policy_rev"]) == ("slot_busy_structured_deliver", 2, 1)
        assert not rt._publish(rt._latest[notice["matter_key"]], "duplicate", rt._last_rule,
                               rt._state(notice["matter_key"]))
        assert len(store.list_outbox()) == 1
        before = ReadOnlyMemoryView(store).query(MemoryQuery(updated.owner, updated.scope, start))
        assert "09:00" in before.text and "10:30" not in before.text
        await rt.ingest_signal(signal(start + 50, "摄影讲座已取消，请在线办理退款"))
        await rt.flush_and_drain()
        _, correction = store.list_outbox()
        assert correction["content"].startswith("[更正]") and "办理退款" in correction["content"]
        assert "已取消" in correction["content"] and rt.metrics.short_urgent_superseded_corrections == 1
        backend.release.set()
        await chat
        await rt.flush_and_drain()
        assert len(store.list_outbox()) == 2 and [u.purpose for u in store.list_usage()] == ["chat_qa"]

    asyncio.run(run())


@pytest.mark.parametrize("enabled,policy,text,metadata", [
    (False, "matter", "例会定在13:00", {}),
    (True, "deterministic_no_crc", "例会定在13:00", {}),
    (True, "matter", "例会定在13:00", {"confidence": 0.81}),
    (True, "matter", "例会定在13:00", {"confidence": 0.95, "asr_min_confidence": 0.34}),
    (True, "matter", "例会安排还有变动", {}),
])
def test_ineligible_busy_requests_use_model_and_count_only_fallback(store, enabled, policy, text, metadata):
    async def run():
        backend = ControlledBackend(hold="chat_qa", incomplete=True)
        rt = runtime(store, backend, policy, enable_urgent_short_path=enabled)
        chat = asyncio.create_task(rt.handle_chat(ChatTurn("q", 0, "公园几点关门？")))
        await asyncio.wait_for(backend.started.wait(), 1)
        await rt.ingest_signal(signal(1, text, metadata=metadata))

        async def queued():
            while not rt.gateway._waiters:
                await asyncio.sleep(0.001)

        await asyncio.wait_for(queued(), 1)
        assert not store.list_outbox()
        backend.release.set()
        await chat
        await rt.flush_and_drain()
        notice, = store.list_outbox()
        assert notice["content"].startswith("[降级模板]") and rt.metrics.fallback_template_count == 1
        assert rt.metrics.short_urgent_triggered_count == rt.metrics.short_urgent_saved_calls == 0

    asyncio.run(run())


def test_withdrawal_revokes_pending_and_policy_change_blocks_short_delivery(store):
    async def run():
        backend = ControlledBackend(hold="chat_qa")
        rt = runtime(store, backend, enable_urgent_short_path=True)
        chat = asyncio.create_task(rt.handle_chat(ChatTurn("q", 0, "天气如何？")))
        await asyncio.wait_for(backend.started.wait(), 1)
        await rt.ingest_signal(signal(1, "读书会定在14:10，地点北楼214"))
        key, = rt._pending_matter_deltas
        store.enqueue_outbox(OutboxEntry("pending", "demo-user", key, 1, 1, ActionRoute.NOTIFY, "旧安排", [], 1, 1))
        await rt.ingest_signal(signal(2, "读书会已撤回，不用出发"))
        await rt.flush_and_drain()
        revoked, cancel = store.list_outbox()
        assert revoked["status"] == "revoked" and revoked["superseded_by_rev"] == 2
        assert cancel["status"] == "delivered" and "不用出发" in cancel["content"]
        await rt.ingest_signal(signal(3, "实训定在16:30"))
        await rt.handle_chat(ChatTurn("policy", rt.now_ms(), "只提醒消防演习，其他晚点汇总"))
        backend.release.set()
        await chat
        await rt.flush_and_drain()
        assert rt.metrics.short_urgent_triggered_count == 1
        assert [item["route"] for item in store.list_outbox()] == ["notify", "notify", "digest"]
        digest = backend.calls[-1]
        assert digest.purpose == "digest" and digest.max_tokens == 128 and "严禁输出Markdown" in digest.system_prompt

    asyncio.run(run())


def test_unrelated_semantic_batch_does_not_block_foreground(store):
    async def run():
        backend = ControlledBackend(hold="semantic_extract")
        rt = runtime(store, backend, concurrency=2, semantic_mode="llm", max_wait_s=0)
        await rt.ingest_signal(signal(1, "列车通知，报到时间更新", scope="transit"))
        await rt.ingest_signal(signal(2, "物业提醒，地点变更消息", scope="building"))
        rt._flush_semantic()
        await asyncio.wait_for(backend.started.wait(), 1)
        reply = await rt.handle_chat(ChatTurn("q", 5, "眼科挂号现在几点报到？"))
        assert reply.wait_started_ms is None and not reply.inferred_dependent and not reply.dependency_timed_out
        timeout = await rt.handle_chat(ChatTurn("q2", 6, "列车几点？"))
        assert timeout.dependency_timed_out and timeout.reply.startswith("注：后台仍有新信号正在核实中。当前已确认记录：")
        assert "此前" not in timeout.reply and "此前" not in backend.calls[-1].user_prompt
        backend.release.set()
        await rt.flush_and_drain()

    asyncio.run(run())


def test_idle_prompt_keeps_time_location_role_and_opaque_evidence(store):
    async def run():
        backend = ControlledBackend()
        rt = runtime(store, backend, enable_urgent_short_path=True)
        await rt.ingest_signal(signal(1, "晨间列车 09:00 检票口为K7"))
        await rt.ingest_signal(signal(2, "晨间列车时间改为09:45", evidence_ref="media/private.png"))
        await rt.flush_and_drain()
        request, = backend.calls
        assert request.purpose == "signal_matter" and rt.metrics.short_urgent_triggered_count == 0
        assert all(x in request.user_prompt for x in ("晨间列车", "09:45", "检票口", "K7", "ref#"))
        assert "private.png" not in request.user_prompt and "event-2" not in request.user_prompt

    asyncio.run(run())


@pytest.mark.parametrize("cmd", ["replay", "stress"])
def test_short_path_cli_and_report(cmd):
    assert not build_parser().parse_args([cmd]).urgent_short_path
    assert build_parser().parse_args([cmd, "--urgent-short-path"]).urgent_short_path
    events = [signal(0, "答辩定在15:00"), signal(0, "实训定在16:00", scope="other")]
    events[1].event_id = "other-event"
    opts = dict(preloaded_bundle=({}, events, [], {}, []), speedup=20, window_ms=0)
    report = asyncio.run(replay.run_replay(".", "matter", **opts))
    assert not report.metadata["config"]["enable_urgent_short_path"] and report.short_urgent_triggered_count == 0
    opts["enable_urgent_short_path"] = True
    call = replay.run_replay(".", "matter", **opts) if cmd == "replay" else replay.run_stress_test(**opts)
    report = asyncio.run(call)
    assert report.metadata["config"]["enable_urgent_short_path"]
    assert report.short_urgent_triggered_count == report.short_urgent_saved_calls == report.llm_calls_total == 1
    assert report.short_urgent_superseded_corrections == report.fallback_template_count == 0
    assert report.delivered_notify_count == 2


def test_owner_checked_outbox_idempotency_and_policy_denial(store):
    for rev, owner in enumerate(("alice", "bob"), 1):
        store.save_policy(PolicyRule(rev, owner, default_action=ActionRoute.NOTIFY))
        entry = OutboxEntry(owner, owner, "meeting:shared", 1, rev, ActionRoute.NOTIFY, owner, [], 0, 0)
        store.enqueue_outbox(entry)
        assert store.verify_and_deliver(owner, 1, rev, ActionRoute.NOTIFY, 10) == (True, "delivered")
        assert store.verify_and_deliver(owner, 1, rev, ActionRoute.NOTIFY, 11) == (False, "delivered")
        store.enqueue_outbox(replace(entry, delivery_id=f"{owner}-retry"))
    store.enqueue_outbox(OutboxEntry("misrouted", "alice", "task:private", 1, 2, ActionRoute.NOTIFY, "", [], 0, 0))
    assert store.verify_and_deliver("misrouted", 1, 2, ActionRoute.NOTIFY, 12) == (False, "policy_denied")
    assert [(r["owner"], r["content"]) for r in store.list_outbox() if r["status"] == "delivered"] == [
        ("alice", "alice"), ("bob", "bob"),
    ]


def test_memory_owner_scope_visibility_and_token_budget(store):
    for rev, (owner, scope, ref) in enumerate((
        ("alice", "work", "project"), ("alice", "home", "diary"), ("bob", "work", "payroll"),
    ), 1):
        store.save_policy(PolicyRule(rev, owner, scope, raw_instruction=f"rule-{ref}"))
        store.record_event_if_new(signal(rev, "附件", owner=owner, scope=scope, evidence_ref=f"{ref}.pdf"))
        store.save_matter_revision(MatterState(f"task:{ref}", owner, scope, ref, updated_at_ms=rev,
                                               evidence_refs=["project.pdf", "diary.pdf", "payroll.pdf", "future.pdf"]))
    store.save_matter_revision(MatterState("task:all", "alice", "*", "通用事项"))
    store.record_event_if_new(signal(99, "新附件", owner="alice", scope="work", evidence_ref="future.pdf"))
    view = ReadOnlyMemoryView(store)
    query = MemoryQuery("alice", "work", as_of_ms=20)
    changes = store.conn.total_changes
    snapshot = view.query(query)
    assert snapshot.policy_rev == 1 and snapshot.evidence_refs == ("project.pdf",)
    assert all(s in snapshot.text for s in ("policy_rev=1", "rule-project", "matter_key=task:project",
                                            "rev=1", "通用事项", "evidence_refs", "project.pdf"))
    assert all(s not in str(snapshot) for s in ("diary", "payroll", "future.pdf"))
    assert "project" not in str(view.query(replace(query, owner="bob")))
    assert not view.query(replace(query, owner="other")).text
    assert "project" not in view.query(replace(query, scope="*")).text
    for budget in (0, 8, 30, 95):
        small = view.query(replace(query, max_tokens=budget))
        assert small.token_count == TokenizerAdapter().count(small.text) <= budget
        assert all(m.matter_key in small.text for m in small.matters)
    assert store.conn.total_changes == changes and not store.list_outbox() and not store.list_usage()


def test_memory_as_of_cancellation_and_ttl_fallback(store):
    view = ReadOnlyMemoryView(store)
    base = PolicyRule(1, "alice", raw_instruction="常规提醒", created_at_ms=1)
    store.save_policy(base)
    store.save_policy(PolicyRule(2, "alice", "work", raw_instruction="暂时静默", created_at_ms=10, expires_at_ms=20))
    original = MatterState("meeting:lesson", "alice", "work", "课程", scheduled_time="12:30", updated_at_ms=5)
    store.save_matter_revision(original)
    query = MemoryQuery("alice", "work", 15)
    before = view.query(query)
    assert "暂时静默" in before.text and "12:30" in before.text
    store.save_matter_revision(replace(original, rev=2, scheduled_time="15:00", updated_at_ms=18))
    store.save_matter_revision(replace(original, rev=3, status="cancelled", summary="课程已取消", updated_at_ms=25))
    store.save_policy(PolicyRule(3, "alice", raw_instruction="未来偏好", created_at_ms=30))
    assert view.query(query) == before
    assert view.query(replace(query, as_of_ms=0)).text == ""
    assert view.query(replace(query, as_of_ms=9)).policy_rev == 1
    assert view.query(replace(query, as_of_ms=20)).policy_rev == 2
    expired = view.query(replace(query, as_of_ms=21))
    assert expired.policy_rev == 1 and "常规提醒" in expired.text and "暂时静默" not in expired.text
    assert "15:00" in expired.text and "12:30" not in expired.text
    cancelled = view.query(replace(query, as_of_ms=25))
    assert cancelled.matters[0].rev == 3 and "status=cancelled" in cancelled.text
    assert view.query(replace(query, as_of_ms=30)).policy_rev == 3


def test_memory_run_isolation_and_late_older_revision(tmp_path):
    path = tmp_path / "store.db"
    with closing(SQLiteStore(path)) as first, closing(SQLiteStore(path)) as second:
        first.save_policy(PolicyRule(1, "alice", raw_instruction="private"))
        base = MatterState("task:one", "alice", "*", "文件", rev=2, updated_at_ms=7)
        first.save_matter_revision(replace(base, title="private"))
        second.save_matter_revision(base)
        second.save_matter_revision(replace(base, rev=1, updated_at_ms=10, title="过期"))
        snapshot = ReadOnlyMemoryView(second).query(MemoryQuery("alice", as_of_ms=11))
        assert snapshot.policy_rev is None and snapshot.matters[0].rev == 2
        assert "private" not in snapshot.text and "过期" not in snapshot.text


def test_tesseract_word_confidence():
    tsv = ("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
           "4\t1\t1\t1\t1\t0\t0\t0\t30\t20\t-1\t\n"
           "5\t1\t1\t1\t1\t1\t0\t0\t30\t20\t92.3\t地点\n"
           "5\t1\t1\t1\t1\t2\t0\t0\t30\t20\t46.5\t展厅\n")
    assert perception._tesseract_result(tsv) == ("地点 展厅", 0.465)


def test_hybrid_promotion_remains_deferred_and_owner_bound(store):
    async def run():
        backend = ControlledBackend()
        rt = runtime(store, backend, initial_policy=PolicyRule(1, "alice"), enable_urgent_short_path=True)
        await rt.ingest_signal(signal(1, "别人的紧急告警", owner="bob"))
        with pytest.raises(PermissionError):
            await rt.handle_chat(ChatTurn("q", 2, "提醒我所有变更", owner="bob"))
        await rt.ingest_signal(signal(3, "【紧急福利】限时马上抢优惠券", owner="alice"))
        await rt.flush_and_drain()
        assert [req.purpose for req in backend.calls] == ["digest"]
        assert "别人的" not in backend.calls[0].user_prompt
        digest, = store.list_outbox()
        assert digest["owner"] == "alice" and digest["route"] == "digest"
        assert rt.metrics.short_urgent_triggered_count == 0

    asyncio.run(run())


def test_source_guard_and_busy_incident_then_model_correction(store):
    async def run():
        backend = ControlledBackend(hold="chat_qa")
        rt = runtime(store, backend, enable_urgent_short_path=True)
        chat = asyncio.create_task(rt.handle_chat(ChatTurn("q", 0, "今天什么天气？")))
        await asyncio.wait_for(backend.started.wait(), 1)
        await rt.ingest_signal(signal(1, "管线故障，马上关闭总阀", subject="管线故障"))
        delta, = rt._latest.values()
        state = rt._state(delta.matter_key)
        assert rt._can_send_short_notice(state, delta, rt._last_rule)
        for invalid in (replace(delta, rev=0), replace(delta, urgent=False), replace(delta, new_summary="故障"),
                        replace(delta, needs_model_disambiguation=True), replace(delta, change_kind=ChangeKind.CONFLICT),
                        replace(delta, source_event_ids=[delta.event_id, "missing"])):
            assert not rt._can_send_short_notice(state, invalid, rt._last_rule)
        assert not rt._can_send_short_notice(replace(state, confidence=0.8), delta, rt._last_rule)
        await rt.flush_and_drain()
        notice, = store.list_outbox()
        assert "关闭总阀" in notice["content"] and rt.metrics.short_urgent_saved_calls == 1
        backend.release.set()
        await chat
        await rt.ingest_signal(signal(2, "管线故障已取消，请恢复总阀"))
        await rt.flush_and_drain()
        assert [req.purpose for req in backend.calls] == ["chat_qa", "signal_matter"]
        assert store.list_outbox()[-1]["is_correction"] and rt.metrics.short_urgent_superseded_corrections == 1

    asyncio.run(run())
