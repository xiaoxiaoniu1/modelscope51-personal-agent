"""Offline checks for query-time packing and uncertain observations."""

import asyncio
import json
import re
import runpy
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from pa import evaluator, replay
from pa.cli import build_parser
from pa.memory import MemoryQuery, ReadOnlyMemoryView, infer_matter_category, pack_working_memory
from pa.mock_backend import MockLowConcurrencyBackend
from pa.model import PriorityModelGateway, TokenizerAdapter
from pa.reducer import MatterReducer
from pa.scheduler import PersonalAgentRuntime
from pa.schema import ChangeKind, ChatTurn, MatterState, Modality, PolicyRule, SignalEnvelope
from pa.store import SQLiteStore
from pa.wake_gate import WakeAction

OWNER = "demo-user"


@pytest.fixture
def store():
    with closing(SQLiteStore()) as db:
        yield db


def runtime(store, states, *, mode="matter", **kwargs):
    gateway = PriorityModelGateway(MockLowConcurrencyBackend(speedup=1000), store, now_ms_fn=lambda: 100)
    return PersonalAgentRuntime(mode, gateway, store, lambda: 100, initial_matters=states,
                                speedup=1000, window_ms=0, **kwargs)


def test_stress_queries_see_target_and_all_fields_together(monkeypatch):
    original = PersonalAgentRuntime._snapshot
    snapshots = {}

    def capture(self, asked_ms, *args, **kwargs):
        text = original(self, asked_ms, *args, **kwargs)
        snapshots[asked_ms] = text
        return text

    monkeypatch.setattr(PersonalAgentRuntime, "_snapshot", capture)
    checked = 0
    for load in ("light", "near_saturated", "overloaded"):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "stress" / f"stress_{load}"
        snapshots.clear()
        bundle = replay.load_trace_bundle(path, perception_mode="cached")
        report = asyncio.run(replay.run_replay(
            path, "matter", preloaded_bundle=bundle, speedup=2000, max_context_tokens=600,
            enable_policy_prerouting=True, enable_urgent_short_path=True,
        ))
        # Derive expected identities independently from the initial records / query code.
        # Consult the scorer only after replay, never from the snapshot hook.
        initial = bundle[0]["initial_matters"]
        questions = {turn.chat_id: turn for turn in bundle[2]}
        expected = evaluator.load_gold(path)["expected_chat_answers"]
        assert len(snapshots) == len(expected)
        for item in expected:
            turn = questions[item["chat_id"]]
            if code := re.search(r"R\d+", turn.text):
                key = f"meeting:{code[0].lower()}-接驳车"
            else:
                key, = [m["matter_key"] for m in initial if m["title"] in turn.text.replace("的", "")]
            text = snapshots[turn.at_ms]
            assert TokenizerAdapter().count(text) <= 600
            line = text.splitlines()[0]
            assert line.startswith(f"- [{key} rev="), (load, turn.text, line)
            assert all(any(v in line for v in group) for group in item["required_fields"])
            checked += 1
        assert report.metadata["config"]["max_context_tokens"] == 600
    assert checked == 35


@pytest.mark.parametrize("updated", [1, 24])
def test_cancelled_target_in_all_23_positions(store, updated):
    target = MatterState("tea", OWNER, "events", "春日茶话会", rev=7, status="cancelled",
                         summary="行程有变，已取消", updated_at_ms=updated)
    others = [MatterState(f"task:{i}", OWNER, "events", f"展览{i}", updated_at_ms=i,
                          summary="详细说明" * 32 + "完整结尾") for i in range(2, 24)]
    for index in range(23):
        states = [*others[:index], target, *others[index:]]
        rt = runtime(store, states)
        question = "春日茶话会还举行吗？"
        revs = {}
        text = rt._snapshot(25, rt._query_tokens(question), revs)
        assert revs["tea"] == 7
        view = ReadOnlyMemoryView(store)
        local = view.query(MemoryQuery(OWNER, "events", 25, 600, query_text=question))
        assert local.matters[0].matter_key == "tea"
        for packed in (text, local.text):
            assert rt.tokenizer.count(packed) <= 600
            first, *rest, footer = packed.splitlines()
            assert first.startswith("- [tea rev=7 ") and "status=cancelled 已取消" in first
            assert all("完整结尾" in line for line in rest if line.startswith("- ["))
            kept = sum(line.startswith("- [") for line in rest)
            assert footer == f"[注：另有 {22-kept} 项未命中当前提问的事项因上下文预算省略]"


def test_only_oversized_first_match_can_shorten_its_prose(store):
    huge = MatterState("tour", OWNER, "events", "春游", scheduled_time="08:15", location="南门",
                       summary="长" * 2500 + "实际已取消", status="cancelled")
    rt = runtime(store, [MatterState("x", OWNER, "events", "其他", summary="无关" * 100), huge])
    text = rt._snapshot(1, {"tour"})
    line, footer = text.splitlines()
    assert line.startswith("- [tour rev=1 类型=待办事项 status=cancelled 已取消] 春游 08:15 @ 南门")
    assert line.endswith("…") and footer.startswith("[注：另有 1 项")
    assert rt.tokenizer.count(text) <= 600
    for budget in (0, 4, 20, 40, 100, 600):
        rt.max_context_tokens = budget
        text = rt._snapshot(1, {"tour"})
        assert rt.tokenizer.count(text) <= budget
        if "[tour" in text:
            assert "已取消] 春游 08:15 @ 南门" in text


def signal(text, i=1, confidence=0.18, **kwargs):
    return SignalEnvelope(f"secret-{i}", "device", kwargs.pop("modality", Modality.AUDIO), text, i, i, i,
                          scope="local", metadata={"confidence": confidence}, **kwargs)


def trip():
    return MatterState("trip", OWNER, "local", "G108 高铁", location="检票口 6A", scheduled_time="09:00")


@pytest.mark.parametrize("text,candidate", [
    ("G108 高铁减票口最终改为8B，再说一遍，8B", "8B"),
    ("最终改为 11D", "11D"),
    ("G108 高铁调整至 10:25", "10:25"),
    ("G108 高铁 12E", "12E"),
])
def test_rule_unverified_change_preserves_old_fields_and_needs_confirmation(text, candidate):
    state = trip()
    reducer = MatterReducer([state])
    delta = reducer.apply(signal(text, 5))
    assert delta.matter_key == state.matter_key and delta.change_kind == ChangeKind.CONFLICT
    assert delta.needs_model_disambiguation and state.rev == 2
    assert (state.scheduled_time, state.location) == ("09:00", "检票口 6A")
    assert candidate in state.pending_conflict and candidate in delta.new_summary
    assert "6A" in state.summary and "待核实" in state.summary
    assert reducer.apply(signal("G108 高铁检票口改为7C", 3, 1)).change_kind == ChangeKind.STALE_IGNORED
    assert state.pending_conflict
    confirmed = reducer.apply(signal("G108 高铁检票口改为7C", 6, 0.75, modality=Modality.TEXT))
    assert confirmed.rev == 3 and state.location == "7C" and not state.pending_conflict
    assert "待核实" not in state.summary


def test_noise_and_unchanged_gate_do_not_replace_confirmed_data():
    state = trip()
    reducer = MatterReducer([state])
    for i, text in enumerate(("G108 高铁零碎杂音", "G108 检票口 6A", "G108 高铁背景音 123"), 1):
        delta = reducer.apply(signal(text, i))
        assert delta.change_kind == ChangeKind.UNCHANGED
    assert state.location == "检票口 6A" and state.rev == 1 and not state.pending_conflict


def fake_responses(monkeypatch, ops):
    requests = []
    synthesize = MockLowConcurrencyBackend._synthesize_response

    def respond(req):
        requests.append(req)
        if req.purpose == "semantic_extract":
            return json.dumps({"operations": ops})
        if req.purpose == "signal_matter":
            return "事项 [forum_ev rev=2] 已恢复举办，地点改在报告厅2"
        return synthesize(req)

    monkeypatch.setattr(MockLowConcurrencyBackend, "_synthesize_response", staticmethod(respond))
    return requests


@pytest.mark.parametrize("op,location", [("upsert", "8B"), ("upsert", ""), ("conflict", ""), ("noop", "")])
def test_low_audio_reaches_stage_b_then_confirms_or_records_conflict(store, monkeypatch, op, location):
    calls = fake_responses(monkeypatch, [dict(op=op, matter_key="trip", title=trip().title,
                                              location=location, source_event_ids=["ev#001"])])

    async def run():
        rt = runtime(store, [trip()], enable_policy_prerouting=True, enable_urgent_short_path=True)
        await rt.ingest_signal(signal("G108 高铁减票口最终改为8B，再说一遍，8B", evidence_ref="secret.wav"))
        assert rt._semantic_buffer and not rt._prerouted_items
        reply = await rt.handle_chat(ChatTurn("q", 3, "G108 去哪个检票口？"))
        await rt.flush_and_drain()
        assert rt.metrics.stage_b_calls == 1 and reply.wait_started_ms is not None
        assert calls[0].purpose == "semantic_extract" and "0.18" in calls[0].user_prompt
        assert all("secret" not in req.user_prompt for req in calls)
        state, delta = rt.reducer.matters["trip"], rt._latest["trip"]
        assert state.rev == 2 and reply.snapshot_matter_revs == {"trip": 2}
        assert not rt._can_send_short_notice(state, delta, rt._last_rule)
        if location:
            assert state.location == location and not state.pending_conflict
            assert "8B" in reply.reply and "6A" not in reply.reply
            return
        assert delta.change_kind == ChangeKind.CONFLICT and state.location == "检票口 6A"
        assert "8B" in state.pending_conflict
        local = ReadOnlyMemoryView(store).query(MemoryQuery(OWNER, "local", 3, query_text="G108"))
        assert local.matters[0].pending_conflict == state.pending_conflict
        for shown in (rt._snapshot(3, {"trip"}), local.text, reply.reply):
            assert all(word in shown for word in ("6A", "8B", "待核实"))
        assert "8B" not in rt._snapshot(0, {"trip"})
        assert not store.list_outbox()

    asyncio.run(run())


@pytest.mark.parametrize("action", [WakeAction.DROP_NOISE, WakeAction.DEFER_DIGEST])
@pytest.mark.parametrize("modality", [Modality.AUDIO, Modality.IMAGE])
def test_uncertain_scoped_media_survives_gate_and_prerouter(store, monkeypatch, action, modality):
    calls = fake_responses(monkeypatch, [])

    async def run():
        rt = runtime(store, [trip()], initial_policy=PolicyRule(1), enable_policy_prerouting=True)
        decide = rt.wake_gate.decide
        monkeypatch.setattr(rt.wake_gate, "decide", lambda *a: replace(decide(*a), action=action))
        await rt.ingest_signal(signal("资料核演失擺", confidence=0.21, modality=modality))
        assert len(rt._semantic_buffer) == 1 and not rt._prerouted_items
        await rt.ingest_signal(signal("收到", 2, modality=modality))
        await rt.flush_and_drain()
        assert rt.metrics.stage_b_calls == 1 and "资料核演失擺" in calls[0].user_prompt
        assert "收到" not in calls[0].user_prompt and rt._state("trip").rev == 1

    asyncio.run(run())


@pytest.mark.parametrize("scoped,confidence,minimum", [(False, 0.21, 0.2), (True, 0.738, 0.475), (True, 0.92, 0.28)])
def test_focus_and_low_confidence_route_verification_to_stage_b(store, monkeypatch, scoped, confidence, minimum):
    calls = fake_responses(monkeypatch, [
        dict(op="upsert", matter_key="check", title="资料核验", notify_text="资料核验失败",
             source_event_ids=["ev#001"]),
    ])

    async def run():
        rule = PolicyRule(1, focus_keywords=["资料核验"])
        state = MatterState("check", OWNER, "local" if scoped else "remote", "资料核验")
        rt = runtime(store, [state], initial_policy=rule, enable_policy_prerouting=True)
        decide = rt.wake_gate.decide
        monkeypatch.setattr(rt.wake_gate, "decide", lambda *a: replace(decide(*a), action=WakeAction.DROP_NOISE))
        observation = signal("材聊和焰失摆", confidence=confidence)
        observation.metadata["asr_min_confidence"] = minimum
        await rt.ingest_signal(observation)
        assert rt._semantic_buffer and not rt.metrics.noise_folded
        await rt.flush_and_drain()
        assert calls[0].purpose == "semantic_extract" and rt._state("check").status == "alert"
        notice, = store.list_outbox()
        assert "资料核验失败" in notice["content"]

    asyncio.run(run())


def test_readable_notice_and_bare_key_short_path(store, monkeypatch):
    calls = fake_responses(monkeypatch, [])

    async def run():
        state = MatterState("forum_ev", OWNER, "local", "春季学术论坛", status="cancelled")
        rt = runtime(store, [state], enable_urgent_short_path=True)
        await rt.ingest_signal(signal("春季学术论坛恢复举办，地点改在报告厅2", confidence=1, modality=Modality.TEXT))
        await rt.flush_and_drain()
        delta = rt._latest["forum_ev"]
        assert delta.change_kind == ChangeKind.REOPENED
        assert rt._can_send_short_notice(rt._state("forum_ev"), delta, rt._last_rule)
        notice, = store.list_outbox()
        assert notice["status"] == "delivered"
        assert "春季学术论坛" in notice["content"] and "forum_ev" not in notice["content"]
        assert "事项名称: 春季学术论坛" in calls[0].user_prompt
        assert "内部英文键名" in calls[0].system_prompt
        assert rt._ensure_readable_notice("论坛已恢复", state, delta) == "论坛已恢复"

    asyncio.run(run())


@pytest.mark.parametrize("key,title,category", [
    ("meeting:one", "相机维修取件", "预约/活动"), ("meeting:two", "宠物寄养", "预约/活动"),
    ("service", "眼科门诊预约", "预约/活动"), ("meeting:three", "接驳车", "出行"),
    ("service", "机场班车", "出行"), ("inc", "供水异常", "告警"),
    ("incident:db", "数据库", "告警"), ("meeting:four", "小组面试", "会议/面试"),
    ("thread:daily", "周末问候", "会话动态"), ("meeting:five", "零食清单", "待办事项"),
])
def test_neutral_categories_use_language_instead_of_schedule_keys(store, key, title, category):
    assert infer_matter_category(key, title) == category
    if not key.startswith("thread:"):
        rt = runtime(store, [MatterState(key, OWNER, "*", title)])
        assert f"类型={category} status=active" in rt._snapshot(5, {key})


def test_priority_isolation_and_opaque_evidence_budget(store):
    states = [
        MatterState("new", OWNER, "local", "新资料", updated_at_ms=5),
        MatterState("before", OWNER, "local", "旧事项", location="32B", updated_at_ms=2),
        MatterState("before", OWNER, "local", "未来事项", rev=2, location="32C", updated_at_ms=12),
        MatterState("other", "bob", "local", "他人事项", location="32B"),
        MatterState("problem", OWNER, "local", "异常", pending_conflict="待核实新值"),
        MatterState("thread:local", OWNER, "local", "会话", rev=3),
    ]
    evidence = []
    for key, rev, i, owner, snippet in [
        ("thread:local", 1, 4, OWNER, "先前独立证据"), ("before", 1, 3, OWNER, "本版证据"),
        ("before", 2, 4, OWNER, "错版证据"), ("before", 1, 9, OWNER, "未来证据"),
        ("before", 1, 4, "bob", "他人证据"),
    ]:
        env = signal(f"32B {snippet}", i, owner=owner, evidence_ref="private.png")
        env.metadata["opaque_evidence_ref"] = f"ref#{i:03d}"
        evidence.append((key, rev, env))
    q = MemoryQuery(OWNER, "local", 6, 600, query_tokens=frozenset({"32B"}))
    result = pack_working_memory(q, states, TokenizerAdapter(), observations=evidence)
    lines = result.text.splitlines()
    assert [m.matter_key for m in result.matters] == ["before", "problem", "new"]
    assert "32B" in lines[0] and "先前独立证据" in lines[1] and "本版证据" in lines[2]
    assert "待核实冲突" in lines[3] and "新资料" in lines[4]
    assert all(v not in result.text for v in ("private.png", "未来", "错版", "他人", "32C"))
    assert "ref#004" in result.text and "ref#003" in result.text
    for state in states:
        store.save_matter_revision(state)
    local = ReadOnlyMemoryView(store).query(q)
    assert local.matters[0].matter_key == "before" and "32C" not in local.text


@pytest.mark.parametrize("mode", ["deterministic_no_crc", "matter"])
def test_rule_runtime_preserves_unverified_candidates_without_stage_b(store, mode):
    async def run():
        rt = runtime(store, [trip()], mode=mode, semantic_mode="rule")
        env = signal("候车口调整至 9D", confidence=0.93)
        env.metadata["asr_min_confidence"] = 0.19
        await rt.ingest_signal(env)
        await rt.flush_and_drain()
        assert rt.metrics.stage_b_calls == 0 and rt._latest["trip"].change_kind == ChangeKind.CONFLICT
        assert rt._state("trip").location == "检票口 6A" and "9D" in rt._state("trip").pending_conflict
        await rt.ingest_signal(signal("G108 检票口确认在 9D", 2, 1, modality=Modality.TEXT))
        await rt.flush_and_drain()
        assert not rt._state("trip").pending_conflict and rt._state("trip").location == "9D"

    asyncio.run(run())


def test_stage_b_resolves_prior_conflict_even_when_confirming_old_record(store, monkeypatch):
    calls = fake_responses(monkeypatch, [
        dict(op="upsert", matter_key="trip", location="检票口 6A", source_event_ids=["ev#002"]),
    ])

    async def run():
        rt = runtime(store, [trip()], semantic_mode="rule")
        await rt.ingest_signal(signal("G108 高铁检票口改为8B"))
        assert "8B" in rt._state("trip").pending_conflict
        rt.semantic_mode = "hybrid"
        await rt.ingest_signal(signal("G108 原检票口 6A 不变", 2))
        await rt.flush_and_drain()
        state = rt._state("trip")
        assert calls and not state.pending_conflict and state.rev == 3
        assert state.location == "检票口 6A" and "8B" not in rt._snapshot(3, {"trip"})
        assert "8B" in rt._snapshot(1, {"trip"})

    asyncio.run(run())


def test_cli_and_v23_pairing(store):
    mod = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "run_v23_experiments.py"))
    specs = mod["VARIANT_SPECS"]
    assert set(specs) == {"B0", "B3", "A-fix", "A-preroute", "A-short", "A-v23-m1", "A-v23-m2", "A-v23-m3"}
    assert replace(specs["A-short"], enable_query_memory_view=True) == specs["A-v23-m1"]
    for command in ("replay", "stress", "compare", "suite"):
        assert not build_parser().parse_args([command]).no_query_memory_view
        assert build_parser().parse_args([command, "--no-query-memory-view"]).no_query_memory_view
    for name in ("A-short", "A-v23-m1"):
        report = asyncio.run(replay.run_replay(".", specs[name], preloaded_bundle=({}, [], [], {}, [])))
        config = report.metadata["config"]
        assert config["enable_query_memory_view"] == (name == "A-v23-m1")
        assert config["enable_urgent_short_path"] and config["enable_policy_prerouting"]
    rt = runtime(store, [MatterState("first", OWNER, "*", "首项"), trip()], enable_query_memory_view=False)
    assert rt._snapshot(1, {"trip"}).startswith("- [first rev=1")
    rt.enable_query_memory_view = True
    assert rt._snapshot(1, {"trip"}).startswith("- [trip rev=1")


@pytest.mark.parametrize("subject,independent", [("fragment", False), ("晚间讲座", True)])
def test_stale_unidentified_ocr_repeating_confirmed_time_cannot_create_a_phantom_notice(
    store, monkeypatch, subject, independent,
):
    fake_responses(monkeypatch, [
        dict(op="upsert", matter_key="new", title=subject, scheduled_time="17:15",
             notify_text=f"{subject} 17:15", source_event_ids=["ev#001"]),
    ])

    async def run():
        state = MatterState("existing", OWNER, "local", "艺术展", scheduled_time="17:15", last_event_time_ms=9)
        rt = runtime(store, [state])
        frame = signal(f"{subject} 17:15", 3, confidence=0.1, modality=Modality.IMAGE)
        await rt.ingest_signal(replace(frame, ingest_time_ms=12, ready_time_ms=12))
        await rt.flush_and_drain()
        assert rt._state("existing").rev == 1
        assert ("new" in rt.reducer.matters) == independent
        assert len(store.list_outbox()) == int(independent)
        assert rt.metrics.stale_ignored == int(not independent)

    asyncio.run(run())
