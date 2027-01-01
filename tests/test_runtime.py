"""Unit and end-to-end replay tests for low-concurrency Personal Agent runtime."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from pa import evaluator
from pa.model import GenerationRequest, GenerationResult, MockLowConcurrencyBackend, estimate_tokens
from pa.perception import DEFAULT_WHISPER_MODEL
from pa.policy import PolicyEngine
from pa.reducer import MatterReducer, is_low_value_ack, select_effective_time
from pa.replay import (
    PREEMPT_MODES, load_trace_bundle, run_conformal_pareto_sweep, run_preemption_benchmark, run_replay, run_stress_test,
)
from pa.scheduler import POLICIES, PersonalAgentRuntime
from pa.schema import (
    ActionRoute, ChangeKind, ChatTurn, MatterState, Modality, RecoveryAction, SignalEnvelope, UsageRecord,
)
from pa.store import SQLiteStore
from pa.wake_gate import ConformalWakeGate, WakeAction

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_TRACE = REPO_ROOT / "benchmarks" / "traces" / "golden_meeting_storm"


def _has_live_ocr_and_asr() -> bool:
    has_ocr = (
        sys.platform == "darwin"
        or importlib.util.find_spec("rapidocr_onnxruntime") is not None
        or shutil.which("tesseract") is not None
    )
    has_asr = (
        ((shutil.which("whisper-cli") or shutil.which("whisper-cpp")) is not None and DEFAULT_WHISPER_MODEL.exists())
        or importlib.util.find_spec("faster_whisper") is not None
    )
    return has_ocr and has_asr


def test_ack_filter_and_spoken_chinese_time_extraction() -> None:
    assert is_low_value_ack("收到！")
    assert is_low_value_ack(" +1 ")
    assert is_low_value_ack("好的收到")
    assert not is_low_value_ack("今天组会改到九点半")

    # Must pick the effective target time ("还是十点" -> 10:00) over revoked time ("九点半")
    assert select_effective_time("刚才九点半那条通知作废，上午那个会还是十点开") == "10:00"
    assert select_effective_time("周一组会 改至 09:30") == "09:30"


def test_matter_reducer_a_to_b_to_a_and_stale_frame_protection() -> None:
    reducer = MatterReducer(
        initial_matters=[
            MatterState(
                matter_key="meeting:group-weekly",
                owner="demo-user",
                scope="lab-group",
                title="组会",
                rev=1,
                scheduled_time="10:00",
                location="201会议室",
                summary="组会 · 时间 10:00 · 地点 201会议室",
                last_event_time_ms=0,
            )
        ]
    )

    # 1. Screenshot updates 10:00 -> 09:30 (rev 2)
    d1 = reducer.apply(
        SignalEnvelope(
            event_id="e1",
            source="mac:calendar",
            modality=Modality.IMAGE,
            observed_text="周一组会 改至 09:30",
            event_time_ms=100,
            ingest_time_ms=110,
            ready_time_ms=120,
            evidence_ref="frame1.png",
        )
    )
    assert d1.change_kind == ChangeKind.UPDATED
    assert d1.rev == 2
    assert reducer.matters["meeting:group-weekly"].scheduled_time == "09:30"

    # 2. Group chat forwards same 09:30 info -> folded as UNCHANGED without bumping rev
    d_dup = reducer.apply(
        SignalEnvelope(
            event_id="e2",
            source="im:group",
            modality=Modality.TEXT,
            observed_text="今天组会改到 09:30",
            event_time_ms=200,
            ingest_time_ms=205,
            ready_time_ms=210,
        )
    )
    assert d_dup.change_kind == ChangeKind.UNCHANGED
    assert d_dup.rev == 2

    # 3. Colloquial voice note reverts back to 10:00 without naming "组会" -> resolved via Active Working Set, rev 3!
    d2 = reducer.apply(
        SignalEnvelope(
            event_id="e3",
            source="ext:phone-mic",
            modality=Modality.AUDIO,
            observed_text="刚才九点半那条通知作废，上午那个会还是十点开",
            event_time_ms=500,
            ingest_time_ms=520,
            ready_time_ms=550,
            evidence_ref="voice.wav",
        )
    )
    assert d2.matter_key == "meeting:group-weekly"
    assert d2.change_kind == ChangeKind.REVERTED
    assert d2.rev == 3
    assert reducer.matters["meeting:group-weekly"].scheduled_time == "10:00"

    # 4. Delayed old screenshot (event_time_ms=150 < 500) arrives at ready_time_ms=1800 -> STALE_IGNORED!
    d_stale = reducer.apply(
        SignalEnvelope(
            event_id="e4",
            source="mac:calendar",
            modality=Modality.IMAGE,
            observed_text="周一组会 改至 09:30",
            event_time_ms=150,
            ingest_time_ms=1750,
            ready_time_ms=1800,
            evidence_ref="stale.png",
        )
    )
    assert d_stale.change_kind == ChangeKind.STALE_IGNORED
    assert reducer.matters["meeting:group-weekly"].scheduled_time == "10:00"
    assert reducer.matters["meeting:group-weekly"].rev == 3


def test_conversational_policy_hot_reload_and_ttl_expiry() -> None:
    engine = PolicyEngine()
    rule = engine.apply_chat_customization(
        "接下来半小时，只提醒我组会变动，其他群消息晚点汇总",
        now_ms=1000,
    )
    assert rule.policy_rev == 2
    assert rule.default_action == ActionRoute.DIGEST
    assert rule.expires_at_ms == 1000 + 30 * 60 * 1000

    reducer = MatterReducer()
    casual_delta = reducer.apply(
        SignalEnvelope(
            event_id="c1",
            source="im:group",
            modality=Modality.TEXT,
            observed_text="下午茶点奶茶吗",
            event_time_ms=1200,
            ingest_time_ms=1205,
            ready_time_ms=1210,
        )
    )
    route_active, _ = engine.decide_route(casual_delta, now_ms=2000)
    assert route_active == ActionRoute.DIGEST

    # After 30-minute TTL expires, reverts automatically to base policy (rev 1)
    route_expired, active_after = engine.decide_route(casual_delta, now_ms=1000 + 31 * 60 * 1000)
    assert active_after.policy_rev == 1
    assert route_expired == ActionRoute.DIGEST
    structured = reducer.apply(_event(3, "答疑改到 16:20", 2000))
    assert engine.decide_route(structured, 1000 + 31 * 60 * 1000)[0] == ActionRoute.NOTIFY


def test_end_to_end_golden_trace_achieves_80pct_token_saving_and_nonblocking_chat() -> None:
    rep_b0 = asyncio.run(run_replay(GOLDEN_TRACE, policy_mode="direct", concurrency=1, speedup=25.0))
    rep_a = asyncio.run(run_replay(GOLDEN_TRACE, policy_mode="matter", concurrency=1, speedup=25.0))

    token_saving = 1.0 - (rep_a.total_tokens / rep_b0.total_tokens)
    assert token_saving >= 0.80, f"Expected >=80% token saving, got {token_saving:.2%}"
    assert rep_a.critical_recall == 1.0
    assert rep_a.false_interruptions == 0
    assert rep_a.delivered_digest_count == 1 and rep_a.digest_recall == 1.0
    _check_scoring(rep_a, GOLDEN_TRACE)
    # Single-slot Chat TTFT under storm must be dramatically lower in A than FCFS B0
    assert rep_a.chat_ttft_p50_ms < rep_b0.chat_ttft_p50_ms * 0.4


@pytest.mark.skipif(not _has_live_ocr_and_asr(), reason="Requires local OCR + Whisper ASR binaries/weights")
def test_live_ocr_and_whisper_multimodal_pipeline() -> None:
    s3_trace = REPO_ROOT / "benchmarks" / "traces" / "s3_internship_interview_dedup"
    s1_trace = REPO_ROOT / "benchmarks" / "traces" / "s1_lab_meeting_storm"

    rep_s3 = asyncio.run(run_replay(s3_trace, policy_mode="matter", concurrency=1, speedup=25.0, live_perception=True))
    by_id = {p.event_id: p for p in rep_s3.perception_stats}
    assert by_id["cal-iv-f2-static"].skipped_by_tier1 is True
    assert by_id["cal-iv-f3-cursor"].skipped_by_tier2 is True
    assert by_id["mic-silence-01"].engine == "vad-silence-gate"
    assert "15:30" in by_id["cal-iv-f4-1530"].extracted_text
    assert select_effective_time(by_id["voice-memo-iv-1530"].extracted_text) == "15:30"

    bundle = load_trace_bundle(s1_trace, live_perception=True)
    rep_s1_b0 = asyncio.run(run_replay(s1_trace, "direct", speedup=25, preloaded_bundle=bundle))
    rep_s1_a = asyncio.run(run_replay(s1_trace, "matter", speedup=25, preloaded_bundle=bundle))
    assert (1.0 - rep_s1_a.total_tokens / rep_s1_b0.total_tokens) >= 0.85
    assert rep_s1_a.critical_recall == 1.0
    assert rep_s1_a.false_interruptions == 0


def test_conformal_wake_gate_calibration_and_load_modulation() -> None:
    traces_root = REPO_ROOT / "benchmarks" / "calibration"
    results = run_conformal_pareto_sweep(traces_root, alphas=(0.02, 0.05, 0.15))
    assert len(results) == 3
    for r in results:
        assert r.empirical_fnr <= r.alpha + 1e-6
        assert (r.num_calibration, r.num_positives) == (216, 72)
        assert r.true_negative_filter_rate > 0.50
        assert r.dataset_hash and r.config_hash

    gate = ConformalWakeGate(alpha=0.03, tau_alpha=0.25)
    marginal_env = SignalEnvelope(
        event_id="m1",
        source="im:chat",
        modality=Modality.TEXT,
        observed_text="学校图书馆新增数据库试用说明文档",
        event_time_ms=100,
        ingest_time_ms=105,
        ready_time_ms=110,
    )
    d_idle = gate.decide(marginal_env, active_matters={}, utilization_rho=0.1)
    gate.reset_stream_state()
    d_overloaded = gate.decide(marginal_env, active_matters={}, utilization_rho=1.5)
    assert d_overloaded.tau_effective > d_idle.tau_effective
    assert d_idle.action in (WakeAction.WAKE_NOW, WakeAction.DEFER_DIGEST)


def test_single_slot_stream_preemption_and_prefix_cache_resume() -> None:
    rows = asyncio.run(run_preemption_benchmark(backend_kind="mock", speedup=15.0))
    assert len(rows) == 8
    for scenario in ("valid_state", "invalidated_state"):
        group = [r for r in rows if r.scenario == scenario]
        assert {r.preempt_mode for r in group} == set(PREEMPT_MODES)
        assert len({(r.prompt_bytes, r.prompt_tokens) for r in group}) == 1
        assert len({r.nonce for r in group}) == 4
    invalid = {r.preempt_mode: r for r in rows if r.scenario == "invalidated_state"}
    assert invalid["version_aware_resume"].recovery_action == "discard"
    assert invalid["version_aware_resume"].total_logical_tokens < invalid["prefix_resume"].total_logical_tokens
    by_mode = {r.preempt_mode: r for r in rows if r.scenario == "valid_state"}
    assert by_mode["version_aware_resume"].recovery_action == "resume"

    # Preemption must drastically cut single-slot user Chat TTFT vs passive non-preemptive wait
    assert by_mode["prefix_resume"].chat_ttft_ms < by_mode["none"].chat_ttft_ms * 0.35
    assert by_mode["prefix_resume"].preemptions_triggered == 1
    assert by_mode["prefix_resume"].resumes_completed == 1
    assert by_mode["prefix_resume"].cached_tokens_on_resume > 0


@pytest.mark.skipif(not _has_live_ocr_and_asr(), reason="Requires local OCR + Whisper ASR binaries/weights")
def test_unseen_domain_guided_json_matter_graph_and_policy_ast() -> None:
    s6_trace = REPO_ROOT / "benchmarks" / "traces" / "s6_unseen_domains_ci_and_flight"
    bundle = load_trace_bundle(s6_trace, live_perception=True)
    reports = [asyncio.run(run_replay(s6_trace, mode, speedup=20, preloaded_bundle=bundle,
                                      use_llm_policy_compiler=True)) for mode in ("direct", "matter")]
    for report in reports:
        assert any(u["purpose"] == "policy_compile" for u in report.usage_ledger)
        _check_accounting(report)
        _check_scoring(report, s6_trace)
    assert reports[1].total_tokens < reports[0].total_tokens
    assert reports[1].delivered_notify_count >= 1
    assert reports[1].false_interruptions == reports[1].wrong_fact_notifications == 0
    assert reports[1].chat_accuracy == 1.0
    assert any(u["purpose"] == "semantic_extract" for u in reports[1].usage_ledger)


def _check_scoring(report, trace):
    score = evaluator.evaluate_run(trace, report.outbox_items, report.chat_replies)
    for name, value in asdict(score).items():
        assert getattr(report, name) == value


def _check_accounting(report):
    assert report.total_tokens == sum(u["prompt_tokens"] + u["completion_tokens"] for u in report.usage_ledger)
    assert report.total_tokens == report.cached_tokens + report.uncached_prompt_tokens + report.completion_tokens
    assert report.total_tokens == report.server_reported_tokens + report.estimated_tokens + report.mock_simulated_tokens
    assert all(u["run_id"] == report.run_id for u in report.usage_ledger)


def _event(i, text, at=0):
    return SignalEnvelope(f"private-event-{i}", "office", Modality.TEXT, text, at, at, at,
                          evidence_ref=f"media/private-file-{i}.png")


def test_dropped_announcements_share_one_deferred_digest_without_immediate_calls():
    async def scenario():
        calls = []

        async def execute(req, **kwargs):
            calls.append(req.purpose)
            return SimpleNamespace(text=MockLowConcurrencyBackend._synthesize_response(req),
                                   discarded_or_rerouted=False, incomplete=False)

        gateway = SimpleNamespace(concurrency=1, current_utilization=lambda: 0, execute=execute)
        store = SQLiteStore()
        try:
            runtime = PersonalAgentRuntime("matter", gateway, store, lambda: 10, semantic_mode="llm")
            runtime.wake_gate = ConformalWakeGate(tau_alpha=1)
            news = ["图书角新增摄影画册", "附近公园开放露营用地"]
            for i, text in enumerate([*news, news[-1], "收到！", "短消息"]):
                await runtime.ingest_signal(_event(i, text, i))
            assert runtime.metrics.conformal_gated == 5 and runtime.metrics.noise_folded == 3
            assert not calls and not runtime._tasks and not runtime._semantic_buffer
            await runtime.flush_and_drain()
            assert calls == ["digest"]
            entry, = store.list_outbox()
            assert entry["route"] == "digest" and all(s in entry["content"] for s in news)
            assert len(entry["evidence_refs"]) == 2
        finally:
            store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["direct", "direct_priority", "custom_window", "deterministic_no_crc", "matter"])
def test_default_policy_routes_mixed_observations(mode):
    texts = ["合唱团移至文艺厅集合", "务必交回借用的器材", "周末新书推荐", "好的"]
    events = [_event(i, text, i) for i, text in enumerate(texts)]
    report = asyncio.run(run_replay(".", mode, speedup=50, ablation={"no_wake_gate": True},
                                    preloaded_bundle=({}, events, [], {}, [])))
    immediate = " ".join(e["content"] for e in report.outbox_items if e["route"] == "notify")
    digest, = [e["content"] for e in report.outbox_items if e["route"] == "digest"]
    assert "文艺厅" in immediate and "借用的器材" in immediate and "新书" not in immediate
    assert "新书" in digest and "好的" not in digest and "文艺厅" not in digest
    _check_accounting(report)


def test_mock_identity_and_best_question_match():
    prompt = """- key=task:fq186 | title=早班出行 | time=
- key=task:print | title=蓝天印务取件 | time=
【新到达信号】:
- [ev#001] 消息中心 • 实时动态 | 请留意FQ186站台改为R8
- [ev#002] 转发 | 蓝天印务南区取件门店移至东门店
- [ev#003] 消息中心 • 实时动态 | 西湖夜游提醒：今晚集合"""
    req = GenerationRequest("req", "t", "semantic_extract", "background", "", prompt)
    ops = json.loads(MockLowConcurrencyBackend._synthesize_response(req))["operations"]
    assert [op["matter_key"] for op in ops[:2]] == ["task:fq186", "task:print"]
    assert ops[2]["title"] == "西湖夜游"
    context = "- [m1] 森木一面 FQ186 13:30\n- [m2] 远山一面 SQ189 09:30\n"
    for question in ("森木一面几点？", "fq186 的一面时间？"):
        req = replace(req, purpose="chat_qa", user_prompt=context + "用户提问: " + question)
        reply = MockLowConcurrencyBackend._synthesize_response(req)
        assert "13:30" in reply and "09:30" not in reply
    req = replace(req, user_prompt=context + "用户提问: 森木一面几点，SQ189 呢？")
    reply = MockLowConcurrencyBackend._synthesize_response(req)
    assert "13:30" in reply and "09:30" in reply


@pytest.mark.parametrize("mode", [*POLICIES, "window"])
def test_fair_context_aliases_digest_and_isolation(mode, tmp_path, monkeypatch):
    prompts = []
    generate = MockLowConcurrencyBackend.generate

    async def capture(self, req, **kwargs):
        prompts.append(req)
        return await generate(self, req, **kwargs)

    monkeypatch.setattr(MockLowConcurrencyBackend, "generate", capture)
    bundle = ({"initial_matters": [{"matter_key": "lesson", "title": "排练", "location": "J731"}]},
              [_event(1, "重要的公告资料可以在新建的资料库中查看。"), _event(2, "之后才出现的消息", 600)],
              [ChatTurn("p", 0, "只提醒我火警，其他晚点汇总"), ChatTurn("q", 350, "排练在哪？")], {}, [])
    opts = dict(speedup=25, db_path=str(tmp_path / "runs.db"), preloaded_bundle=bundle,
                ablation={"no_wake_gate": True}, max_context_tokens=100)
    runs = [asyncio.run(run_replay(tmp_path, mode, **opts)) for _ in range(2)]
    assert runs[0].run_id != runs[1].run_id
    for report in runs:
        _check_accounting(report)
        if mode == "chat_only":
            assert report.llm_calls_signal == 0
        else:
            assert report.delivered_digest_count == 1
            assert any(o["route"] == "digest" and "media/private-file-2.png" in o["evidence_refs"]
                       for o in report.outbox_items)
        if mode in ("window", "custom_window"):
            assert report.policy_mode == "custom_window"
        if mode == "deterministic_no_crc":
            assert report.metadata["config"]["tau_drop"] == 0.24
            assert report.metadata["config"]["preempt_mode"] == "none"
    assert len(prompts) == sum(r.llm_calls_total for r in runs)
    for req in prompts:
        prompt = req.user_prompt + req.system_prompt
        assert "private-event-" not in prompt and "private-file-" not in prompt and "media/" not in prompt
        if req.purpose == "chat_qa":
            context = req.user_prompt.split("快照:\n")[1].split("\n\n")[0]
            assert "J731" in context and "之后才出现" not in context
            assert estimate_tokens(context) <= 100
            if mode not in ("matter", "deterministic_no_crc"):
                assert "资料库" in context and "ev#001" in context
        if req.purpose in ("signal_direct", "signal_batch", "digest"):
            assert "ref#" in req.user_prompt


def test_physical_gold_isolation(monkeypatch):
    calls = []
    generate = MockLowConcurrencyBackend.generate
    load = evaluator.load_gold

    async def capture(self, req, **kwargs):
        try:
            return await generate(self, req, **kwargs)
        finally:
            calls.append(req.purpose)

    def after_runtime(path):
        calls.append("scored")
        return load(path)

    monkeypatch.setattr(MockLowConcurrencyBackend, "generate", capture)
    monkeypatch.setattr(evaluator, "load_gold", after_runtime)
    bundle = load_trace_bundle(GOLDEN_TRACE)
    assert bundle[3] is None and not calls
    report = asyncio.run(run_replay(GOLDEN_TRACE, "matter", preloaded_bundle=bundle, speedup=20))
    assert calls[-2:] == ["digest", "scored"] and calls.count("scored") == 1
    assert len(calls) == report.llm_calls_total + 1


@pytest.mark.skipif(not _has_live_ocr_and_asr(), reason="Requires local OCR + Whisper ASR binaries/weights")
def test_s12_dependent_vs_independent_chat():
    trace, = (REPO_ROOT / "benchmarks/blind_test").glob("s12_*")
    report = asyncio.run(run_replay(trace, "matter", speedup=15, live_perception=True))
    turns = {c["query_kind"]: c for c in report.chat_replies}
    assert turns["independent"]["waited_dependency_ms"] == 0
    assert not turns["independent"]["inferred_dependent"]
    dependent = turns["dependent"]
    assert dependent["inferred_dependent"] and not dependent["dependency_timed_out"]
    latest = next(d for d in reversed(report.event_decisions) if d["stage"] == "route")
    assert dependent["snapshot_matter_revs"][latest["matter_key"]] == latest["matter_rev"]
    if not report.stage_b_calls:
        assert dependent["waited_dependency_ms"] == 0 and dependent["wait_started_ms"] is None
    ledger = {u["request_id"]: u for u in report.usage_ledger if u["purpose"] == "chat_qa"}
    for chat in turns.values():
        usage = ledger[chat["request_id"]]
        assert (chat["submitted_ms"], chat["first_token_ms"]) == (usage["submitted_ms"], usage["first_token_ms"])
    assert report.chat_accuracy == 1 and report.chat_first_correct_fact_p50_ms is not None
    assert all(c["first_visible_token_ms"] <= c["first_meaningful_token_ms"] <= c["done_ms"]
               for c in turns.values())
    _check_accounting(report)
    _check_scoring(report, trace)


def test_version_aware_recovery_decisions_and_digest():
    store = SQLiteStore()
    try:
        runtime = PersonalAgentRuntime("matter", SimpleNamespace(concurrency=1), store, lambda: 0)
        delta = runtime.reducer.apply(_event(1, "排练改到 13:00"))
        state = runtime.reducer.matters[delta.matter_key]
        req = GenerationRequest("req", "t", "signal_matter", "background", "", "",
                                bound_matter_key=delta.matter_key, bound_matter_rev=delta.rev, bound_policy_rev=1)
        validate = runtime._make_recovery_validator(replace(delta))
        assert validate(req, "", 0).action == RecoveryAction.RESUME
        other = runtime.reducer.apply(_event(2, "讲座通知"))
        batch = [delta, other]
        verify = runtime._make_recovery_validator(batch=batch)
        assert verify(req, "", 0).action == RecoveryAction.RESUME
        state.rev += 1
        state.summary = "排练改到 14:00"
        decision = validate(req, "", 1)
        assert decision.action == RecoveryAction.RESTART and "14:00" in decision.updated_user_prompt
        assert verify(req, "", 1).action == RecoveryAction.RESTART and batch == [other]
        assert runtime._make_recovery_validator(delta)(req, "", 1).action == RecoveryAction.DISCARD
        runtime._dispatched.clear()
        runtime._publish(delta, delta.new_summary, runtime.policy_engine.active_rule(0))
        decision = runtime._make_recovery_validator(replace(delta))(req, "", 2)
        assert decision.action == RecoveryAction.CORRECT and "[更正]" in decision.updated_user_prompt
        assert "private-file-" not in decision.updated_user_prompt
        runtime.policy_engine.apply_chat_customization("只提醒我紧急故障，其他忽略", 3)
        assert verify(req, "", 3).action == RecoveryAction.DISCARD
        assert validate(replace(req, bound_matter_rev=state.rev), "", 3).action == RecoveryAction.DISCARD
        state.status = "cancelled"
        assert validate(req, "", 4).action == RecoveryAction.DISCARD
    finally:
        store.close()


@pytest.mark.parametrize("outcome", ["reroute", "incomplete", "restart"])
def test_runtime_recovery_never_publishes_partial(outcome):
    async def scenario():
        store = SQLiteStore()
        captured = []

        async def execute(req, **kwargs):
            captured.append(req)
            usage = UsageRecord("t", req.request_id, 1, req.purpose, req.lane, "test", 2, 1, 0, 1, 2, 3)
            if req.purpose == "digest":
                return GenerationResult("已汇总", usage)
            assert req.bound_matter_rev == 1 and req.bound_policy_rev == 1
            if outcome == "incomplete":
                return GenerationResult("半句", usage, incomplete=True)
            if outcome == "reroute":
                await runtime.handle_chat(ChatTurn("p", 0, "只提醒我系统报错，其他晚点汇总"))
                decision = req.recovery_validator(req, "半句", 2)
                assert decision.action == RecoveryAction.REROUTE
                return GenerationResult("", usage, discarded_or_rerouted=True, recovery_action=decision.action)
            await runtime.ingest_signal(_event(2, "排练改到 16:00", 1))
            decision = req.recovery_validator(req, "半句", 2)
            assert decision.action == RecoveryAction.RESTART and "16:00" in decision.updated_user_prompt
            return GenerationResult("排练 16:00", usage, recovery_action=decision.action)

        try:
            gateway = SimpleNamespace(concurrency=1, current_utilization=lambda: 0, execute=execute)
            runtime = PersonalAgentRuntime("matter", gateway, store, lambda: 3, window_ms=0)
            await runtime.ingest_signal(_event(1, "排练改到 15:00"))
            await runtime.flush_and_drain()
            entry, = store.list_outbox()
            assert "半句" not in entry["content"]
            if outcome == "incomplete":
                assert "[降级模板]" in entry["content"] and "15:00" in entry["content"]
            elif outcome == "reroute":
                assert entry["route"] == "digest" and runtime.metrics.revoked_outbox_count == 1
                assert captured[-1].bound_policy_rev == 2
            else:
                assert entry["matter_rev"] == 2 and entry["evidence_refs"] == ["media/private-file-2.png"]
                assert len(captured) == 1
        finally:
            store.close()

    asyncio.run(scenario())


def test_open_loop_smoke_and_no_chat_metrics():
    report = asyncio.run(run_stress_test(speedup=100))
    stress = report.stress
    assert stress["duration_ms"] == 60_000 and stress["drain_ms"] >= 0
    assert stress["chat_ttft_ms"] and stress["chat_ttft_p95_ms"] is None
    assert max(s["active"] for s in stress["samples"]) == 1
    assert stress["peak_rss_bytes"] > 0
    _check_accounting(report)
    empty = asyncio.run(run_replay(".", "direct", preloaded_bundle=({}, [], [], {}, [])))
    assert empty.chat_ttft_p50_ms is None and empty.critical_notify_p50_ms is None


def test_prompt_privacy_and_real_gateway_reroute(monkeypatch):
    from pa.model import PriorityModelGateway

    async def scenario():
        loop = asyncio.get_running_loop()
        start = loop.time()
        store = SQLiteStore()
        backend = MockLowConcurrencyBackend(speedup=10)
        generate = backend.generate
        started = asyncio.Event()
        prompts = []

        def clock():
            return int((loop.time() - start) * 10000)

        async def capture(req, **opts):
            prompts.append(req)
            if req.purpose == "signal_matter":
                started.set()
                assert opts["abort_event"] is not None
                await asyncio.wait_for(opts["abort_event"].wait(), timeout=1)
            return await generate(req, **opts)

        monkeypatch.setattr(backend, "generate", capture)
        gateway = PriorityModelGateway(backend, store, now_ms_fn=clock)
        runtime = PersonalAgentRuntime("matter", gateway, store, clock, window_ms=0, semantic_mode="rule",
                                       use_llm_policy_compiler=True, ablation={"no_wake_gate": True})
        try:
            await runtime.ingest_signal(_event(1, "排练改到 16:00"))
            await asyncio.wait_for(started.wait(), timeout=1)
            await runtime.handle_chat(ChatTurn("p", clock(), "只提醒我系统报错，其他晚点汇总"))
            await runtime.flush_and_drain()
            assert gateway.stats.reroutes_completed == 1
            digest, = store.list_outbox()
            assert digest["route"] == "digest" and digest["evidence_refs"] == ["media/private-file-1.png"]
            runtime.semantic_mode = "llm"
            await runtime.ingest_signal(_event(2, "项目 X77 故障 private-event-2 media/private-file-2.png"))
            await runtime.handle_chat(ChatTurn("q", clock(), "X77 现在状态如何？"))
            await runtime.flush_and_drain()
            assert not runtime._in_flight_batches and not runtime._tasks
            mappings = dict(store.conn.execute("SELECT opaque_id, raw_value FROM opaque_mappings WHERE run_id=?",
                                               (store.run_id,)))
            assert mappings["ev#002"] == "private-event-2" and mappings["ref#002"] == "media/private-file-2.png"
            purposes = {req.purpose for req in prompts}
            assert purposes == {"signal_matter", "digest", "policy_compile", "semantic_extract", "chat_qa"}
            for req in prompts:
                visible = req.system_prompt + req.user_prompt
                assert "private-event" not in visible and "private-file" not in visible
                if req.purpose == "semantic_extract":
                    assert "ev#002" in visible and "ref#002" in visible
        finally:
            store.close()

    asyncio.run(scenario())


def test_window_exact_dedup_and_model_requested_digest():
    messages = [_event(1, "公园新开了书店"), _event(2, "公园新开了书店")]
    payload = ({}, messages, [], {}, [])
    for mode in ("direct", "direct_priority", "window"):
        result = asyncio.run(run_replay(".", mode, preloaded_bundle=payload, speedup=50))
        digest, = result.outbox_items
        assert digest["route"] == "digest"
        assert result.llm_calls_signal == (2 if mode == "window" else 3)
        assert len(digest["evidence_refs"]) == (1 if mode == "window" else 2)


def test_calibration_labels_held_out_and_required(tmp_path):
    from pa.replay import evaluate_thresholds

    folder = tmp_path / "custom"
    folder.mkdir()
    (folder / "manifest.json").write_text("{}")
    (folder / "events.jsonl").write_text(json.dumps(_event(1, "收到").to_dict()))
    with pytest.raises(FileNotFoundError):
        run_conformal_pareto_sweep(tmp_path)
    labels = folder / "event_labels.json"
    labels.write_text(json.dumps({"private-event-1": {"is_critical_positive": True}}))
    rows = run_conformal_pareto_sweep(tmp_path, (0.03,))
    assert rows[0].num_positives == 1 and rows[0].pass_all_fallback
    labels.write_text(json.dumps({"private-event-1": {"is_critical_positive": False}}))
    held_out, = evaluate_thresholds(tmp_path, rows)
    assert held_out["permanent_drop_fnr"] is None
    assert held_out["true_negative_filter_rate"] == held_out["overall_wake_suppression_rate"] == 0


@pytest.mark.parametrize("max_wait_s, has_location", [(1.0, False), (5.0, True)])
def test_unrelated_chat_preempts_without_waiting_for_guided_extraction(max_wait_s, has_location):
    async def scenario():
        store = SQLiteStore()
        ready, release = asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()
        start = loop.time()

        def now_ms():
            return int((loop.time() - start) * 1000)

        async def execute(req, **kwargs):
            submitted = now_ms()
            usage = UsageRecord("t", req.request_id, 1, req.purpose, req.lane, "test", 2, 1, 0,
                                submitted, submitted + 20, submitted + 30, usage_source="mock_simulated")
            if req.purpose == "semantic_extract":
                assert req.lane == "background" and req.preemptible
                ready.set()
                await release.wait()
                return GenerationResult(json.dumps({"operations": [{
                    "op": "upsert", "source_event_ids": ["ev#001"], "title": "排练",
                    "matter_key": "topic:one", "location": "Q98", "notify_text": "排练在 Q98",
                }]}), usage)
            assert req.lane == "foreground" and kwargs["respect_priority"]
            return GenerationResult(req.user_prompt, usage)

        gateway = SimpleNamespace(concurrency=1, current_utilization=lambda: 0, execute=execute)
        runtime = PersonalAgentRuntime("matter", gateway, store, now_ms, semantic_mode="llm",
                                       ablation={"no_wake_gate": True}, speedup=1.0, max_wait_s=max_wait_s)
        try:
            await runtime.ingest_signal(_event(1, "排练地点改为 Q98"))
            dependent = asyncio.create_task(runtime.handle_chat(ChatTurn("q", 0, "排练地点在哪里？")))
            await asyncio.wait_for(ready.wait(), 0.5)
            assert not dependent.done()
            independent = await asyncio.wait_for(runtime.handle_chat(ChatTurn("i", 0, "请问天气怎么样？")), 0.5)
            assert independent.waited_dependency_ms == 0 and "Q98" not in independent.reply
            # The user's question arrives before a two-second extraction completes.
            loop.call_later(2.0, release.set)
            response = await dependent
            assert ("Q98" in response.reply) == has_location
            assert response.waited_dependency_ms > 0
            assert response.request_id and response.request_id != independent.request_id
            assert response.submitted_ms >= response.asked_ms + response.waited_dependency_ms
            assert response.first_token_ms - response.submitted_ms == 20
            assert response.ttft_ms == response.submitted_ms - response.asked_ms + 20
            await runtime.flush_and_drain()
        finally:
            store.close()

    asyncio.run(scenario())
