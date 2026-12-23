"""Unit and end-to-end replay tests for low-concurrency Personal Agent runtime."""

from __future__ import annotations

import asyncio
from pathlib import Path

from pa.policy import PolicyEngine
from pa.reducer import MatterReducer, is_low_value_ack, select_effective_time
from pa.replay import run_conformal_pareto_sweep, run_preemption_benchmark, run_replay
from pa.schema import ActionRoute, ChangeKind, MatterState, Modality, SignalEnvelope
from pa.wake_gate import ConformalWakeGate, WakeAction

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_TRACE = REPO_ROOT / "benchmarks" / "traces" / "golden_meeting_storm"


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
    assert route_expired == ActionRoute.NOTIFY


def test_end_to_end_golden_trace_achieves_80pct_token_saving_and_nonblocking_chat() -> None:
    rep_b0 = asyncio.run(run_replay(GOLDEN_TRACE, policy_mode="direct", concurrency=1, speedup=25.0))
    rep_a = asyncio.run(run_replay(GOLDEN_TRACE, policy_mode="matter", concurrency=1, speedup=25.0))

    token_saving = 1.0 - (rep_a.total_tokens / rep_b0.total_tokens)
    assert token_saving >= 0.80, f"Expected >=80% token saving, got {token_saving:.2%}"
    assert rep_a.critical_recall == 1.0
    assert rep_a.false_interruptions == 0
    assert rep_a.delivered_digest_count == 1
    # Single-slot Chat TTFT under storm must be dramatically lower in A than FCFS B0
    assert rep_a.chat_ttft_p50_ms < rep_b0.chat_ttft_p50_ms * 0.4


def test_live_ocr_and_whisper_multimodal_pipeline() -> None:
    s3_trace = REPO_ROOT / "benchmarks" / "traces" / "s3_internship_interview_dedup"
    s1_trace = REPO_ROOT / "benchmarks" / "traces" / "s1_lab_meeting_storm"

    rep_s3 = asyncio.run(run_replay(s3_trace, policy_mode="matter", concurrency=1, speedup=25.0, live_perception=True))
    by_id = {p.event_id: p for p in rep_s3.perception_stats}
    assert by_id["cal-iv-f2-static"].skipped_by_tier1 is True
    assert by_id["cal-iv-f3-cursor"].skipped_by_tier2 is True
    assert by_id["mic-silence-01"].engine == "vad-silence-gate"
    assert "15:30" in by_id["cal-iv-f4-1530"].extracted_text
    assert "三点半" in by_id["voice-memo-iv-1530"].extracted_text or "15:30" in by_id["voice-memo-iv-1530"].extracted_text

    rep_s1_b0 = asyncio.run(run_replay(s1_trace, policy_mode="direct", concurrency=1, speedup=25.0, live_perception=True))
    rep_s1_a = asyncio.run(run_replay(s1_trace, policy_mode="matter", concurrency=1, speedup=25.0, live_perception=True))
    assert (1.0 - rep_s1_a.total_tokens / rep_s1_b0.total_tokens) >= 0.85
    assert rep_s1_a.critical_recall == 1.0
    assert rep_s1_a.false_interruptions == 0


def test_conformal_wake_gate_calibration_and_load_modulation() -> None:
    traces_root = REPO_ROOT / "benchmarks" / "traces"
    results = run_conformal_pareto_sweep(traces_root, alphas=(0.02, 0.05, 0.15))
    assert len(results) == 3
    for r in results:
        assert r.empirical_fnr <= r.alpha + 1e-6
        assert r.empirical_suppression_rate >= 0.40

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
    by_mode = {r.preempt_mode: r for r in rows}

    # Preemption must drastically cut single-slot user Chat TTFT vs passive non-preemptive wait
    assert by_mode["prefix_resume"].chat_ttft_ms < by_mode["none"].chat_ttft_ms * 0.35
    assert by_mode["prefix_resume"].preemptions_triggered == 1
    assert by_mode["prefix_resume"].resumes_completed == 1
    assert by_mode["prefix_resume"].cached_tokens_on_resume > 0


def test_unseen_domain_guided_json_matter_graph_and_policy_ast() -> None:
    s6_trace = REPO_ROOT / "benchmarks" / "traces" / "s6_unseen_domains_ci_and_flight"
    rep_b0 = asyncio.run(
        run_replay(s6_trace, policy_mode="direct", concurrency=1, speedup=20.0, live_perception=True)
    )
    rep_a = asyncio.run(
        run_replay(
            s6_trace,
            policy_mode="matter",
            concurrency=1,
            speedup=20.0,
            live_perception=True,
            semantic_mode="hybrid",
            use_llm_policy_compiler=True,
        )
    )
    assert (1.0 - rep_a.total_tokens / rep_b0.total_tokens) >= 0.65
    assert rep_a.critical_recall == 1.0
    assert rep_a.false_interruptions == 0


