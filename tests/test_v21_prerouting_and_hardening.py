"""Online-only routing, causal snapshots, gateway inheritance and accounting."""

import asyncio
import json
from contextlib import closing
from dataclasses import replace

import pytest

from pa.cli import build_parser
from pa.mock_backend import MockLowConcurrencyBackend
from pa.model import (
    GenerationRequest, GenerationResult, PreemptedStreamInterrupt, PriorityModelGateway,
    VersionAwareRecoveryController,
)
from pa.policy import PolicyEngine, looks_like_policy_instruction
from pa.reducer import MatterReducer
from pa.replay import run_replay, run_stress_test
from pa.scheduler import PersonalAgentRuntime
from pa.schema import (
    ActionRoute, BackendCapabilities, ChatTurn, MatterState, Modality, PolicyRule, RecoveryAction,
    SignalEnvelope, UsageRecord,
)
from pa.semantic import MATTER_OPS_JSON_SCHEMA, extract_universal_matter_ops
from pa.store import SQLiteStore

DND = "只提醒我消防演习，其他晚点汇总"


def signal(i, text, **kwargs):
    return SignalEnvelope(f"internal-{i}", "news", kwargs.pop("modality", Modality.TEXT), text, i, i + 1, i + 2,
                          evidence_ref=f"media/internal-{i}.png", **kwargs)


class Backend:
    """No wall-clock generation delays. Individual tests control admission with events."""

    capabilities = BackendCapabilities(supports_continue_final_message=True, supports_guided_json=True)

    def __init__(self):
        self.calls = []
        self.now = 100

    async def generate(self, req, submitted_ms, now_ms_fn, abort_event, assistant_prefix, attempt):
        self.calls.append(req)
        text = MockLowConcurrencyBackend._synthesize_response(req)
        usage = UsageRecord("t", req.request_id, attempt, req.purpose, req.lane, "test", 10, 3, 2,
                            submitted_ms, self.now, self.now, usage_source="mock_simulated")
        return GenerationResult(text, usage)


@pytest.fixture
def store():
    with closing(SQLiteStore()) as db:
        yield db


def runtime(store, backend=None, *, mode="llm", concurrency=1, **opts):
    backend = backend or Backend()
    def clock():
        return backend.now

    gateway = PriorityModelGateway(backend, store, concurrency=concurrency, now_ms_fn=clock)
    return PersonalAgentRuntime("matter", gateway, store, clock, semantic_mode=mode, window_ms=0,
                                enable_policy_prerouting=True, ablation={"no_wake_gate": True}, **opts)


def test_preroute_provenance_thread_qa_budget_and_digest(store):
    async def run():
        initial = [MatterState("topic:long", "demo-user", "news", "目录", summary="资料" * 200)]
        rt = runtime(store, initial_matters=initial, max_context_tokens=70)
        rule = await rt.handle_chat(ChatTurn("p", 0, DND))
        env = signal(1, "摄影展周六 13:40 在西馆开放")
        await rt.ingest_signal(env)
        item, = rt._prerouted_items
        assert rt.metrics.preroute_hits == rt.metrics.preroute_stage_b_skipped == 1
        assert not rt._semantic_buffer and not rt.gateway.backend.calls
        assert item.matter_key.startswith("thread:") and item.bound_policy_rev == rule.policy_rev
        assert item.delta.source_event_ids == [env.event_id]
        assert item.delta.evidence_refs == [env.evidence_ref]
        assert (item.env.source, item.delta.event_time_ms, item.delta.ready_time_ms) == ("news", 1, 3)
        state = rt.reducer.matters[item.matter_key]
        assert rt._snapshots[item.matter_key] == [state] and state.rev == item.matter_rev == 1
        row, = store.conn.execute("SELECT source, event_time_ms, ready_time_ms, payload_json FROM seen_events")
        assert tuple(row[:3]) == ("news", 1, 3) and json.loads(row[3])["evidence_ref"] == env.evidence_ref
        rev, = store.conn.execute("SELECT rev, evidence_json FROM matter_revisions WHERE matter_key=?",
                                  (item.matter_key,))
        assert rev[0] == 1 and json.loads(rev[1]) == [env.evidence_ref]
        decision, = [d for d in store.list_decisions() if d["stage"] == "preroute"]
        assert decision["policy_rev"] == rule.policy_rev and decision["decision"] == "digest"
        await rt.ingest_signal(signal(2, "其他展厅照常开放", subject="其他展厅"))
        answer = await rt.handle_chat(ChatTurn("q", 10, "摄影展几点在哪开放？"))
        assert answer.inferred_dependent and answer.snapshot_matter_revs[item.matter_key] == 1
        assert "13:40" in answer.reply and "西馆" in answer.reply
        prompt = next(r.user_prompt for r in rt.gateway.backend.calls if r.purpose == "chat_qa")
        assert "ref#001" in prompt and "internal-" not in prompt and env.observed_text in prompt
        await rt.flush_and_drain()
        digest, = store.list_outbox()
        assert digest["route"] == "digest" and env.observed_text in digest["content"]
        assert env.evidence_ref in digest["evidence_refs"] and item.delivered
        await rt.handle_chat(ChatTurn("restore", 20, "取消免打扰"))
        await rt.flush_and_drain()
        assert rt.metrics.preroute_promoted_count == 0

    asyncio.run(run())


@pytest.mark.parametrize("instruction,texts", [
    (DND, ["消防演习紧急通知"]),
    ("只提醒 GitHub CI 失败，其他晚点汇总", ["CI 失败", "GitHub CI 全部通过"]),
])
def test_focus_alert_and_opposite_polarity(store, instruction, texts):
    async def run():
        rt = runtime(store)
        await rt.handle_chat(ChatTurn("p", 0, instruction))
        for i, text in enumerate(texts):
            await rt.ingest_signal(signal(i, text))
        await rt.flush_and_drain()
        assert not rt._prerouted_items and rt.metrics.stage_b_calls == len(texts)
        entries = store.list_outbox()
        notice, = [e for e in entries if e["route"] == "notify" and e["status"] == "delivered"]
        assert texts[0] in notice["content"]
        if len(texts) > 1:
            digest, = [e for e in entries if e["route"] == "digest"]
            assert "通过" in digest["content"] and "通过" not in notice["content"]

    asyncio.run(run())


@pytest.mark.parametrize("text", [
    "取消免打扰", "关闭免打扰", "结束免打扰", "解除免打扰", "恢复正常提醒",
    "恢复默认提醒", "恢复全部提醒", "所有消息立即提醒", "全部立即提醒",
])
def test_explicit_restore(text):
    engine = PolicyEngine()
    engine.apply_chat_customization(DND, 1)
    assert looks_like_policy_instruction(text)
    rule = engine.apply_chat_customization(text, 2)
    assert rule.default_action == ActionRoute.NOTIFY and rule.policy_rev == 3
    assert engine.active_rule(10**8) is rule


@pytest.mark.parametrize("update", ["取消免打扰，恢复正常提醒", "只提醒摄影展，其他晚点汇总"])
def test_policy_change_promotes_once_and_bills_actual_usage(store, update):
    async def run():
        rt = runtime(store)
        await rt.handle_chat(ChatTurn("p", 0, DND))
        await rt.ingest_signal(signal(1, "摄影展周六开票"))
        item, = rt._prerouted_items
        assert rt._digest_buffer == [item.delta]
        latest = await rt.handle_chat(ChatTurn("m", 10, update))
        assert item.promoted and not rt._digest_buffer and rt.metrics.preroute_promoted_count == 1
        await rt.flush_and_drain()
        entry, = store.list_outbox()
        assert (entry["route"], entry["status"], entry["policy_rev"]) == ("notify", "delivered", latest.policy_rev)
        assert "摄影展" in entry["content"] and entry["evidence_refs"] == item.delta.evidence_refs
        assert rt.metrics.preroute_backfill_tokens == sum(u.total_tokens for u in store.list_usage()) == 13
        assert rt.metrics.stage_b_tokens == 0

    asyncio.run(run())


def test_expiry_schedules_digest_without_promoting_and_filters_superseded_items(store):
    async def run():
        backend = Backend()
        rt = runtime(store, backend, mode="rule")
        await rt.handle_chat(ChatTurn("p", 0, "接下来1分钟，" + DND))
        await rt.ingest_signal(signal(1, "春季讲座 13:40"))
        await rt.ingest_signal(signal(2, "读书会活动 15:00"))
        await rt.ingest_signal(signal(3, "春季讲座取消"))
        backend.now = 60_001
        await rt.handle_chat(ChatTurn("q", backend.now, "最近有什么消息？"))
        await rt.flush_and_drain()
        entry, = store.list_outbox()
        assert entry["route"] == "digest" and entry["policy_rev"] == 1
        assert "读书会" in entry["content"] and "春季讲座" not in entry["content"]
        assert rt.metrics.preroute_promoted_count == 0

    asyncio.run(run())


def test_existing_matter_cancel_reopen_reschedule_and_no_wait_for_wording(store):
    async def run():
        initial = MatterState("meeting:lesson", "demo-user", "group-chat", "排练", scheduled_time="11:00")
        rt = runtime(store, mode="rule", initial_matters=[initial])
        await rt.handle_chat(ChatTurn("p", 0, DND))
        for i, (text, status) in enumerate([
            ("排练取消", "cancelled"), ("排练重新安排在 12:00", "active"), ("排练改至 15:00", "active")
        ], 1):
            await rt.ingest_signal(signal(i, text))
            state = rt.reducer.matters[initial.matter_key]
            assert (state.rev, state.status) == (i + 1, status)
        assert state.scheduled_time == "15:00" and not rt._prerouted_items
        await rt.handle_chat(ChatTurn("restore", 20, "恢复全部提醒"))
        await rt.ingest_signal(signal(25, "排练改至 16:30"))
        assert rt._pending_matter_deltas and not rt._in_flight_batches
        reply = await rt.handle_chat(ChatTurn("q", 30, "排练几点？"))
        assert reply.wait_started_ms is None and reply.waited_dependency_ms == 0 and "16:30" in reply.reply
        await rt.flush_and_drain()

    asyncio.run(run())


def test_ack_short_updates_and_coded_shuttles(store):
    async def run():
        rt = runtime(store)
        await rt.handle_chat(ChatTurn("p", 0, DND))
        for i, text in enumerate(["收到", "+1", "G206 改 14A", "CI 失败"]):
            await rt.ingest_signal(signal(i, text))
        await rt.flush_and_drain()
        assert rt.metrics.noise_folded == 2 and rt.metrics.preroute_hits == 0
        prompt = " ".join(r.user_prompt for r in rt.gateway.backend.calls if r.purpose == "semantic_extract")
        assert "G206 改 14A" in prompt and "CI 失败" in prompt
        assert "收到" not in prompt and "+1" not in prompt

    asyncio.run(run())
    reducer = MatterReducer()
    keys = [reducer.apply(signal(i, text)).matter_key for i, text in enumerate(
        ["X517 班车 07:30", "X518 班车 08:20", "接驳车 Z321 10:30", "接驳车 Z322 11:30"]
    )]
    assert len(set(keys)) == 4 and all(k.startswith("meeting:") for k in keys)


def test_calibrated_gate_keeps_concise_status_and_subject_only_focus(store):
    async def run():
        rt = runtime(store)
        rt.wake_gate.enabled = True
        await rt.handle_chat(ChatTurn("p", 0, "只提醒 GitHub CI 失败，其他晚点汇总"))
        await rt.ingest_signal(signal(1, "编译失败", subject="CI"))
        await rt.ingest_signal(signal(2, "CI 成功"))
        await rt.ingest_signal(signal(3, "G206 改 14A"))
        await rt.ingest_signal(signal(4, "收到"))
        await rt.flush_and_drain()
        assert rt.reducer.matters["meeting:g206"].location == "14A"
        assert rt.metrics.noise_folded == 1 and rt.metrics.preroute_hits == 0
        notify, = [o for o in store.list_outbox() if o["route"] == "notify"]
        digest, = [o for o in store.list_outbox() if o["route"] == "digest"]
        assert "编译失败" in notify["content"] and "CI 成功" in digest["content"]

    asyncio.run(run())


def test_second_policy_change_before_backfill_preserves_digest(store):
    async def run():
        rt = runtime(store)
        await rt.handle_chat(ChatTurn("p", 0, DND))
        await rt.ingest_signal(signal(1, "摄影展周六开票"))
        await rt.handle_chat(ChatTurn("m", 10, "恢复全部提醒"))
        await rt.handle_chat(ChatTurn("p2", 20, DND))
        await rt.flush_and_drain()
        entry, = store.list_outbox()
        assert entry["route"] == "digest" and "摄影展" in entry["content"]
        assert rt.metrics.preroute_backfill_tokens == 0

    asyncio.run(run())


@pytest.mark.parametrize("env", [
    signal(1, "普通资料已发布", modality=Modality.IMAGE, metadata={"confidence": 0.81}),
    signal(1, "普通资料已发布", modality=Modality.AUDIO, metadata={"confidence": 0.6}),
    signal(1, "文档有更正"), signal(1, "此安排并非最终版本"), signal(1, "计划失效"),
    signal(1, "公共资料发布", subject="消防"), signal(1, "普通资料已发布", urgent_hint=True),
])
def test_uncertain_or_partly_matching_signal_requires_normal_extraction(store, env):
    async def run():
        rt = runtime(store)
        await rt.handle_chat(ChatTurn("p", 0, DND))
        await rt.ingest_signal(env)
        await rt.flush_and_drain()
        assert rt.metrics.preroute_hits == 0 and rt.metrics.stage_b_calls == 1

    asyncio.run(run())


def test_cross_modal_conflict_and_base_category_exceptions(store):
    async def run():
        rt = runtime(store)
        await rt.ingest_signal(signal(1, "现场讲座 17:30", scope="events"))
        await rt.handle_chat(ChatTurn("p", 0, DND))
        await rt.ingest_signal(signal(2, "植物园开放 08:00", modality=Modality.IMAGE))
        await rt.ingest_signal(signal(3, "植物园开放 09:00", modality=Modality.AUDIO))
        await rt.flush_and_drain()
        item, = rt._prerouted_items
        assert item.env.event_time_ms == 2
        prompts = " ".join(r.user_prompt for r in rt.gateway.backend.calls if r.purpose == "semantic_extract")
        assert "17:30" in prompts and "09:00" in prompts and "08:00" not in prompts

    asyncio.run(run())


class PausedBackend(Backend):
    def __init__(self, *purposes):
        super().__init__()
        self.started = {p: asyncio.Event() for p in purposes}
        self.release = {p: asyncio.Event() for p in purposes}

    async def generate(self, req, **kwargs):
        if req.purpose in self.started:
            self.started[req.purpose].set()
            await asyncio.wait_for(self.release[req.purpose].wait(), 2)
        return await super().generate(req, **kwargs)


def test_online_dependency_boost_and_no_oracle_branches(store):
    async def run():
        backend = PausedBackend("hold", "semantic_extract")
        rt = runtime(store, backend)
        gateway = rt.gateway
        hold = GenerationRequest("first", "t", "hold", "foreground", "", "")
        occupying = asyncio.create_task(gateway.execute(hold))
        await backend.started["hold"].wait()
        other = asyncio.create_task(gateway.execute(
            replace(hold, request_id="second", purpose="other", lane="background"), priority_rank=1, slack_ms=0,
        ))
        await rt.ingest_signal(signal(1, "航班 Y557 登机口改为 T9"))
        rt._flush_semantic()
        await asyncio.sleep(0)
        assert [w.rank for w in gateway._waiters] == [1, 1]
        chat = asyncio.create_task(rt.handle_chat(ChatTurn(
            "q", 10, "Y557 最新进展？", query_kind="policy", related_matters=["bogus"],
        )))
        await asyncio.sleep(0)
        assert [w.rank for w in gateway._waiters] == [1, 0]
        backend.release["hold"].set()
        await asyncio.wait_for(backend.started["semantic_extract"].wait(), 1)
        unrelated = asyncio.create_task(rt.handle_chat(ChatTurn(
            "unrelated", 10, "天气如何？", query_kind="dependent", related_matters=["Y557", "group-chat"],
        )))
        await asyncio.sleep(0)
        assert gateway.stats.preemptions_triggered == 0 and not chat.done()
        backend.now += 23
        backend.release["semantic_extract"].set()
        answer, other_answer, *_ = await asyncio.gather(chat, unrelated, occupying, other)
        assert not answer.is_policy_update and answer.inferred_dependent and "T9" in answer.reply
        assert (answer.wait_started_ms, answer.wait_ended_ms, answer.waited_dependency_ms) == (100, 123, 23)
        assert not other_answer.inferred_dependent and other_answer.wait_started_ms is None
        assert rt.policy_engine.active_rule(123).policy_rev == 1 and not gateway._boosts
        assert [r.purpose for r in backend.calls][:2] == ["hold", "semantic_extract"]
        assert (await rt.handle_chat(ChatTurn("p", 30, DND, query_kind="independent"))).is_policy_update
        await rt.flush_and_drain()

    asyncio.run(run())


def test_buffer_flush_late_commit_visible_without_future_leak(store, monkeypatch):
    from pa import scheduler

    original = scheduler.extract_universal_matter_ops

    async def late_commit(*args, **kwargs):
        updates = await original(*args, **kwargs)
        for delta, _ in updates:
            args[0].reducer.matters[delta.matter_key].updated_at_ms = 120
        return updates

    monkeypatch.setattr(scheduler, "extract_universal_matter_ops", late_commit)

    async def run():
        initial = MatterState("meeting:known", "demo-user", "group-chat", "园艺讲座", scheduled_time="10:00")
        rt = runtime(store, initial_matters=[initial])
        await rt.ingest_signal(signal(1, "园艺讲座改到 13:30"))
        assert rt._semantic_buffer
        rt.semantic_mode = "rule"
        await rt.ingest_signal(signal(30, "摄影排练 19:00"))
        reply = await rt.handle_chat(ChatTurn("q", 10, "园艺讲座几点？", query_kind="independent"))
        assert not rt._semantic_buffer and reply.wait_started_ms is not None
        assert reply.snapshot_matter_revs == {initial.matter_key: 2}
        assert "13:30" in reply.reply and not reply.dependency_timed_out
        prompt = next(r.user_prompt for r in rt.gateway.backend.calls if r.purpose == "chat_qa")
        assert "19:00" not in prompt
        await rt.flush_and_drain()

    asyncio.run(run())


def test_timeout_warns_and_keeps_update_alive(store):
    async def run():
        backend = PausedBackend("semantic_extract")
        initial = MatterState("meeting:one", "demo-user", "group-chat", "排练", scheduled_time="10:00")
        rt = runtime(store, backend, max_wait_s=0, concurrency=2, initial_matters=[initial])
        await rt.ingest_signal(signal(1, "排练改到 12:00"))
        rt._flush_semantic()
        await backend.started["semantic_extract"].wait()
        answer = await rt.handle_chat(ChatTurn("q", 10, "排练几点？"))
        assert answer.dependency_timed_out and answer.inferred_dependent
        assert answer.snapshot_matter_revs == {initial.matter_key: 1} and answer.first_correct_fact_ms is None
        assert "仍在核实中" in answer.reply
        prompt = backend.calls[0].user_prompt
        assert "[系统提示：与当前提问关联的最新信号仍在后台解析（等待超时）" in prompt
        assert "切勿将旧状态断言为最终最新事实。]" in prompt and "12:00" not in prompt
        assert not rt.gateway._boosts
        backend.release["semantic_extract"].set()
        await rt.flush_and_drain()
        assert rt.reducer.matters[initial.matter_key].scheduled_time == "12:00"

    asyncio.run(run())


def test_concurrent_foreground_query_prevents_prerouting(store):
    async def run():
        backend = PausedBackend("chat_qa")
        rt = runtime(store, backend)
        await rt.handle_chat(ChatTurn("p", 0, DND))
        query = asyncio.create_task(rt.handle_chat(ChatTurn("q", 3, "摄影展在哪？")))
        await backend.started["chat_qa"].wait()
        await rt.ingest_signal(signal(5, "摄影展在东侧大厅"))
        assert not rt._prerouted_items and rt._semantic_buffer
        backend.release["chat_qa"].set()
        await query
        assert not rt._active_query_tokens
        await rt.flush_and_drain()

    asyncio.run(run())


class InterruptedBackend(Backend):
    def __init__(self):
        super().__init__()
        self.streaming = asyncio.Event()
        self.chat_started = asyncio.Event()
        self.finish_chat = asyncio.Event()

    async def generate(self, req, **kwargs):
        result = await super().generate(req, **kwargs)
        if req.lane == "background" and kwargs["attempt"] == 1:
            self.streaming.set()
            await asyncio.wait_for(kwargs["abort_event"].wait(), 2)
            result.usage.status = "preempted"
            raise PreemptedStreamInterrupt("已确认", result.usage)
        if req.lane == "foreground":
            self.chat_started.set()
            await asyncio.wait_for(self.finish_chat.wait(), 2)
        return result


@pytest.mark.parametrize("hard_expiry,delivered", [(150, False), (300, True)])
def test_recovery_deadlines_and_retry_age(store, monkeypatch, hard_expiry, delivered):
    async def run():
        backend = InterruptedBackend()
        rt = runtime(store, backend, mode="rule")
        gateway = rt.gateway
        gateway.max_bg_wait_ms = 75
        original = gateway.execute

        async def with_deadlines(req, **kwargs):
            if req.purpose == "signal_matter":
                req = replace(req, deadline_ms=110, hard_expires_at_ms=hard_expiry)
            return await original(req, **kwargs)

        monkeypatch.setattr(gateway, "execute", with_deadlines)
        await rt.ingest_signal(signal(1, "排练改到 16:30"))
        await asyncio.wait_for(backend.streaming.wait(), 1)
        backend.now = 190
        chat = asyncio.create_task(rt.handle_chat(ChatTurn("q", 3, "天气如何？")))
        await asyncio.wait_for(backend.chat_started.wait(), 1)
        retry, = gateway._waiters
        assert retry.enqueued_ms == 100 and backend.now - retry.enqueued_ms >= gateway.max_bg_wait_ms
        backend.finish_chat.set()
        await chat
        await rt.flush_and_drain()
        assert gateway.stats.discards_completed == int(not delivered)
        assert gateway.stats.resumes_completed == int(delivered)
        assert bool(store.list_outbox()) == delivered
        if delivered:
            assert store.list_outbox()[0]["status"] == "delivered"
            assert store.list_usage()[-1].attempt == 2

    asyncio.run(run())


def test_hard_expiry_precedes_validator_and_legacy_deadline():
    def never_called(*_):
        pytest.fail("validator should not run after hard expiry")

    req = GenerationRequest("r", "t", "signal_matter", "background", "", "", deadline_ms=20,
                            hard_expires_at_ms=50, recovery_validator=never_called)
    decide = VersionAwareRecoveryController.decide
    result = decide(req, "prefix", 51, "version_aware_resume", BackendCapabilities())
    assert (result.action, result.reason) == (RecoveryAction.DISCARD, "hard_expired")
    result = decide(replace(req, recovery_validator=None), "", 21, "version_aware_resume", BackendCapabilities())
    assert (result.action, result.reason) == (RecoveryAction.DISCARD, "expired")


def test_guided_limits_for_every_slice():
    props = MATTER_OPS_JSON_SCHEMA["schema"]["properties"]["operations"]["items"]["properties"]
    assert props["source_event_ids"]["maxItems"] == 4
    fields = {"matter_key": 64, "title": 64, "scheduled_time": 32, "location": 64, "notify_text": 96}
    assert {k: props[k]["maxLength"] for k in fields} == fields

    class Capture:
        async def execute(self, req, **kwargs):
            count = req.user_prompt.count("id=ev#")
            assert 1 <= count <= 4 and req.max_tokens == min(420, 140 + 95 * count)
            assert "internal-" not in req.user_prompt
            return await Backend().generate(req, 0, None, None, "", 1)

    async def run():
        for count in (1, 2, 3, 4, 7):
            batch = [signal(i, f"公开消息 {i}") for i in range(count)]
            await extract_universal_matter_ops(Capture(), "t", "r", batch, {}, PolicyRule(1))

    asyncio.run(run())


def test_cli_replay_stress_and_evidence_based_false_routes():
    parser = build_parser()
    assert not parser.parse_args(["replay"]).policy_prerouting
    for cmd in ("replay", "compare", "suite", "stress"):
        assert parser.parse_args([cmd, "--policy-prerouting"]).policy_prerouting
    events = [signal(1, "摄影展周六开票"), signal(2, "画廊周日开放"), signal(3, "消防演习紧急通知")]
    gold = {"expected_matters": [
        {"matter_id": "gallery", "required_fields": [["画廊"]], "expected_evidence_any": [events[1].event_id]},
        {"matter_id": "photo", "required_fields": [["摄影展"]], "evidence_requirements": [events[0].evidence_ref]},
        {"matter_id": "fire", "required_fields": [["消防演习"]], "expected_evidence_any": [events[0].event_id]},
        {"matter_id": "other", "required_fields": [["赛艇"]], "expected_evidence_any": ["not-seen"]},
        {"matter_id": "digest", "expected_action": "digest", "expected_evidence_any": [events[0].event_id]},
    ]}
    opts = dict(preloaded_bundle=({}, events, [ChatTurn("p", 0, DND)], gold, []),
                ablation={"no_wake_gate": True}, semantic_mode="llm", speedup=100)
    off = asyncio.run(run_replay(".", "matter", **opts))
    on = asyncio.run(run_stress_test(enable_policy_prerouting=True, **opts))
    assert not off.metadata["config"]["enable_policy_prerouting"] and off.preroute_hits == 0
    assert on.metadata["config"]["enable_policy_prerouting"]
    assert on.preroute_hits == on.preroute_stage_b_skipped == on.preroute_false_route_count == 2
    assert on.missed_critical_count == 3
    assert all(d["skipped_stage_b"] for d in on.event_decisions if d["stage"] == "preroute")
    for report in (off, on):
        rows = [u for u in report.usage_ledger if u["purpose"] == "semantic_extract"]
        assert report.stage_b_calls == len(rows) == 1
        assert report.stage_b_tokens == sum(u["prompt_tokens"] + u["completion_tokens"] for u in rows)
        assert report.stage_b_wait_max_ms == report.stage_b_wait_p50_ms == rows[0]["exec_started_ms"] - rows[0]["submitted_ms"]
