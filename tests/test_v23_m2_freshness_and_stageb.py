"""Single-slot admission, live policy changes and source-bound audio evidence."""

import asyncio
import json
import runpy
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from pa import replay
from pa.cli import build_parser
from pa.mock_backend import MockLowConcurrencyBackend
from pa.model import GenerationRequest, GenerationResult, PriorityModelGateway
from pa.reducer import MatterReducer, is_corroborated_audio_update
from pa.scheduler import PersonalAgentRuntime
from pa.schema import (
    ActionRoute, ChangeKind, ChatTurn, MatterState, Modality, OutboxEntry,
    PolicyRule, RecoveryAction, RecoveryDecision, SignalEnvelope, UsageRecord,
)
from pa.store import SQLiteStore


DND = "免打扰，只提醒故障，其他晚点汇总"
RESTORE = "结束免打扰，恢复正常提醒"


@pytest.fixture
def store():
    with closing(SQLiteStore()) as db:
        yield db


class Backend:
    model_id = "offline"

    def __init__(self):
        self.now = 100
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = []
        self.ops = None

    async def generate(self, req, submitted_ms, attempt, assistant_prefix, **kwargs):
        assert not assistant_prefix
        self.calls.append(req)
        if req.purpose == "chat_qa":
            self.started.set()
            await asyncio.wait_for(self.release.wait(), 3)
        if req.purpose == "semantic_extract" and self.ops is not None:
            text = json.dumps({"operations": self.ops})
        else:
            text = MockLowConcurrencyBackend._synthesize_response(req)
        usage = UsageRecord(req.trace_id, req.request_id, attempt, req.purpose, req.lane, self.model_id,
                            10, 3, 2, submitted_ms, self.now, self.now, usage_source="mock_simulated")
        return GenerationResult(text, usage)


def runtime(store, mode="matter", **opts):
    backend = Backend()

    def clock():
        return backend.now

    gateway = PriorityModelGateway(backend, store, concurrency=1, now_ms_fn=clock)
    return PersonalAgentRuntime(mode, gateway, store, clock, window_ms=0,
                                ablation={"no_wake_gate": True}, **opts)


def signal(i, text, modality=Modality.TEXT, **metadata):
    return SignalEnvelope(f"private-event-{i}", "inbox", modality, text, i, i, i,
                          evidence_ref=f"media/private-{i}.wav", metadata=metadata)


async def wait_until(condition):
    async with asyncio.timeout(1):
        while not condition():
            await asyncio.sleep(0)


@pytest.mark.parametrize("case", ["unchanged", "short", "rebuild", "dnd"])
def test_first_admission_after_foreground_chat(store, case):
    async def run():
        rt = runtime(store, enable_urgent_short_path=case == "short")
        gateway = rt.gateway
        backend = gateway.backend
        chat = asyncio.create_task(rt.handle_chat(ChatTurn("q", 0, "天气如何？")))
        await asyncio.wait_for(backend.started.wait(), 1)
        # A less reliable first observation cannot take the deterministic shortcut.
        await rt.ingest_signal(signal(1, "版画课程定在09:00", confidence=0.8))
        await wait_until(lambda: len(gateway._waiters) == 1)
        key, = rt._latest
        backend.now += 1
        if case in ("short", "rebuild"):
            await rt.ingest_signal(signal(2, "版画课程改到10:30"))
            if case == "short":
                await wait_until(lambda: bool(store.list_outbox()))
                assert rt._dispatched[key] == 2 and rt.metrics.short_urgent_saved_calls == 1
            else:
                # Let the second debounce finish too, while Chat still holds the slot.
                await wait_until(lambda: not rt._pending_matter_deltas)
        elif case == "dnd":
            await rt.handle_chat(ChatTurn("mute", 5, "免打扰，其他晚点汇总"))
        assert not store.list_usage() and len(backend.calls) == 1
        backend.release.set()
        await chat
        await asyncio.gather(*rt._tasks)
        if case == "dnd":
            assert len(rt._digest_buffer) == 1 and not store.list_outbox()
            assert [u.purpose for u in store.list_usage()] == ["chat_qa"]
        await rt.flush_and_drain()
        rows = store.list_usage()
        entry, = store.list_outbox()
        report = replay._evaluate_run("t", "matter", 1, backend.model_id, rt, gateway, rows, [entry], {}, [])
        assert entry["status"] == "delivered"
        assert report.llm_calls_total == len(rows) == len(backend.calls)
        assert report.total_tokens == len(rows) * 13 == report.mock_simulated_tokens
        assert report.total_tokens == report.cached_tokens + report.uncached_prompt_tokens + report.completion_tokens
        assert all(u.attempt == 1 for u in rows)
        assert gateway.stats.restarts_completed == gateway.stats.preemptions_triggered == 0
        assert not gateway._waiters and gateway._active_total == gateway._active_bg == 0
        assert report.slot_entry_skipped_calls == rt.metrics.slot_entry_skipped_calls == (
            gateway.stats.slot_entry_discards + gateway.stats.slot_entry_reroutes
        )
        assert report.slot_entry_rebuilds == gateway.stats.slot_entry_rebuilds == (case == "rebuild")
        if case == "short":
            assert report.slot_entry_discards == 1 and len(rows) == 1
            assert entry["request_id"] == "" and entry["matter_rev"] == 2
            assert "10:30" in entry["content"] and "09:00" not in entry["content"]
            return
        bg, = [u for u in rows if u.lane == "background"]
        assert entry["request_id"] == bg.request_id == backend.calls[-1].request_id
        if case == "dnd":
            assert report.slot_entry_reroutes == 1 and bg.purpose == entry["route"] == "digest"
            assert "09:00" in entry["content"]
            return
        assert bg.purpose == "signal_matter" and entry["route"] == "notify"
        if case == "rebuild":
            assert bg.recovery_action == "restart" and bg.request_id == "matter-0002"
            assert backend.calls[-1].bound_matter_rev == entry["matter_rev"] == 2
            assert entry["evidence_refs"] == ["media/private-2.wav"]
            assert "10:30" in entry["content"] and "09:00" not in entry["content"]
            assert "ref#" in backend.calls[-1].user_prompt and "private" not in backend.calls[-1].user_prompt
        else:
            assert report.slot_entry_skipped_calls == 0 and bg.recovery_action == "none"
            assert entry["matter_rev"] == 1 and "09:00" in entry["content"]

    asyncio.run(run())


def test_expiry_precedence_zero_usage_and_correction_on_first_attempt(store):
    gateway = PriorityModelGateway(Backend(), store, preempt_mode="version_aware_resume",
                                   enable_slot_entry_freshness=True, now_ms_fn=lambda: 12)
    req = GenerationRequest("old", "t", "signal_matter", "background", "old", "old", hard_expires_at_ms=11,
                            recovery_validator=lambda *_: pytest.fail("expired request was validated"))
    callbacks = []
    result = asyncio.run(gateway.execute(req, on_usage=callbacks.append))
    u = result.usage
    assert result.discarded_or_rerouted and result.recovery_action == RecoveryAction.DISCARD
    assert u.status == "skipped_before_exec" and u.attempt == u.total_tokens == u.cached_tokens == 0
    assert u.first_token_ms == u.done_ms == u.slot_released_ms == u.exec_started_ms == 12
    assert not callbacks and not store.list_usage() and not gateway.backend.calls

    def correct(original, partial, now):
        assert partial == "" and now == 12
        return RecoveryDecision(RecoveryAction.CORRECT, "changed", "new system", "new text", 4, 5)

    updated = replace(req, request_id="update", hard_expires_at_ms=12, recovery_validator=correct)
    result = asyncio.run(gateway.execute(updated, on_usage=callbacks.append))
    sent, = gateway.backend.calls
    assert (sent.system_prompt, sent.user_prompt, sent.bound_matter_rev, sent.bound_policy_rev) == (
        "new system", "new text", 4, 5,
    )
    assert result.usage.attempt == 1 and result.recovery_action == RecoveryAction.CORRECT
    assert gateway.stats.slot_entry_rebuilds == gateway.stats.corrections_triggered == 1
    assert gateway.stats.restarts_completed == gateway._active_total == 0
    assert len(callbacks) == len(store.list_usage()) == 1


def lesson():
    return MatterState("lesson", "demo-user", "group-chat", "版画课程", scheduled_time="09:00")


@pytest.mark.parametrize("case", ["restore", "ttl", "remute", "disabled"])
def test_explicit_policy_change_only_backfills_current_structured_items(store, case):
    async def run():
        rt = runtime(store, initial_matters=[lesson()], enable_policy_prerouting=True,
                     enable_slot_entry_freshness=case != "disabled")
        await rt.handle_chat(ChatTurn("mute", 0, "接下来1分钟，" + DND))
        await rt.ingest_signal(signal(1, "版画课程改到10:00"))
        await rt.ingest_signal(signal(2, "版画课程改到11:00"))
        assert len(rt._digest_buffer) == 2 and not rt._prerouted_items
        if case == "ttl":
            rt.gateway.backend.now = 60_001
            rt._check_policy_expiry()
            assert not rt._digest_buffer
        else:
            await rt.handle_chat(ChatTurn("lift", 10, RESTORE))
            if case == "remute":
                await rt.handle_chat(ChatTurn("again", 20, DND))
        if case == "restore":
            assert not rt._digest_buffer and rt._dispatched["lesson"] == 3
        await rt.flush_and_drain()
        entry, = store.list_outbox()
        usage, = store.list_usage()
        assert entry["request_id"] == usage.request_id and entry["evidence_refs"] == ["media/private-2.wav"]
        assert "11:00" in entry["content"] and "10:00" not in entry["content"]
        if case == "restore":
            assert entry["route"] == "notify" and entry["matter_rev"] == 3
            assert rt.metrics.preroute_backfill_tokens == usage.total_tokens
        else:
            assert entry["route"] == usage.purpose == "digest" and not rt.metrics.preroute_backfill_tokens

    asyncio.run(run())


@pytest.mark.parametrize("preroute", [False, True])
def test_casual_load_deferred_and_cancelled_are_not_promoted(store, preroute):
    async def run():
        rt = runtime(store, initial_matters=[lesson()], enable_policy_prerouting=preroute)
        await rt.handle_chat(ChatTurn("mute", 0, DND))
        await rt.ingest_signal(signal(1, "大家午饭想吃什么"))
        assert len(rt._prerouted_items) == int(preroute)
        await rt.ingest_signal(signal(2, "版画课程改到10:00"))
        await rt.ingest_signal(signal(3, "版画课程已取消"))
        deferred = rt.reducer.apply(signal(4, "摄影讲座定在14:30"))
        rt._route(deferred, deferred=True)
        await rt.handle_chat(ChatTurn("lift", 5, RESTORE))
        thread, kept = rt._digest_buffer
        assert thread.matter_key.startswith("thread:") and kept == deferred
        await rt.flush_and_drain()
        entry, = store.list_outbox()
        assert entry["route"] == "digest" and "版画课程" not in entry["content"]
        assert entry["evidence_refs"] == ["media/private-1.wav", "media/private-4.wav"]

    asyncio.run(run())


def test_queued_digest_rebinds_policy_without_a_second_generation(store):
    async def run():
        rt = runtime(store, initial_matters=[lesson()])
        backend = rt.gateway.backend
        await rt.handle_chat(ChatTurn("mute", 0, DND))
        await rt.ingest_signal(signal(1, "版画课程改到10:00"))
        chat = asyncio.create_task(rt.handle_chat(ChatTurn("q", 2, "天气如何？")))
        await asyncio.wait_for(backend.started.wait(), 1)
        drain = asyncio.create_task(rt.flush_and_drain())
        await wait_until(lambda: len(rt.gateway._waiters) == 1)
        update = await rt.handle_chat(ChatTurn("new", 3, "只提醒火警，其他晚点汇总"))
        backend.release.set()
        await asyncio.gather(chat, drain)
        entry, = store.list_outbox()
        digest, = [r for r in backend.calls if r.purpose == "digest"]
        assert rt.metrics.slot_entry_rebuilds == 1 and f"规则v{update.policy_rev}" in digest.user_prompt
        assert entry["policy_rev"] == digest.bound_policy_rev == update.policy_rev
        assert entry["request_id"] == digest.request_id

    asyncio.run(run())


def test_repeated_reroute_and_sqlite_delivery_guard(store):
    rt = runtime(store, initial_matters=[lesson()])
    delta = rt.reducer.apply(signal(1, "版画课程改到10:00"))
    req = GenerationRequest("r", "t", "signal_matter", "background", "", "",
                            bound_matter_key="lesson", bound_matter_rev=delta.rev)
    check = rt._make_recovery_validator(delta)
    rt.policy_engine.apply_chat_customization(DND, 2)
    for _ in range(2):
        assert check(req, "", 3).action == RecoveryAction.REROUTE
    assert rt._digest_buffer == [delta]
    store.enqueue_outbox(OutboxEntry("done", "demo-user", "lesson", delta.rev, 1, ActionRoute.NOTIFY,
                                    "已通知", [], 0, 1, status="delivered", delivered_ms=1))
    rt.policy_engine.apply_chat_customization(RESTORE, 4)
    assert not rt._dispatched and check(req, "", 5).action == RecoveryAction.DISCARD


def trip():
    return MatterState("trip", "demo-user", "group-chat", "K572 列车", location="检票口 3A",
                       scheduled_time="09:00", history_locations=["检票口 4C"])


def audio(text, mean, minimum, rechecked=False):
    return signal(1, text, Modality.AUDIO, confidence=mean, asr_min_confidence=minimum, asr_rechecked=rechecked)


@pytest.mark.parametrize("env,kind,location,time", [
    (audio("K572 列车检票口改为8B，再说一遍，8B", 0.82, 0.18), ChangeKind.UPDATED, "8B", "09:00"),
    (audio("K572 列车检票口恢复为4C", 0.78, 0.21), ChangeKind.REVERTED, "4C", "09:00"),
    (audio("K572 列车检票口改回4C", 0.78, 0.21), ChangeKind.REVERTED, "4C", "09:00"),
    (audio("K572 列车检票口为3A", 0.81, 0.23), ChangeKind.UNCHANGED, "检票口 3A", "09:00"),
    (audio("K572 列车检票口为3a", 0.81, 0.23), ChangeKind.UNCHANGED, "检票口 3A", "09:00"),
    (audio("K572 列车改为上午十点半，再说一遍10:30", 0.76, 0.16), ChangeKind.UPDATED, "检票口 3A", "10:30"),
])
def test_corroboration_reduces_without_stage_b(store, env, kind, location, time):
    async def run():
        rt = runtime(store, initial_matters=[trip()], enable_policy_prerouting=True)
        await rt.ingest_signal(env)
        assert not rt._semantic_buffer
        await rt.flush_and_drain()
        state = rt._state("trip")
        assert (state.location, state.scheduled_time) == (location, time)
        assert not state.pending_conflict and rt.metrics.stage_b_calls == rt.metrics.stage_b_tokens == 0
        if kind == ChangeKind.UNCHANGED:
            assert state.rev == 1 and rt.metrics.duplicate_folded == 1 and not store.list_usage()
        else:
            assert state.rev == 2 and rt._latest["trip"].change_kind == kind
            assert time in state.summary and location in state.summary
            assert [u.purpose for u in store.list_usage()] == ["signal_matter"]

    asyncio.run(run())


def test_rechecked_echo_keeps_the_original_structured_summary(store):
    async def run():
        state = MatterState("forum", "demo-user", "group-chat", "学术沙龙", location="报告厅B",
                            summary="学术沙龙明确重新开放，地点为报告厅B")
        rt = runtime(store, initial_matters=[state])
        await rt.ingest_signal(audio("学术沙龙恢复举办了 地点定在报告听比", 0.86, 0.40, True))
        await rt.flush_and_drain()
        assert rt._state("forum").summary == state.summary and rt._state("forum").rev == 1
        assert rt.metrics.duplicate_folded == 1 and not rt.metrics.stage_b_calls
        assert not store.list_usage() and not store.list_outbox()

    asyncio.run(run())


@pytest.mark.parametrize("env", [
    audio("K572 列车检票口改为8B，再说一遍8B", 0.18, 0.11),
    audio("候车口调整至 9D", 0.93, 0.19),
    audio("K572 列车检票口改为8B，另有18B", 0.84, 0.16),
    audio("K572 列车检票口改为8B，再说一遍8B", 0.84, 0.16, True),
])
def test_unconfirmed_change_reaches_stage_b_and_noop_preserves_candidate(store, env):
    async def run():
        rt = runtime(store, initial_matters=[trip()])
        rt.gateway.backend.ops = []
        await rt.ingest_signal(env)
        assert rt._semantic_buffer
        await rt.flush_and_drain()
        state = rt._state("trip")
        assert rt.metrics.stage_b_calls == 1 and rt.metrics.stage_b_tokens == 13
        assert state.pending_conflict and state.location == trip().location
        assert rt._latest["trip"].change_kind == ChangeKind.CONFLICT and not store.list_outbox()

    asyncio.run(run())


def test_corroboration_requires_all_sources_and_unambiguous_explicit_identity():
    env = audio("K572 列车检票口改为8B，再说一遍8B", 0.75, 0.17)
    matters = {"trip": trip()}

    def supported(sources):
        return is_corroborated_audio_update(sources, matters, "trip", "upsert", "", "8B")

    assert supported(env) and supported([env])
    assert not supported([env, replace(env, modality=Modality.TEXT)])
    assert not supported([env, replace(env, metadata={"confidence": 0.74})])
    assert not supported(replace(env, observed_text="候车口调整至8B，再说一遍8B"))
    matters["other"] = replace(trip(), matter_key="other")
    assert not supported(env)


def test_partial_identifier_with_competing_codes_needs_verification(store):
    async def run():
        rt = runtime(store, initial_matters=[trip()])
        rt.gateway.backend.ops = []
        env = audio("572 列车检票口5D作废，检票口恢复为3A", 0.79, 0.22)
        assert rt.reducer.resolve_matter(env)[0] == "trip"
        await rt.ingest_signal(env)
        await rt.flush_and_drain()
        assert rt.metrics.stage_b_calls == 1 and "5D" in rt._state("trip").pending_conflict

    asyncio.run(run())


def test_historical_time_revert_preserves_the_structured_summary():
    state = replace(lesson(), history_times=["10:30"])
    delta = MatterReducer([state]).apply(audio("版画课程恢复为10:30", 0.78, 0.21))
    assert delta.change_kind == ChangeKind.REVERTED and not state.pending_conflict
    assert state.scheduled_time == "10:30" and "10:30" in state.summary


@pytest.mark.parametrize("text", ["资料核演失擺", "材聊和焰失摆"])
def test_garbled_unstructured_focus_still_requires_stage_b(store, text):
    async def run():
        state = MatterState("check", "demo-user", "group-chat", "资料核验")
        rt = runtime(store, initial_matters=[state], initial_policy=PolicyRule(1, focus_keywords=[state.title]),
                     enable_policy_prerouting=True)
        rt.gateway.backend.ops = [dict(op="upsert", matter_key="check", title=state.title,
                                       notify_text="资料核验失败", source_event_ids=["ev#001"])]
        await rt.ingest_signal(audio(text, 0.735, 0.461, True))
        assert rt._semantic_buffer
        await rt.flush_and_drain()
        assert rt.metrics.stage_b_calls == 1 and rt._state("check").status == "alert"
        entry, = store.list_outbox()
        assert entry["request_id"] == store.list_usage()[0].request_id and entry["request_id"].startswith("sem-")

    asyncio.run(run())


def test_stale_unbound_image_is_resolved_before_extraction(store):
    async def run():
        rt = runtime(store, semantic_mode="llm", initial_matters=[replace(lesson(), last_event_time_ms=90)])
        frame = replace(signal(30, "版画课程改至11:00", Modality.IMAGE), frame_hash="image", ready_time_ms=99)
        await rt.ingest_signal(frame)
        env, = rt._semantic_buffer
        assert "matter_key" not in env.metadata
        await rt.flush_and_drain()
        assert rt.metrics.stale_ignored == 1 and rt._state("lesson").scheduled_time == "09:00"
        assert not store.list_usage() and rt.metrics.stage_b_calls == 0

    asyncio.run(run())


def test_semantic_prompt_and_draft_do_not_copy_milliseconds(store):
    async def run():
        rt = runtime(store, semantic_mode="llm", initial_matters=[replace(lesson(), last_event_time_ms=780)])
        rt.gateway.backend.ops = [dict(op="upsert", matter_key="lesson", scheduled_time="1160", location="东馆",
                                       notify_text="版画课程，时间 1160，地点东馆", source_event_ids=["ev#001"])]
        await rt.ingest_signal(signal(1160, "版画课程地点改到东馆"))
        await rt.flush_and_drain()
        req, = rt.gateway.backend.calls
        assert "seq=1" in req.user_prompt and "id=ev#001" in req.user_prompt
        assert all(s not in req.user_prompt for s in ("private", "event_t=", "last_t=", "780", "1160"))
        entry, = store.list_outbox()
        assert "1160" not in entry["content"] and "09:00" in entry["content"] and "东馆" in entry["content"]
        assert entry["request_id"] == req.request_id

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["direct", "direct_priority", "custom_window", "matter"])
def test_judge_and_sliced_semantic_output_join_the_executing_requests(store, mode):
    async def run():
        rt = runtime(store, mode, semantic_mode="llm")
        for i, name in enumerate(("版画", "编织", "水彩", "陶艺", "木刻"), 1):
            await rt.ingest_signal(signal(i, f"{name}课程定在1{i}:00"))
        await rt.flush_and_drain()
        rows = store.list_usage()
        outbox = store.list_outbox()
        assert outbox and {o["request_id"] for o in outbox} == {u.request_id for u in rows}
        if mode == "matter":
            assert len(rows) == 2 and len(outbox) == 5
            for entry in outbox:
                req, = [r for r in rt.gateway.backend.calls if r.request_id == entry["request_id"]]
                ref, = entry["evidence_refs"]
                assert rt._aliases["ev"][Path(ref).stem.replace("private-", "private-event-")] in req.user_prompt

    asyncio.run(run())


def test_existing_outbox_migration_is_idempotent_and_run_scoped(tmp_path):
    path = tmp_path / "previous.db"
    entry = OutboxEntry("one", "demo-user", "lesson", 1, 1, ActionRoute.NOTIFY, "旧提醒", [], 0, 1,
                        status="delivered", delivered_ms=1)
    with closing(SQLiteStore(path)) as first:
        first.enqueue_outbox(entry)
        old_run = first.run_id
        first.conn.execute("ALTER TABLE outbox DROP COLUMN request_id")
        first.conn.commit()
    with closing(SQLiteStore(path, run_id=old_run, session_mode="resume")) as migrated:
        old, = migrated.list_outbox()
        assert old["request_id"] == "" and old["content"] == entry.content
        assert migrated.has_delivered_notify("lesson", 1)
    with closing(SQLiteStore(path)) as fresh:
        assert not fresh.has_delivered_notify("lesson", 1)
        fresh.enqueue_outbox(replace(entry, request_id="new-request"))
        assert fresh.list_outbox()[0]["request_id"] == "new-request"
        assert fresh.list_outbox(old_run)[0]["request_id"] == ""


def test_variant_opt_in_cli_and_effective_config():
    parser = build_parser()
    for command in ("replay", "stress", "compare", "suite"):
        assert not parser.parse_args([command]).no_slot_entry_freshness
        assert parser.parse_args([command, "--no-slot-entry-freshness"]).no_slot_entry_freshness
    specs = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/run_v23_experiments.py"))["VARIANT_SPECS"]
    assert replace(specs["A-v23-m1"], enable_slot_entry_freshness=True) == specs["A-v23-m2"]
    for mode, opts, enabled in [
        (specs["A-v23-m1"], {}, False), (specs["A-v23-m2"], {}, True), ("matter", {}, True),
        ("matter", {"enable_slot_entry_freshness": False}, False),
        ("matter", {"ablation": {"no_version_aware_recovery": True}}, False), ("direct", {}, False),
    ]:
        report = asyncio.run(replay.run_replay(".", mode, preloaded_bundle=({}, [], [], {}, []), **opts))
        assert report.metadata["config"]["enable_slot_entry_freshness"] is enabled
        assert json.loads(report.metadata["config_json"])["enable_slot_entry_freshness"] is enabled

    env = audio("K572 列车检票口改为8B，再说一遍8B", 0.82, 0.18)
    bundle = ({"initial_matters": [dict(matter_key="trip", title=trip().title, location=trip().location)]},
              [env], [], {}, [])
    for name, expected_calls in [("A-v23-m1", 1), ("A-v23-m2", 0)]:
        report = asyncio.run(replay.run_replay(".", specs[name], preloaded_bundle=bundle, speedup=1000))
        assert report.stage_b_calls == expected_calls


def test_noisy_followup_audio_preserves_prior_incident_diagnostics(store):
    from pa.reducer import apply_versioned_op

    initial = MatterState("incident:node", "demo-user", "ops", "节点异常",
                          summary="RuntimeError: out of memory (99% disk full)")
    matters = {"incident:node": initial}
    audio_env = SignalEnvelope(
        "e2", "mic", Modality.AUDIO, "节点异常告警，磁盘快满了进程暴险退出了", 20, 20, 20,
        scope="ops", metadata={"confidence": 0.85, "asr_min_confidence": 0.15},
    )
    delta = apply_versioned_op(
        matters, [audio_env], matter_key="incident:node", title="节点异常", op="upsert",
        kind_tag="incident.alert", summary="节点磁盘满致进程退出", urgent=True, stage_b_confirmed=True,
    )
    assert delta.matter_key == "incident:node" and delta.rev == 2
    assert "RuntimeError: out of memory" in matters["incident:node"].summary
    assert "补充：节点磁盘满致进程退出" in matters["incident:node"].summary

    async def run():
        rt = runtime(store, semantic_mode="llm", initial_matters=[MatterState(
            "incident:node", "demo-user", "ops", "节点异常", summary="RuntimeError: out of memory",
        )])
        rt.gateway.backend.ops = [dict(
            op="upsert", matter_key="incident:node", title="节点异常", scheduled_time="当前",
            location="", urgency="critical", notify_text="节点磁盘满致进程退出", source_event_ids=["ev#001"],
        )]
        await rt.ingest_signal(audio_env)
        await rt.flush_and_drain()
        assert rt._state("incident:node").scheduled_time == ""
        entry, = store.list_outbox()
        assert "RuntimeError: out of memory" in entry["content"] and "时间 当前" not in entry["content"]

    asyncio.run(run())
