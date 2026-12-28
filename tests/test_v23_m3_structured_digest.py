"""Offline digest ordering, per-item delivery and evidence attribution."""

import asyncio
import json
import runpy
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from pa.cli import build_parser
from pa.evaluator import evaluate_run_semantic_diagnostics
from pa.mock_backend import MockLowConcurrencyBackend
from pa.model import PriorityModelGateway, estimate_tokens
from pa.replay import run_replay
from pa.scheduler import PersonalAgentRuntime
from pa.schema import ActionRoute, ChatTurn, MatterState, Modality, OutboxEntry, SignalEnvelope
from pa.store import SQLiteStore

DND = "只提醒我服务核验失败，其他晚点汇总"
NEWS = ("摄影展周六开票", "天文展周日开放", "花艺展下周二截止")
PARTIAL = "摄影展周六开票 (ref#001)\n花艺展下周二截止 (ref#003)"


class Backend(MockLowConcurrencyBackend):
    def __init__(self, body):
        super().__init__(speedup=1000)
        self.body = body
        self.calls = []

    def _synthesize_response(self, req):
        self.calls.append(req)
        if req.purpose == "digest" and self.body is not None:
            return self.body
        return super()._synthesize_response(req)


@pytest.fixture
def store():
    with closing(SQLiteStore()) as db:
        yield db


def signal(i, text, source="im:group", modality=Modality.TEXT, **opts):
    return SignalEnvelope(f"private-event-{i}", source, modality, text, i, i, i,
                          evidence_ref=f"media/private-{i}.dat", **opts)


async def runtime(store, body=None, **opts):
    gateway = PriorityModelGateway(Backend(body), store, now_ms_fn=lambda: 100)
    rt = PersonalAgentRuntime("matter", gateway, store, lambda: 100, semantic_mode="rule",
                              enable_policy_prerouting=True, ablation={"no_wake_gate": True}, **opts)
    await rt.handle_chat(ChatTurn("mute", 0, DND))
    return rt


def dispositions(store):
    return [(d["event_id"], d["decision"], d["matter_key"], d["matter_rev"])
            for d in store.list_decisions() if d["stage"] == "digest_disposition"]


@pytest.mark.parametrize("body,indices", [(PARTIAL, [0, 2]), (None, [0, 1, 2])])
def test_independent_announcements_in_one_thread(store, body, indices):
    async def run():
        rt = await runtime(store, body)
        events = [signal(i, text) for i, text in enumerate(NEWS, 1)]
        for env in events:
            await rt.ingest_signal(env)
        key, = {d.matter_key for d in rt._digest_buffer}
        assert key.startswith("thread:")
        rt._digest_buffer.append(replace(rt._digest_buffer[0]))
        await rt.flush_and_drain()

        req, = rt.gateway.backend.calls
        assert req.purpose == "digest" and req.max_tokens == 128
        assert req.user_prompt.splitlines() == [
            f"用户规则v2: {DND}", *(f"- {text} (ref=ref#{i:03d})" for i, text in enumerate(NEWS, 1)),
        ]
        entry, = store.list_outbox()
        assert entry["route"] == "digest" and entry["status"] == "delivered"
        assert entry["evidence_refs"] == [events[i].evidence_ref for i in indices]
        assert [item.delivered for item in rt._prerouted_items] == [i in indices for i in range(3)]
        assert rt.metrics.digest_items_total == 3 and rt.metrics.digest_items_superseded == 0
        assert rt.metrics.digest_items_covered == len(indices)
        assert rt.metrics.digest_items_uncovered == 3 - len(indices)
        assert dispositions(store) == [
            (env.event_id, "covered" if i in indices else "uncovered", key, i + 1)
            for i, env in enumerate(events)
        ]
        gold = {"expected_digest_items": [
            dict(matter_id=text[:3], required_fields=[[text]], evidence_requirements=[env.evidence_ref])
            for text, env in zip(NEWS, events)
        ]}
        report = evaluate_run_semantic_diagnostics(gold, [entry])
        assert report.expected_digest_count == 3 and report.strict_digest_body_covered == len(indices)
        assert report.claimed_but_uncovered_digest_ids == []
        if body:
            with closing(SQLiteStore()) as old_store:
                legacy = await runtime(old_store, body, enable_structured_digest=False)
                for env in events:
                    await legacy.ingest_signal(env)
                await legacy.flush_and_drain()
                old_entry, = old_store.list_outbox()
                assert old_entry["evidence_refs"] == [e.evidence_ref for e in events]
                assert all(item.delivered for item in legacy._prerouted_items)
                old_report = evaluate_run_semantic_diagnostics(gold, [old_entry])
                assert old_report.claimed_but_uncovered_digest_ids == ["天文展"]

    asyncio.run(run())


def test_only_latest_appointment_revision_survives(store):
    async def run():
        state = MatterState("lesson", "demo-user", "group-chat", "水彩课程", scheduled_time="09:00")
        rt = await runtime(store, initial_matters=[state])
        for i, time in enumerate(("10:00", "11:00", "12:00"), 1):
            await rt.ingest_signal(signal(i, f"水彩课程改至{time}"))
        await rt.flush_and_drain()
        req, = rt.gateway.backend.calls
        assert "12:00" in req.user_prompt and "10:00" not in req.user_prompt and "11:00" not in req.user_prompt
        assert [row[1:] for row in dispositions(store)] == [
            ("superseded", "lesson", 2), ("superseded", "lesson", 3), ("covered", "lesson", 4),
        ]
        assert rt.metrics.digest_items_superseded == 2
        assert rt.metrics.digest_items_total == rt.metrics.digest_items_covered == 1
        assert store.list_outbox()[0]["evidence_refs"] == ["media/private-3.dat"]

    asyncio.run(run())


@pytest.mark.parametrize("enabled", [True, False])
def test_serial_feed_audio_priority_and_legacy_parity(store, enabled):
    async def run():
        rt = await runtime(store, enable_structured_digest=enabled)
        events = [signal(i, f"今日随笔第{i:02d}篇", "im:feed") for i in range(37)]
        audio = events[31] = signal(31, "申请受理完毕", "mic:service", Modality.AUDIO, scope="service",
                                    metadata={"confidence": 0.78})
        for env in events:
            await rt.ingest_signal(env)
        assert len(rt._digest_buffer) == 37
        if enabled:
            ordered = rt._order_digest_deltas(rt._digest_buffer, rt._last_rule)
            assert ordered[0].event_id == audio.event_id
        await rt.flush_and_drain()
        req, = rt.gateway.backend.calls
        usage, = store.list_usage()
        assert req.purpose == usage.purpose == "digest" and req.max_tokens == 128
        entry, = store.list_outbox()
        assert entry["request_id"] == req.request_id
        assert estimate_tokens(entry["content"]) <= req.max_tokens
        # Only the priority ordering puts item 32 within the simulated output budget.
        assert (audio.observed_text in entry["content"]) is enabled
        lines = req.user_prompt.splitlines()
        assert "private-" not in req.user_prompt and "media/" not in req.user_prompt
        if not enabled:
            assert lines[0] == "规则v2到期汇总 (37条):" and len(lines) == 38
            assert lines[1].startswith("- [thread:group-chat rev=1]") and audio.observed_text in lines[32]
            assert DND not in req.user_prompt and "语音转写" not in req.user_prompt
            assert entry["evidence_refs"] == [e.evidence_ref for e in events]
            assert all(i.delivered for i in rt._prerouted_items)
            assert not dispositions(store) and rt.metrics.digest_items_total == 0
            return
        assert lines[0] == f"用户规则v2: {DND}"
        assert lines[1] == "- 申请受理完毕 [语音转写，注意同音字] (ref=ref#032)"
        assert len(lines) == 12 and lines[-1] == "(另有同频道常规动态 27 条因篇幅折叠)"
        assert entry["evidence_refs"] == [e.evidence_ref for e in events[:9]] + [audio.evidence_ref]
        assert rt.metrics.digest_items_total == 37 and rt.metrics.digest_items_covered == 10
        assert rt.metrics.digest_items_uncovered == 27 and len(dispositions(store)) == 37
        assert [i.delivered for i in rt._prerouted_items] == [True] * 9 + [False] * 27

    asyncio.run(run())


def test_priority_bands_and_round_robin_by_source(store):
    async def run():
        rt = await runtime(store)
        for i, source in enumerate(["a"] * 6 + ["b"] * 7 + ["c"] * 5):
            await rt.ingest_signal(signal(i, f"随笔第{i}篇", source))
        await rt.ingest_signal(signal(18, "园区新地图", "cam", Modality.IMAGE))
        await rt.ingest_signal(signal(19, "服务核验成功"))
        await rt.ingest_signal(signal(20, "晚间排练定在18:00"))
        ordered = rt._order_digest_deltas(list(reversed(rt._digest_buffer)), rt._last_rule)
        assert [d.event_time_ms for d in ordered] == [
            20, 18, 19, 0, 6, 13, 14, 15, 16, 17, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11, 12,
        ]

    asyncio.run(run())


def test_disposition_precedence_and_empty_batch(store):
    async def run():
        rt = await runtime(store)
        for i, text in enumerate(NEWS):
            await rt.ingest_signal(signal(i, text))
        first, second, third = rt._digest_buffer
        rt._prerouted_items[0].promoted = True
        store.enqueue_outbox(OutboxEntry("sent", "demo-user", second.matter_key, second.rev, 2, ActionRoute.NOTIFY,
                                        second.new_summary, [], 0, 1, status="delivered", delivered_ms=1))
        rt._digest_buffer.extend([replace(third, matter_key="missing"), replace(first)])
        rt._last_rule.default_action = ActionRoute.SILENT_RECORD
        await rt.flush_and_drain()
        assert [row[1] for row in dispositions(store)] == [
            "already_promoted", "already_promoted", "policy_filtered", "superseded",
        ]
        assert rt.metrics.digest_items_total == 0 and rt.metrics.digest_items_superseded == 1
        assert not rt.gateway.backend.calls and not store.list_usage()

    asyncio.run(run())


def test_bare_ref_does_not_fall_back_to_the_last_input_evidence(store):
    async def run():
        rt = await runtime(store, "(ref#001)")
        await rt.ingest_signal(signal(1, NEWS[0]))
        await rt.flush_and_drain()
        entry, = store.list_outbox()
        assert entry["evidence_refs"] == []
        assert not rt._prerouted_items[0].delivered
        assert rt.metrics.digest_items_total == rt.metrics.digest_items_uncovered == 1
        assert rt.metrics.digest_items_covered == 0

    asyncio.run(run())


def test_admission_rebuild_reorders_and_recounts_once(store, monkeypatch):
    async def run():
        rt = await runtime(store)
        for i, text in enumerate(NEWS, 1):
            await rt.ingest_signal(signal(i, text))
        execute = rt.gateway.execute
        update = "只提醒花艺展失败，其他晚点汇总"

        async def before_admission(req, **kwargs):
            assert req.user_prompt.splitlines()[1].startswith("- 摄影展")
            rt._prerouted_items[1].promoted = True
            rt.policy_engine.apply_chat_customization(update, 50)
            return await execute(req, **kwargs)

        monkeypatch.setattr(rt.gateway, "execute", before_admission)
        await rt.flush_and_drain()
        req, = rt.gateway.backend.calls
        assert req.user_prompt.splitlines() == [
            f"用户规则v3: {update}", "- 花艺展下周二截止 (ref=ref#003)", "- 摄影展周六开票 (ref=ref#001)",
        ]
        entry, = store.list_outbox()
        assert entry["policy_rev"] == 3 and entry["evidence_refs"] == ["media/private-1.dat", "media/private-3.dat"]
        assert rt.metrics.slot_entry_rebuilds == 1 and len(store.list_usage()) == 1
        assert rt.metrics.digest_items_total == rt.metrics.digest_items_covered == 2
        assert [row[1] for row in dispositions(store)] == ["already_promoted", "covered", "covered"]

    asyncio.run(run())


@pytest.mark.parametrize("summary,body,covered", [
    ("水墨画展周六开票", "画展本周开票", True),
    ("通知：Q73 候车区变更", "q73 已变更", True),
    ("今日选读花艺展", "花艺", True),
    ("资料核验已通过", "核对完毕 (ref#001)", True),
    ("资料核验已通过", "另一条消息 (ref#002)\n(ref#001)", False),
    ("资料核验已通过", "其他事项 (ref#0010)\n资料", False),
    ("今日通知已同步", "今日通知已更新", False),
    ("资料核验已通过", "通过；资料", False),
])
def test_ref_or_fact_matching_ignores_bare_and_truncated_fragments(store, summary, body, covered):
    rt = asyncio.run(runtime(store))
    d = rt.reducer.apply(signal(1, summary))
    folded = replace(d, event_id="folded", evidence_ref="other")
    assert rt._resolve_digest_covers([d], [folded, d], body) == ([d] if covered else [])


def test_cli_variant_and_replay_report():
    parser = build_parser()
    for command in ("replay", "stress", "compare", "suite"):
        assert not parser.parse_args([command]).no_structured_digest
        assert parser.parse_args([command, "--no-structured-digest"]).no_structured_digest
    specs = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/run_v23_experiments.py"))["VARIANT_SPECS"]
    assert replace(specs["A-v23-m2"], enable_structured_digest=True) == specs["A-v23-m3"]
    assert [name for name, spec in specs.items() if spec.enable_structured_digest] == ["A-v23-m3"]
    bundle = ({"initial_policy": {"default_action": "digest"}}, [signal(1, NEWS[0])], [], {}, [])
    for mode, opts, enabled in [
        ("matter", {}, True), ("matter", {"enable_structured_digest": False}, False),
        (specs["A-v23-m2"], {}, False), (specs["A-v23-m3"], {}, True),
    ]:
        report = asyncio.run(run_replay(".", mode, preloaded_bundle=bundle, speedup=1000,
                                        ablation={"no_wake_gate": True}, **opts))
        assert report.metadata["config"]["enable_structured_digest"] is enabled
        assert json.loads(report.metadata["config_json"])["enable_structured_digest"] is enabled
        assert report.digest_items_total == report.digest_items_covered == int(enabled)
        assert report.digest_items_superseded == report.digest_items_uncovered == 0
