"""Regression cases for post-run scoring and SQLite run boundaries."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from pa.evaluator import evaluate_run
from pa.model import MockLowConcurrencyBackend
from pa.replay import run_replay
from pa.schema import (
    ActionRoute, BackendCapabilities, ChangeKind, ChatTurn, MatterDelta, MatterState,
    Modality, OutboxEntry, PolicyException, PolicyRule, RecoveryAction, RecoveryDecision,
    RunMetadata, SignalEnvelope, UsageRecord,
)
from pa.store import SQLiteStore


TRACES = Path(__file__).resolve().parents[1] / "benchmarks" / "traces"
MEETING = {
    "matter_id": "meeting", "expected_action": "notify",
    "required_fields": [["10:00", "十点"], ["302"]],
    "forbidden_fields": ["09:30", "九点半", "201"],
    "effective_status": "active", "polarity": "affirmative",
}
GOOD = "此前 09:30 改期作废，组会恢复为 10:00，在 302 会议室。"
BAD = "组会改到 09:30，在 302 会议室。"
COMBINED = (
    "导师要求十一点前邮件交消融实验对比表。OmniDesk 的 postgres 容器已退出。"
    "顺丰冷链到北邮西门，半小时内取。一面改至 16:00。组会取消，今晚线上交实验周报。"
)


def delivered(content, at=3000, **kwargs):
    return dict(content=content, route="notify", status="delivered", created_ms=2300,
                trigger_ready_ms=2200, delivered_ms=at, evidence_refs=[], **kwargs)


def legacy(case):
    return next(TRACES.glob(case + "_*")) / "gold.json"


@pytest.mark.parametrize("gold", [legacy("s1"), {"schema_version": 2, "expected_matters": [MEETING]}])
def test_meeting_requires_current_time_and_room(gold):
    for text in (BAD, "组会 10:00，在 201 会议室。", "原定 10:00，组会改至 09:30，在 302 会议室。",
                 "组会 10:00 在 302 会议室，现已取消。", "组会 10:00 在 1302 会议室。"):
        result = evaluate_run(gold, [delivered(text)])
        assert result.critical_recall == 0.0
        assert result.false_interruptions == 1
    for text in (GOOD, "取消了此前的九点半改期，组会还是十点，在 302 会议室（原 201）。"):
        result = evaluate_run(gold, [delivered(text)])
        assert result.critical_recall == 1.0
        assert result.false_interruptions == 0


def test_ci_and_flight_require_current_failure_and_gate():
    gold = legacy("s6")
    result = evaluate_run(gold, [delivered("PR 412 的 CI 全部通过。"), delivered("B12 已作废，请到 C05 登机。")])
    assert result.critical_recall == 0
    assert result.wrong_fact_notifications == result.false_interruptions == 2
    good = ["GitHub PR #412 CI 构建失败！", "此前 C05 作废，CA1502 恢复为 B12 登机口。"]
    for messages in (good, ["".join(good)]):
        result = evaluate_run(gold, [delivered(text) for text in messages])
        assert result.critical_recall == 1
        assert result.false_interruptions == 0


@pytest.mark.parametrize("claim", ["全部通过", "未失败", "构建成功", "无异常", "all passed", "succeeded"])
def test_contradiction_invalidates_whole_merged_notification(claim):
    result = evaluate_run(legacy("s6"), [delivered(f"CA1502 在 B12 登机。PR 412 CI {claim}。")])
    assert result.critical_recall == 0
    assert result.wrong_fact_notifications == result.false_interruptions == 1


def test_merged_notification_covers_five_matters_only_once():
    for count in (1, 2):
        result = evaluate_run(legacy("s5"), [delivered(COMBINED, delivery_id=str(i)) for i in range(count)])
        assert result.critical_recall == result.eventual_critical_recall == 1
        assert len(result.critical_notify_latency_ms) == 5
        assert result.false_interruptions == 0
    assert evaluate_run(legacy("s5"), [delivered("一面改到 16:00。")] * 2).critical_recall == 0.2
    assert evaluate_run(legacy("s5"), [delivered("组会取消，今晚线上交实验周报。")]).critical_recall == 0.2


def test_legacy_wrong_gate_or_resolved_incident_blocks_credit():
    msg = delivered("PR 412 CI 构建失败，登机口 C05。")
    assert evaluate_run(legacy("s6"), [msg]).wrong_fact_notifications == 1
    result = evaluate_run(legacy("s2"), [delivered("服务器告警已恢复正常。")])
    assert result.critical_recall == 0
    assert result.wrong_fact_notifications == 1


def test_v2_merge_groups_and_independent_status_checks():
    gold = {"expected_matters": [
        dict(MEETING, allowed_merge_group="today"),
        {"matter_id": "lecture", "required_fields": [["讲座"]], "effective_status": "cancelled",
         "allowed_merge_group": "today"},
    ]}
    msg = delivered(GOOD + "讲座取消。")
    assert evaluate_run(gold, [msg]).critical_recall == 1
    assert evaluate_run(gold, [delivered(GOOD + "讲座未取消。")]).wrong_fact_notifications == 1
    gold["expected_matters"][1]["allowed_merge_group"] = "other"
    assert evaluate_run(gold, [msg]).false_interruptions == 1


def test_failure_cue_belongs_to_its_own_subject():
    gold = {"expected_matters": [
        {"matter_id": name, "required_fields": [[name], ["异常", "失败"]]}
        for name in ("服务甲", "服务乙")
    ]}
    assert evaluate_run(gold, [delivered("服务甲。服务乙异常。")]).critical_recall == 0.5
    assert evaluate_run(gold, [delivered("服务甲失败。服务乙异常。")]).critical_recall == 1


def test_delivery_time_for_forbidden_window_including_zero_and_missing():
    gold = {"expected_matters": [MEETING], "forbidden_notifications": [{"after_ms": 60, "keywords": ["拼单"]}]}
    msg = dict(delivered(GOOD + "拼单", 60), trigger_ready_ms=1)
    result = evaluate_run(gold, [msg])
    assert result.false_interruptions == 1
    assert result.critical_recall == 0
    assert evaluate_run(gold, [delivered(GOOD + "拼单", 0)]).critical_recall == 1
    assert evaluate_run(gold, [delivered(GOOD + "拼单", None)]).false_interruptions == 1
    assert evaluate_run(gold, [dict(delivered(GOOD), evidence_refs=["im://拼单"])]).false_interruptions == 1


@pytest.mark.parametrize("at, on_time", [(500, True), (8000, True), (8001, False)])
def test_earliest_deadline_and_corrections_in_delivery_order(at, on_time):
    gold = {"expected_matters": [dict(MEETING, earliest_valid_time_ms=500, delivery_deadline_ms=8000)]}
    premature = delivered(GOOD, 499)
    assert evaluate_run(gold, [premature]).missed_critical_count == 1
    result = evaluate_run(gold, [delivered(GOOD, at), premature, delivered(GOOD, at + 1)])
    assert result.critical_recall == result.on_time_critical_recall == float(on_time)
    assert result.eventual_critical_recall == 1
    assert result.missed_critical_count == 0
    assert result.late_critical_count == int(not on_time)
    assert result.critical_notify_latency_ms == ([at - 500] if on_time else [])
    assert result.correction_count == 1
    assert result.on_time_correction_count == int(on_time)
    assert result.false_interruptions == 1


def test_v2_requires_evidence_and_rejects_a_current_forbidden_value_even_with_all_required():
    gold = {"expected_matters": [dict(MEETING, evidence_requirements=["voice", "room"])]}
    assert evaluate_run(gold, [delivered(GOOD)]).critical_recall == 0
    msg = dict(delivered(GOOD), evidence_refs=["room", "voice"])
    assert evaluate_run(gold, [msg]).critical_recall == 1
    assert evaluate_run(gold, [dict(msg, content=GOOD + BAD)]).wrong_fact_notifications == 1


def test_chat_accuracy_fact_latency_and_policy_only_na():
    gold = {"expected_chat_answers": [{
        "chat_id": "q", "required_fields": [["B12"], ["412"], ["失败", "异常", "fail"]],
        "forbidden_fields": ["C05", "全部通过", "passed"],
    }]}
    policy = {"chat_id": "p", "is_policy_update": True, "ttft_ms": 1}
    qa = {"chat_id": "q", "asked_ms": 100, "first_token_ms": 111, "first_correct_fact_ms": 188,
          "reply": "此前 C05 作废，恢复为 B12。PR 412 失败。"}
    result = evaluate_run(gold, [], [policy, qa])
    assert (result.chat_accuracy, result.chat_ttft_p50_ms, result.chat_first_correct_fact_p50_ms) == (1, 11, 88)
    for text in ("正在处理，请稍等", "已收到您的提问", "PR 412 失败，请到 C05 登机（原 B12）。",
                 "B12。此前 PR 412 失败，但是现在全部通过。", "B12，PR 412 无异常。"):
        result = evaluate_run(gold, [], [dict(qa, reply=text)])
        assert result.chat_accuracy == 0
        assert result.chat_first_correct_fact_p50_ms is None
    for source in (gold, legacy("s4")):
        result = evaluate_run(source, [], [policy])
        assert result.chat_accuracy is result.chat_ttft_p50_ms is result.chat_first_correct_fact_p50_ms is None
    assert evaluate_run({}, [], [qa]).chat_accuracy is None


def test_digest_coverage_only_counts_delivered_digest_items():
    gold = {"expected_digest_items": [{"digest_id": "a", "required_any": ["读书会", "拿铁"]},
                                      {"digest_id": "b", "required_any": ["拼单"]}]}
    digest = dict(delivered("拿铁"), route="digest")
    result = evaluate_run(gold, [digest, delivered("拼单"), dict(digest, content="拼单", status="revoked")])
    assert result.digest_recall == 0.5
    assert result.delivered_digest_count == 1
    assert evaluate_run({}, [digest]).digest_recall is None


def pending(delivery_id="d", rev=1, **kwargs):
    return OutboxEntry(delivery_id, "demo-user", "m", rev, 1, ActionRoute.NOTIFY, "提醒", ["ref"], 1, 2, **kwargs)


def test_contracts_and_digest_revision_filter():
    turn = ChatTurn.from_dict(dict(chat_id="q", at_ms=1, text="?", related_matters=["m"], query_kind="dependent"))
    assert turn.related_matters == ["m"] and turn.query_kind == "dependent"
    assert RecoveryDecision(RecoveryAction.RESUME, "ok").action == "resume"
    assert BackendCapabilities().supports_stream_abort
    assert pending().idempotency_key == "default:demo-user:m:1:notify"
    delta = MatterDelta("e", "m", 1, ChangeKind.CREATED, {}, "", "新", "ref", 1, 2, "s", "meeting")
    assert delta.evidence_refs == ["ref"]
    new = replace(delta, rev=2, change_kind=ChangeKind.REOPENED, evidence_refs=["a", "b"])
    state = MatterState("m", "demo-user", "s", "会", rev=2)
    with closing(SQLiteStore()) as store:
        assert store.filter_valid_digest_deltas([new, delta, new], {"m": state}) == [new]
        assert not store.filter_valid_digest_deltas([delta, new], {"m": replace(state, status="cancelled")})


def test_fresh_resume_and_audit_partitions(tmp_path):
    path = tmp_path / "shared.sqlite3"
    env = SignalEnvelope("same", "src", Modality.TEXT, "text", 1, 2, 3)
    rec = UsageRecord("trace", "req", 1, "chat_qa", "foreground", "model", 3, 4, 7, 1, 3, 5,
                      server_request_id="remote", usage_source="tokenizer_estimated", abort_requested_ms=2,
                      stream_closed_ms=3, slot_released_ms=4, exec_started_ms=2, first_meaningful_token_ms=3,
                      recovery_action="restart")
    assert rec.uncached_prompt_tokens == 0 and rec.total_tokens == 7
    with closing(SQLiteStore(path)) as first:
        rid = first.run_id
        first.save_run_metadata(RunMetadata(rid, "trace", "matter", 1, "model", "mock"))
        assert first.record_event_if_new(env) and not first.record_event_if_new(env)
        first.record_usage(rec)
        first.record_decision(env.event_id, "gate", "wake", opaque_event_id="ev#001", score=0.3)
        first.record_opaque_mapping("ev#001", "event", "same")
        first.save_policy(PolicyRule(1, expires_at_ms=2))
        first.commit_matter_and_outbox(MatterState("m", "demo-user", "s", "会", rev=3), pending(rev=3))
        assert first.verify_and_deliver("d", 3, 1, ActionRoute.NOTIFY, 2)[0]
    with closing(SQLiteStore(path)) as second:
        assert second.run_id != rid
        assert [r["run_id"] for r in second.list_all_runs()] == [rid, second.run_id]
        assert second.list_all_runs()[0]["trace_id"] == "trace"
        assert second.list_usage() == second.list_outbox() == second.list_decisions() == []
        assert not second.has_delivered_earlier_rev("m", 4)
        assert second.record_event_if_new(env)
        second.record_usage(replace(rec, completion_tokens=77))
        second.record_decision("same", "gate", "drop")
        second.record_opaque_mapping("ev#001", "event", "other")
        second.enqueue_outbox(pending())
        assert second.verify_and_deliver("d", 1, 1, ActionRoute.NOTIFY, 10)[0]
        assert second.list_usage(rid) == [replace(rec, run_id=rid)]
        assert second.list_usage()[0].completion_tokens == 77
        assert second.list_decisions(rid)[0]["decision"] == "wake"
        assert second.list_decisions()[0]["seq"] == 1
        assert second.list_outbox(rid)[0]["idempotency_key"] == f"{rid}:demo-user:m:3:notify"
    with closing(SQLiteStore(path, rid, "resume")) as resumed:
        assert not resumed.record_event_if_new(env)
        assert resumed.has_delivered_earlier_rev("m", 4)
        assert resumed.list_outbox()[0]["delivered_ms"] == 2
        assert len(resumed.list_all_runs()) == 2
        assert resumed.commit_matter_and_outbox(None, pending("retry", 3)) == (False, 0)
        assert not resumed.verify_and_deliver("d", 3, 1, ActionRoute.NOTIFY, 4)[0]


def test_persistent_and_invalid_sessions(tmp_path):
    path = tmp_path / "state.sqlite3"
    with closing(SQLiteStore(path, session_mode="persistent")) as first:
        first.enqueue_outbox(pending())
    with closing(SQLiteStore(path, session_mode="persistent")) as second:
        assert second.run_id == "persistent-default" and len(second.list_outbox()) == 1
    for mode in ("resume", "invalid"):
        with pytest.raises(ValueError):
            SQLiteStore(path, session_mode=mode)


def test_atomic_save_revoke_enqueue_and_rollback():
    state = MatterState("m", "demo-user", "s", "会")
    with closing(SQLiteStore()) as store:
        assert store.commit_matter_and_outbox(state, pending()) == (True, 0)
        state.rev = 2
        with pytest.raises(sqlite3.IntegrityError):
            store.commit_matter_and_outbox(state, replace(pending("bad", 2), content=None))
        assert store.conn.execute("SELECT MAX(rev) FROM matter_revisions").fetchone()[0] == 1
        assert store.list_outbox()[0]["status"] == "pending"
        assert store.commit_matter_and_outbox(state, pending("next", 2)) == (True, 1)
        assert store.commit_matter_and_outbox(state, pending("retry", 2)) == (False, 0)
        assert store.list_outbox()[0]["superseded_by_rev"] == 2
        assert store.verify_and_deliver("next", 2, 1, ActionRoute.NOTIFY, 5) == (True, "delivered")
        assert store.commit_matter_and_outbox(None, pending("dup", 2, idempotency_key="other")) == (False, 0)
        assert len(store.list_outbox()) == 2


def test_delivery_rechecks_persisted_revision_policy_ttl_route_and_duplicate_identity():
    with closing(SQLiteStore()) as store:
        exc = PolicyException("build", ActionRoute.NOTIFY, required_polarity="failure")
        store.save_policy(PolicyRule(1, expires_at_ms=10, exceptions=[exc], excluded_keywords=["chat"]))
        payload = json.loads(store.conn.execute("SELECT rule_json FROM policy_revisions").fetchone()[0])
        assert payload["exceptions"][0]["required_polarity"] == "failure"
        assert payload["excluded_keywords"] == ["chat"]
        store.save_matter_revision(MatterState("m", "demo-user", "s", "会", rev=2))
        for i in range(1, 6):
            store.enqueue_outbox(pending(str(i), min(i, 4), idempotency_key=str(i)))
        assert store.verify_and_deliver("1", 1, 1, ActionRoute.NOTIFY, 3) == (False, "stale_matter_rev")
        assert store.verify_and_deliver("2", 2, 1, ActionRoute.DIGEST, 3) == (False, "policy_downgraded")
        assert store.verify_and_deliver("3", 3, 1, ActionRoute.NOTIFY, 11) == (False, "policy_expired")
        assert store.verify_and_deliver("4", 4, 1, ActionRoute.NOTIFY, 10)[0]
        assert store.verify_and_deliver("5", 4, 1, ActionRoute.NOTIFY, 10) == (False, "duplicate")


def test_delivery_rejects_stale_permission_then_allows_ttl_fallback():
    with closing(SQLiteStore()) as store:
        store.save_policy(PolicyRule(1, default_action=ActionRoute.NOTIFY))
        store.save_policy(PolicyRule(2, created_at_ms=2, expires_at_ms=10))
        store.enqueue_outbox(pending())
        assert not store.verify_and_deliver("d", 1, 1, ActionRoute.NOTIFY, 4)[0]
        store.enqueue_outbox(pending("next", 2))
        assert store.verify_and_deliver("next", 2, 1, ActionRoute.NOTIFY, 11)[0]


def test_concurrent_resumed_writers_only_deliver_once(tmp_path):
    path = tmp_path / "retry.sqlite3"
    with closing(SQLiteStore(path)) as store:
        rid = store.run_id
        store.enqueue_outbox(pending())
        store.enqueue_outbox(pending("retry", idempotency_key="custom"))
    ready = Barrier(2, timeout=5)

    def send(delivery_id):
        with closing(SQLiteStore(path, rid, "resume")) as writer:
            ready.wait()
            return writer.verify_and_deliver(delivery_id, 1, 1, ActionRoute.NOTIFY, 4)[0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(send, ["d", "retry"])) == 1


def test_migrate_legacy_table_preserves_audit_rows_and_replaces_primary_key(tmp_path):
    path = tmp_path / "old.sqlite3"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("""CREATE TABLE seen_events (dedup_key TEXT PRIMARY KEY, event_id TEXT, source TEXT,
                      modality TEXT, event_time_ms INTEGER, ingest_time_ms INTEGER, ready_time_ms INTEGER,
                      payload_json TEXT)""")
        conn.execute("INSERT INTO seen_events VALUES ('demo-user:src:e','e','src','text',1,2,3,'{}')")
    with closing(SQLiteStore(path)) as store:
        assert store.record_event_if_new(SignalEnvelope("e", "src", Modality.TEXT, "", 1, 2, 3))
        runs = {r["run_id"] for r in store.conn.execute("SELECT run_id FROM seen_events")}
        assert runs == {"legacy", store.run_id}
        assert len(store.list_all_runs()) == 2


def test_repeat_replay_on_disk_counts_only_current_calls(tmp_path, monkeypatch):
    original = MockLowConcurrencyBackend.generate
    calls = []

    async def counted(self, *args, **kwargs):
        calls.append(1)
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(MockLowConcurrencyBackend, "generate", counted)
    for _ in range(2):
        calls.clear()
        event = SignalEnvelope("fixed", "office", Modality.TEXT,
                               "【导师私聊】十一点前把消融实验对比表发我邮箱，开会急用", 100, 300, 310)
        report = asyncio.run(run_replay(
            tmp_path, "matter", speedup=50, backend_kind="mock", db_path=str(tmp_path / "probe.sqlite3"),
            preloaded_bundle=({"trace_id": "repeat-check"}, [event], [], {}, []),
        ))
        assert (len(calls), report.llm_calls_total, report.delivered_notify_count) == (1, 1, 1)
