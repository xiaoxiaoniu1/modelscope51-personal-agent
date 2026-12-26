"""Cross-stack contract checks, including real loopback replays where bind is permitted."""

import asyncio
import errno
import http.client
import io
import json
import os
import socket
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from pa import cli
from pa.go_bridge import (
    GoDaemonClient, GoDaemonProcess, GoPriorityGatewayProxy, GoSQLiteStoreProxy, ensure_go_daemon_binary,
)
from pa.memory import MemoryQuery, ReadOnlyMemoryView
from pa.model import GatewayPreemptionStats, GenerationRequest, GenerationResult
from pa.replay import run_replay, run_stress_test
from pa.scheduler import PersonalAgentRuntime
from pa.schema import (
    ActionRoute, MatterState, Modality, OutboxEntry, PolicyRule, RecoveryAction, RecoveryDecision,
    SignalEnvelope, UsageRecord,
)


ROOT = Path(__file__).resolve().parents[1]
TRACES = [
    "traces/s1_lab_meeting_storm", "traces/s4_coding_focus_hot_policy",
    "blind_test/s10_in_flight_invalidation_recovery", "blind_test/s11_causal_ooo_reopen_ambiguity",
    "streambench/challenge_v1/ch06_midstream_dnd_abort",
]


def require_bind(family=socket.AF_UNIX):
    address = f"/tmp/pa-{uuid4().hex}.sock" if family == socket.AF_UNIX else ("127.0.0.1", 0)
    with socket.socket(family) as probe:
        try:
            probe.bind(address)
        except PermissionError as exc:
            if exc.errno == errno.EPERM:
                pytest.skip(f"Sandbox denied {family.name} bind (EPERM)")
            raise
    if family == socket.AF_UNIX:
        os.unlink(address)


def test_daemon_build():
    binary = ensure_go_daemon_binary(rebuild=True)
    assert binary == ROOT / "go-daemon/bin/pa-daemon" and os.access(binary, os.X_OK)
    modified = binary.stat().st_mtime_ns
    assert ensure_go_daemon_binary().stat().st_mtime_ns == modified


def test_cli_engines_and_standalone_forwarding(monkeypatch):
    parser = cli.build_parser()
    url = "unix:///tmp/pa-test.sock"
    for command in ("replay", "compare", "suite", "stress"):
        default = parser.parse_args([command])
        assert default.runtime_engine == "python" and default.go_daemon_url is None
        opts = parser.parse_args([command, "--runtime-engine", "go", "--go-daemon-url", url])
        assert (opts.runtime_engine, opts.go_daemon_url) == ("go", url)
    args = ["--addr", "127.0.0.1:0", "--db-path", ":memory:", "--backend", "openai",
            "--base-url", "http://127.0.0.1:8001/v1", "--backend-profile", "vllm", "--model", "local",
            "--api-key", "dummy", "--speedup", "2.0", "--concurrency", "2"]
    monkeypatch.setattr(os, "execv", lambda binary, argv: argv)
    cmd = cli.main(["go-daemon", *args])
    for flag, value in zip(args[::2], args[1::2]):
        assert cmd[cmd.index("--upstream-url" if flag == "--base-url" else flag) + 1] == value
    cmd = cli.main(["go-daemon", "--unix-socket", "/tmp/pa-test.sock"])
    assert cmd[cmd.index("--unix-socket") + 1] == "/tmp/pa-test.sock"
    plan = subprocess.check_output([sys.executable, str(ROOT / "scripts/run_v23_experiments.py"),
                                    "--dry-run", "--runtime-engine", "go", "--go-daemon-url", url])
    assert json.loads(plan)["runtime_engine"] == "go"


def mock_http(monkeypatch, handle):
    """Exercise real bridge JSON and NDJSON encoding without opening a socket."""
    def request(conn, method, path, body, headers):
        reply = handle(method, path, json.loads(body) if body else None)
        frames = reply if isinstance(reply, list) else [reply]
        data = b"".join(json.dumps(f).encode() + b"\n" for f in frames)
        raw = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + data
        conn.reply = http.client.HTTPResponse(SimpleNamespace(makefile=lambda mode: io.BytesIO(raw)))
        conn.reply.begin()

    monkeypatch.setattr(http.client.HTTPConnection, "request", request)
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse", lambda conn: conn.reply)


def test_store_json_contract_without_bind(monkeypatch):
    state = MatterState("task:研讨 & 资料", "u", "work", "资料")
    entry = OutboxEntry("delivery", "u", state.matter_key, 1, 1, ActionRoute.NOTIFY, "提醒",
                        ["doc"], 2, 3, request_id="notice")
    usage = UsageRecord("trace", "notice", 1, "signal_matter", "background", "local", 12, 3, 5,
                        0, 1, 2, run_id="r", usage_source="mock_simulated")

    def request(method, path, body):
        if method == "POST":
            assert path == "/v1/runs/r/matters/commit"
            assert body["state"] == asdict(state) and body["revoke_older_pending"] is False
            assert body["entry"]["route"] == "notify" and body["entry"]["request_id"] == "notice"
            return {"inserted": True, "revoked": 0}
        assert path == "/v1/runs/r/ledger"
        return {"usage_ledger": [dict(asdict(usage), total_tokens=15, uncached_prompt_tokens=7)]}

    mock_http(monkeypatch, request)
    store = GoSQLiteStoreProxy(GoDaemonClient("http://127.0.0.1:8090"), "r")
    assert store.commit_matter_and_outbox(state, entry, False) == (True, 0)
    assert store.list_usage() == [usage]


def test_gateway_json_and_boost_without_bind(monkeypatch):
    usage = UsageRecord("trace", "notice", 1, "signal_matter", "background", "local", 12, 3, 5,
                        0, 1, 2, run_id="r", usage_source="mock_simulated")
    result = GenerationResult("提醒", usage, bound_policy_rev=4)
    boosts, calls, observed, replies = [], [], [], []

    def request(method, path, body):
        assert path.startswith("/v1/runs/r/")
        if path.endswith("/gateway/config"):
            return {"ok": True, "capabilities": {"supports_stream_abort": True}}
        if path.endswith("/gateway/boost"):
            boosts.append(body)
            return {"lease_id": "lease"} if body["action"] == "acquire" else {"ok": True}
        if path.endswith("/gateway/utilization"):
            return {"stats": asdict(GatewayPreemptionStats(total_cached_tokens=5)),
                    "active_total": 0, "queued_bg": 0, "queued_total": 0, "utilization": 0.2}
        if path.endswith("/gateway/validate"):
            replies.append(body)
            return {"ok": True}
        assert method == "POST" and path.endswith("/generate")
        calls.append(body)
        if body.get("interactive_validation"):
            skipped = replace(usage, status="skipped_before_exec", attempt=0, prompt_tokens=0,
                              completion_tokens=0, cached_tokens=0, recovery_action="reroute")
            rerouted = GenerationResult("", skipped, recovery_action=RecoveryAction.REROUTE,
                                        discarded_or_rerouted=True)
            return [{"type": "validate", "validation_id": "check", "request": dict(body, bound_matter_rev=3),
                     "partial": "", "now_ms": 55},
                    {"type": "result", "result": asdict(rerouted)}]
        return asdict(result)

    mock_http(monkeypatch, request)
    gateway = GoPriorityGatewayProxy(GoDaemonClient("unix:///tmp/pa-test.sock"), "r",
                                     preempt_mode="version_aware_resume", enable_slot_entry_freshness=True)

    async def run():
        req = GenerationRequest("notice", "trace", "signal_matter", "background", "系统", "提问",
                                bound_matter_key="task:one", bound_matter_rev=2, bound_policy_rev=4,
                                hard_expires_at_ms=900, allow_prefix_resume=False)
        with gateway.inherit_priority([asyncio.current_task()]):
            res = await gateway.execute(req, priority_rank=2, deadline_ms=800, on_usage=observed.append)
        assert res == result and res.recovery_action is RecoveryAction.NONE
        assert observed == [usage] and gateway.stats.total_cached_tokens == 5
        assert gateway.current_utilization() == 0.2
        body, = calls
        assert "recovery_validator" not in body
        for field in ("bound_matter_key", "bound_matter_rev", "bound_policy_rev", "hard_expires_at_ms",
                      "allow_prefix_resume", "user_prompt"):
            assert body[field] == getattr(req, field)
        assert body["priority_rank"] == 2 and body["deadline_ms"] == 800
        acquire, release = boosts
        assert acquire["action"] == "acquire" and body["batch_id"] in acquire["batch_ids"]
        assert release["action"] == "release" and release["lease_id"] == "lease"

        loop = asyncio.get_running_loop()

        def validate(current, partial, now):
            assert asyncio.get_running_loop() is loop
            assert current.bound_matter_rev == 3 and partial == "" and now == 55
            return RecoveryDecision(RecoveryAction.REROUTE, "policy changed")

        res = await gateway.execute(replace(req, recovery_validator=validate), on_usage=observed.append)
        assert replies[0]["validation_id"] == "check" and replies[0]["decision"]["action"] == "reroute"
        assert res.discarded_or_rerouted and observed == [usage]

    asyncio.run(run())


def test_stage_b_counts_each_executed_attempt_without_bind(monkeypatch):
    first = UsageRecord("r", "extract", 1, "semantic_extract", "background", "local",
                        10, 3, 0, 1, 5, 8, status="preempted", run_id="r", exec_started_ms=2)
    last = replace(first, attempt=2, status="ok", recovery_action="restart", completion_tokens=7,
                   submitted_ms=9, exec_started_ms=15, first_token_ms=17, done_ms=21)

    def request(method, path, body):
        if path.endswith("/gateway/config"):
            return {"capabilities": {}}
        if path.endswith("/policies"):
            return {"ok": True}
        if path.endswith("/gateway/utilization"):
            return {"stats": {"preemptions_triggered": 1, "restarts_completed": 1}}
        assert path.endswith("/generate") and body["lane"] == "background" and body["preemptible"]
        return dict(asdict(GenerationResult("done", last, preempt_count=1, recovery_action=RecoveryAction.RESTART)),
                    attempts=[asdict(first), asdict(last)])

    mock_http(monkeypatch, request)
    client = GoDaemonClient("unix:///tmp/pa-test.sock")
    gateway = GoPriorityGatewayProxy(client, "r")
    runtime = PersonalAgentRuntime("matter", gateway, GoSQLiteStoreProxy(client, "r"), lambda: 0)
    req = GenerationRequest("extract", "r", "semantic_extract", "foreground", "extract", "text")
    result = asyncio.run(runtime.execute(req))
    assert result.usage == last and result.recovery_action is RecoveryAction.RESTART
    assert runtime.metrics.stage_b_calls == 2 and runtime.metrics.stage_b_tokens == 30
    assert runtime.metrics.stage_b_wait_max_ms == 6 and gateway.stats.preemptions_triggered == 1


@pytest.mark.parametrize("trace", TRACES)
def test_cached_replay_parity_and_accounting(trace):
    require_bind()
    path = ROOT / "benchmarks" / trace
    # A cached replay leaves blank media observations blank. Compare the same
    # inputs on both engines, without assuming live transcription accuracy.
    expected = asyncio.run(run_replay(path, "matter", perception_mode="cached"))
    actual = asyncio.run(run_replay(path, "matter", perception_mode="cached", runtime_engine="go"))
    assert actual.eventual_critical_recall == expected.eventual_critical_recall
    assert actual.false_interruptions == expected.false_interruptions
    assert actual.metadata["backend_kind"] == "mock"
    assert actual.metadata["config"]["runtime_engine"] == "go"
    assert json.loads(actual.metadata["config_json"])["runtime_engine"] == "go"
    ledger = actual.usage_ledger
    assert len(ledger) == actual.llm_calls_total > 0
    assert actual.total_tokens == sum(u["prompt_tokens"] + u["completion_tokens"] for u in ledger)
    assert actual.total_tokens == actual.mock_simulated_tokens
    assert actual.total_tokens == actual.cached_tokens + actual.uncached_prompt_tokens + actual.completion_tokens
    assert all(row["run_id"] == actual.run_id for row in ledger + actual.outbox_items + actual.event_decisions)
    assert actual.outbox_items and {e["request_id"] for e in actual.outbox_items} <= {u["request_id"] for u in ledger}


def test_tcp_external_daemon_stress_and_fresh_runs(tmp_path, monkeypatch):
    require_bind(socket.AF_INET)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    db = tmp_path / "batch.sqlite"
    event = SignalEnvelope("private-event", "mail", Modality.TEXT, "版画课程改到10:30", 1, 1, 1,
                           evidence_ref="media/private.png")
    bundle = ({"trace_id": "example", "duration_ms": 100}, [event], [], {}, [])
    ids = []
    with GoDaemonProcess(db_path=str(db), unix_socket=False) as daemon:
        assert daemon.url.startswith("http://127.0.0.1:")
        for _ in range(2):
            report = asyncio.run(run_stress_test(
                runtime_engine="go", go_daemon_url=daemon.url, preloaded_bundle=bundle,
                sample_interval_ms=50, semantic_mode="llm", perception_mode="cached",
            ))
            ids.append(report.run_id)
            assert report.stress["samples"] and report.total_signals == 1
            attempts = [u for u in report.usage_ledger if u["purpose"] == "semantic_extract"]
            assert report.stage_b_calls == len(attempts) > 0
            assert report.stage_b_tokens == sum(u["prompt_tokens"] + u["completion_tokens"] for u in attempts)
            store = GoSQLiteStoreProxy(daemon.client, report.run_id)
            assert store.resolve_opaque_mapping("ev#001") == event.event_id
            assert store.get_run_metadata().config_json == report.metadata["config_json"]
        assert ids[0] != ids[1] and [r["run_id"] for r in store.list_all_runs()] == ids
    with closing(sqlite3.connect(db)) as conn:
        for table in ("seen_events", "outbox", "usage_ledger", "opaque_mappings"):
            counts = dict(conn.execute(f"SELECT run_id, COUNT(*) FROM {table} GROUP BY run_id"))
            assert set(counts) == set(ids) and counts[ids[0]] == counts[ids[1]] > 0


@pytest.fixture
def proxies():
    require_bind()
    with GoDaemonProcess() as daemon:
        path = Path(daemon.url.removeprefix("unix://"))
        assert len(bytes(path)) < 80 and path.is_socket()
        client = daemon.client
        run_id = client.request("POST", "/v1/runs", {"policy_mode": "matter"})["run_id"]
        yield GoSQLiteStoreProxy(client, run_id), GoPriorityGatewayProxy(
            client, run_id, preempt_mode="version_aware_resume", enable_slot_entry_freshness=True,
        )
    assert not path.exists()


def test_proxy_read_only_memory_and_delivery(proxies):
    store, _ = proxies
    env = SignalEnvelope("event", "mail", Modality.TEXT, "资料整理", 1, 1, 2, evidence_ref="doc")
    assert store.record_event_if_new(env) and not store.record_event_if_new(env)
    store.save_policy(PolicyRule(2, default_action=ActionRoute.NOTIFY, created_at_ms=2))
    state = MatterState("task:一 & 二", env.owner, env.scope, "资料", evidence_refs=["doc", "private"], updated_at_ms=3)
    entry = OutboxEntry("out", env.owner, state.matter_key, 1, 2, ActionRoute.NOTIFY, "资料整理", ["doc"], 2, 3)
    assert store.commit_matter_and_outbox(state, entry) == (True, 0)
    assert store.verify_and_deliver("out", 1, 2, ActionRoute.NOTIFY, 4) == (True, "delivered")
    assert store.has_delivered_notify(state.matter_key, 1)
    store.save_matter_revision(replace(state, rev=2, updated_at_ms=10))
    assert store.has_delivered_earlier_rev(state.matter_key, 2)
    view = ReadOnlyMemoryView(store)
    q = MemoryQuery(env.owner, env.scope, as_of_ms=4)
    snapshot = view.query(q)
    assert snapshot.policy_rev == 2 and snapshot.evidence_refs == ("doc",)
    assert snapshot.matters[0].rev == 1 and view.query(replace(q, as_of_ms=10)).matters[0].rev == 2
    assert not view.query(replace(q, owner="other")).matters
    assert not store.list_usage()


async def wait_for_slot(store, queued=0):
    async with asyncio.timeout(3):
        while True:
            data = store.client.request("GET", f"/v1/runs/{store.run_id}/gateway/utilization")
            if data["active_total"] == 1 and data["queued_bg"] == queued:
                return
            await asyncio.sleep(0.002)


def test_foreground_preemption_and_attempt_callbacks(proxies):
    store, gateway = proxies
    bg = GenerationRequest("bg", "trace", "long_digest", "background", "整理", "整理记录" * 80, max_tokens=300)
    fg = GenerationRequest("fg", "trace", "chat_qa", "foreground", "回答", "几点？", preemptible=False)

    async def run():
        observed = []
        task = asyncio.create_task(gateway.execute(bg, priority_rank=2, on_usage=observed.append))
        await wait_for_slot(store)
        await gateway.execute(fg, priority_rank=0)
        result = await task
        assert gateway.stats.preemptions_triggered == result.preempt_count == 1
        assert observed == [u for u in store.list_usage() if u.request_id == "bg"]
        assert [u.attempt for u in observed] == [1, 2]
        assert observed[0].status == "preempted" and observed[1].status in ("ok", "resumed_ok")

    asyncio.run(run())


def long_chat():
    return GenerationRequest("fg", "trace", "chat_qa", "foreground", "回答",
                             "- 资料" + "整理记录" * 80 + "\n用户提问: 资料", max_tokens=300)


def test_post_preemption_policy_change_charges_only_partial(proxies):
    store, gateway = proxies
    state = MatterState("meeting:a", "demo-user", "work", "讨论")
    store.save_matter_revision(state)
    req = GenerationRequest("notice", "trace", "signal_matter", "background", "提醒", "讨论" * 160,
                            max_tokens=300, bound_matter_key=state.matter_key, bound_matter_rev=1, bound_policy_rev=1)

    async def run():
        observed = []
        task = asyncio.create_task(gateway.execute(req, on_usage=observed.append))
        await wait_for_slot(store)
        chat = asyncio.create_task(gateway.execute(long_chat(), priority_rank=0))
        await wait_for_slot(store, queued=1)
        store.save_policy(PolicyRule(2, default_action=ActionRoute.DIGEST))
        await chat
        result = await task
        assert result.recovery_action is RecoveryAction.REROUTE
        assert gateway.stats.reroutes_completed == 1 and gateway.stats.slot_entry_reroutes == 0
        assert observed == [result.usage] and result.usage.status == "preempted"
        assert result.usage.total_tokens > 0 and len(store.list_usage()) == 2

    asyncio.run(run())


def test_slot_entry_discard_and_reroute_without_billing(proxies):
    store, gateway = proxies
    first = MatterState("meeting:a", "demo-user", "work", "讨论")
    second = replace(first, matter_key="meeting:b")
    store.save_matter_revision(first)
    store.save_matter_revision(second)

    async def run():
        observed = []
        blocker = asyncio.create_task(gateway.execute(long_chat(), priority_rank=0))
        await wait_for_slot(store)
        queued = [asyncio.create_task(gateway.execute(GenerationRequest(
            state.matter_key, "trace", "signal_matter", "background", "提醒", "讨论",
            bound_matter_key=state.matter_key, bound_matter_rev=1, bound_policy_rev=1,
        ), on_usage=observed.append)) for state in (first, second)]
        await wait_for_slot(store, queued=2)
        store.commit_matter_and_outbox(replace(first, status="cancelled", rev=2), None)
        store.save_policy(PolicyRule(2, default_action=ActionRoute.DIGEST))
        await blocker
        results = await asyncio.gather(*queued)
        assert [r.recovery_action for r in results] == [RecoveryAction.DISCARD, RecoveryAction.REROUTE]
        assert all(r.usage.status == "skipped_before_exec" and r.usage.total_tokens == 0 for r in results)
        assert gateway.stats.slot_entry_discards == gateway.stats.slot_entry_reroutes == 1
        assert not observed and [u.request_id for u in store.list_usage()] == ["fg"]

    asyncio.run(run())


def test_runtime_rebuild_keeps_only_latest_evidence(proxies):
    store, gateway = proxies
    runtime = PersonalAgentRuntime("matter", gateway, store, lambda: 10, window_ms=0,
                                   ablation={"no_wake_gate": True})

    async def run():
        blocker = asyncio.create_task(gateway.execute(long_chat(), priority_rank=0))
        await wait_for_slot(store)
        for i, text in enumerate(("版画课程定在09:00", "版画课程改到10:30"), 1):
            env = SignalEnvelope(f"event-{i}", "mail", Modality.TEXT, text, i, i, i,
                                 evidence_ref=f"private-{i}.txt")
            await runtime.ingest_signal(env)
            await wait_for_slot(store, queued=i)
        await blocker
        await runtime.flush_and_drain()
        assert runtime.metrics.slot_entry_discards == runtime.metrics.slot_entry_rebuilds == 1
        entry, = store.list_outbox()
        assert entry["matter_rev"] == 2 and entry["evidence_refs"] == ["private-2.txt"]
        assert "10:30" in entry["content"] and "09:00" not in entry["content"]
        usage, = [u for u in store.list_usage() if u.lane == "background"]
        assert usage.request_id == entry["request_id"] and usage.recovery_action == "restart"

    asyncio.run(run())
