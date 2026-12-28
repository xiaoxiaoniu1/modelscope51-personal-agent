"""Deterministic single-slot handoffs, per-attempt accounting and OpenAI SSE."""

from __future__ import annotations

import asyncio
import http.client
import io
import json
import socket
import threading
import time
import urllib.request
from contextlib import closing
from dataclasses import replace

import pytest

from pa.mock_backend import MockLowConcurrencyBackend
from pa.model import (
    GenerationRequest, GenerationResult, OpenAICompatibleBackend, PreemptedStreamInterrupt,
    PriorityModelGateway, TokenizerAdapter, estimate_tokens,
)
from pa.schema import BackendCapabilities, RecoveryAction, RecoveryDecision, UsageRecord
from pa.store import SQLiteStore


@pytest.fixture
def store():
    with closing(SQLiteStore()) as ledger:
        yield ledger


BG = GenerationRequest("bg", "test", "signal_matter", "background", "提醒", "排练 09:30",
                       bound_matter_key="event", bound_matter_rev=1, bound_policy_rev=1)
CHAT = GenerationRequest("chat", "test", "chat_qa", "foreground", "", "更新")


class ControlledBackend:
    """Pause after generating a known prefix until the gateway signals a preemption."""

    model_id = "controlled"

    def __init__(self, pauses=1, cached=6):
        self.capabilities = BackendCapabilities(supports_continue_final_message=True)
        self.pauses = pauses
        self.cached = cached
        self.streaming = asyncio.Event()
        self.calls = []

    async def generate(self, req, submitted_ms, now_ms_fn, abort_event, assistant_prefix, attempt):
        self.calls.append((req, assistant_prefix, abort_event))
        usage = UsageRecord(
            req.trace_id, req.request_id, attempt, req.purpose, req.lane, self.model_id,
            10, 3, self.cached if assistant_prefix else 0, submitted_ms, now_ms_fn(), now_ms_fn(),
            usage_source="mock_simulated",
        )
        if req.lane == "background" and attempt <= self.pauses:
            self.streaming.set()
            await asyncio.wait_for(abort_event.wait(), 1)
            self.streaming.clear()
            usage.status = "preempted"
            usage.abort_requested_ms = now_ms_fn()
            usage.stream_closed_ms = usage.done_ms = now_ms_fn()
            raise PreemptedStreamInterrupt(assistant_prefix or req.user_prompt, usage)
        return GenerationResult((assistant_prefix or req.user_prompt) + "。", usage)


async def handoff(gateway, req=BG, count=1):
    task = asyncio.create_task(gateway.execute(req, priority_rank=2))
    for i in range(count):
        await asyncio.wait_for(gateway.backend.streaming.wait(), 1)
        await gateway.execute(replace(CHAT, request_id=f"chat-{i}"), priority_rank=0)
    return await asyncio.wait_for(task, 1)


@pytest.mark.parametrize("action", [
    RecoveryAction.RESUME, RecoveryAction.RESTART, RecoveryAction.DISCARD,
    RecoveryAction.REROUTE, RecoveryAction.CORRECT,
])
def test_live_validation_after_chat(store, action):
    backend = ControlledBackend()
    gateway = PriorityModelGateway(backend, store, concurrency=1, preempt_mode="version_aware_resume")
    validators = []

    def validate(req, partial, now):
        # Both the aborted attempt and Chat must already be visible at validation time.
        assert gateway._active_bg == 1
        assert {row.status for row in store.list_usage()} == {"preempted", "ok"}
        assert req.bound_matter_key == "event" and req.bound_matter_rev == req.bound_policy_rev == 1
        assert partial == "排练 09:30"
        validators.append(now)
        if action in (RecoveryAction.RESTART, RecoveryAction.CORRECT):
            return RecoveryDecision(action, "revised", "更正" if action == RecoveryAction.CORRECT else "",
                                    "排练 10:00", latest_matter_rev=2, latest_policy_rev=3)
        return RecoveryDecision(action, "post-chat state")

    result = asyncio.run(handoff(gateway, replace(BG, recovery_validator=validate)))
    assert len(validators) == 1
    assert result.preempt_count == gateway.stats.preemptions_triggered == 1
    assert result.recovery_action == action
    assert gateway._active_total == gateway._active_bg == 0
    rows = [row for row in store.list_usage() if row.lane == "background"]
    assert rows[0].status == "preempted" and rows[0].total_tokens == 13
    assert rows[0].slot_released_ms <= validators[0]
    assert len(store.list_usage()) == len(backend.calls)
    if action in (RecoveryAction.DISCARD, RecoveryAction.REROUTE):
        assert len(rows) == 1 and len(backend.calls) == 2
        assert result.discarded_or_rerouted and not result.text
        assert gateway.stats.discards_completed == int(action == RecoveryAction.DISCARD)
        assert gateway.stats.reroutes_completed == int(action == RecoveryAction.REROUTE)
        return

    assert len(rows) == 2 and rows[1].attempt == 2 and rows[1].recovery_action == action.value
    req, prefix, _ = backend.calls[-1]
    assert not result.discarded_or_rerouted and not result.incomplete
    if action == RecoveryAction.RESUME:
        assert prefix == "排练 09:30" and result.text == "排练 09:30。"
        assert result.was_preempted_and_resumed
        assert gateway.stats.resumes_completed == 1
        assert gateway.stats.cached_tokens_on_resume == gateway.stats.total_cached_tokens == 6
    else:
        assert not prefix and "09:30" not in result.text and "10:00" in result.text
        assert req.bound_matter_rev == 2 and req.bound_policy_rev == 3
        assert req.system_prompt == ("更正" if action == RecoveryAction.CORRECT else BG.system_prompt)
        assert gateway.stats.restarts_completed == 1 and gateway.stats.resumes_completed == 0
        assert gateway.stats.corrections_triggered == int(action == RecoveryAction.CORRECT)
        assert BG.user_prompt == "排练 09:30" and BG.bound_matter_rev == 1


@pytest.mark.parametrize("case", ["schema", "llamacpp", "generic_openai", "opt_out", "blank", "abort_restart"])
def test_unsafe_prefix_always_restarts(store, case):
    backend = ControlledBackend()
    if case in ("llamacpp", "generic_openai"):
        backend.capabilities = OpenAICompatibleBackend(backend_profile=case).capabilities
    schema = {"name": "record", "schema": {"type": "object"}} if case == "schema" else None
    req = replace(BG, json_schema=schema, allow_prefix_resume=case != "opt_out",
                  user_prompt="   " if case == "blank" else BG.user_prompt,
                  recovery_validator=lambda *_: RecoveryDecision(RecoveryAction.RESUME, "unchanged"))
    mode = "abort_restart" if case == "abort_restart" else "version_aware_resume"
    gateway = PriorityModelGateway(backend, store, preempt_mode=mode)
    result = asyncio.run(handoff(gateway, req))
    retried, prefix, _ = backend.calls[-1]
    assert not prefix and retried.json_schema == schema
    assert result.recovery_action == RecoveryAction.RESTART
    assert gateway.stats.restarts_completed == 1 and gateway.stats.cached_tokens_on_resume == 0


def test_prefix_resume_counts_cache_miss(store):
    gateway = PriorityModelGateway(ControlledBackend(cached=0), store, preempt_mode="prefix_resume")
    result = asyncio.run(handoff(gateway))
    assert result.recovery_action == RecoveryAction.RESUME
    assert gateway.stats.cache_miss_fallbacks == 1


def test_repeated_preemption_never_returns_truncated_success(store):
    gateway = PriorityModelGateway(ControlledBackend(pauses=4), store)
    result = asyncio.run(handoff(gateway, count=4))
    assert result.incomplete and not result.was_preempted_and_resumed and result.text == ""
    assert result.preempt_count == 4 and result.usage.status == "incomplete_aborted"
    assert gateway.stats.incomplete_aborts == 1
    rows = [r for r in store.list_usage() if r.lane == "background"]
    assert [r.status for r in rows] == ["preempted"] * 3 + ["incomplete_aborted"]
    assert [r.attempt for r in rows] == [1, 2, 3, 4]
    assert gateway.stats.total_cached_tokens == sum(r.cached_tokens for r in rows) == 18


def test_mock_prefill_releases_slot_before_first_token(store):
    backend = MockLowConcurrencyBackend(speedup=1, prefill_tok_per_s=1000, decode_tok_per_s=10000)
    gateway = PriorityModelGateway(backend, store, preempt_mode="version_aware_resume")

    def discard(req, partial, now):
        assert not partial
        return RecoveryDecision(RecoveryAction.DISCARD, "cancelled")

    async def run():
        task = asyncio.create_task(gateway.execute(replace(BG, user_prompt="长" * 5000, recovery_validator=discard)))
        await asyncio.sleep(0)
        await asyncio.wait_for(gateway.execute(CHAT, priority_rank=0), 1)
        return await task

    assert asyncio.run(run()).discarded_or_rerouted
    bg, fg = sorted(store.list_usage(), key=lambda row: row.lane)
    assert bg.completion_tokens == 0 and bg.first_meaningful_token_ms is None
    assert bg.usage_source == fg.usage_source == "mock_simulated"
    assert bg.exec_started_ms <= bg.abort_requested_ms <= bg.stream_closed_ms <= bg.slot_released_ms <= fg.exec_started_ms


@pytest.mark.parametrize("abortable", [False, True])
def test_boundary_scheduling_and_background_aging(store, abortable):
    class BoundaryBackend(ControlledBackend):
        async def generate(self, req, **kwargs):
            if req.request_id == "first":
                self.streaming.set()
                await release.wait()
            return await super().generate(req, **kwargs)

    backend = BoundaryBackend(pauses=0)
    backend.capabilities.supports_stream_abort = abortable
    now = 0
    gateway = PriorityModelGateway(backend, store, now_ms_fn=lambda: now, max_bg_wait_ms=100,
                                   preempt_mode="none" if abortable else "version_aware_resume")
    release = asyncio.Event()

    async def run():
        first = asyncio.create_task(gateway.execute(replace(BG, request_id="first")))
        await backend.streaming.wait()
        bg = asyncio.create_task(gateway.execute(BG, priority_rank=3, slack_ms=5000))
        await asyncio.sleep(0)
        nonlocal now
        now = 100
        normal = asyncio.create_task(gateway.execute(CHAT, priority_rank=1))
        critical = asyncio.create_task(gateway.execute(replace(CHAT, request_id="critical"), priority_rank=0))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(first, bg, normal, critical)

    asyncio.run(run())
    assert [r.request_id for r, _, _ in backend.calls] == ["first", "critical", "bg", "chat"]
    assert [r.max_tokens for r, _, _ in backend.calls] == ([128] * 4 if abortable else [96, 128, 96, 128])
    assert all(ev is None for _, _, ev in backend.calls)
    assert gateway.stats.preemptions_triggered == 0


def clock_ms():
    return time.monotonic_ns() // 1_000_000


def sse(**obj):
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def delta(text):
    return sse(id="server-123", choices=[{"delta": {"content": text}}])


@pytest.mark.parametrize("profile", ["vllm", "llamacpp", "generic_openai", "polystrata"])
@pytest.mark.parametrize("guided", [True, False])
def test_payload_and_reported_sse_usage(monkeypatch, profile, guided):
    sent = []
    usage = {"prompt_tokens": 12, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 9}}

    def open_stream(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(delta("内容") + sse(usage=usage) + b"data: [DONE]\n")

    monkeypatch.setattr(urllib.request, "urlopen", open_stream)
    url = "https://remote.invalid" if profile == "vllm" else "http://127.0.0.1:8000"
    backend = OpenAICompatibleBackend(base_url=url, backend_profile=profile)
    schema = {"name": "record", "schema": {"type": "object"}} if guided else None
    req = replace(BG, json_schema=schema)
    res = asyncio.run(backend.generate(req, clock_ms(), clock_ms, assistant_prefix="开头"))
    payload, = sent
    assert backend.capabilities == BackendCapabilities(
        supports_stream_abort=True, supports_continue_final_message=profile == "vllm",
        supports_prefix_cache_stats=True, supports_guided_json=True,
        supports_chat_template_kwargs=profile == "vllm",
    )
    if profile == "vllm":
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    else:
        assert "chat_template_kwargs" not in payload
    if profile == "vllm" and not guided:
        assert payload["continue_final_message"] and not payload["add_generation_prompt"]
        assert payload["messages"][-1] == {"role": "assistant", "content": "开头"}
        assert res.text == "开头内容"
    else:
        assert "continue_final_message" not in payload and "add_generation_prompt" not in payload
        assert len(payload["messages"]) == 2 and res.text == "内容"
    if guided:
        assert payload["response_format"] == {"type": "json_schema", "json_schema": schema}
    assert res.usage.server_request_id == "server-123"
    assert res.usage.usage_source == "server_reported"
    assert res.usage.total_tokens == 16 and res.usage.uncached_prompt_tokens == 3


def test_thinking_and_fillers_do_not_mark_meaningful_output(monkeypatch):
    class Stream:
        def __iter__(self):
            yield delta("  ")
            yield delta("<thi")
            yield delta("nk>推理</think>")
            yield delta("嗯，")
            time.sleep(0.01)
            yield delta("明天下午")
            yield sse(choices=[{"finish_reason": "stop"}])
            yield sse(usage={"prompt_tokens": 0})

        def close(self):
            pass

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: Stream())
    monkeypatch.delenv("PA_TOKENIZER_JSON", raising=False)
    result = asyncio.run(OpenAICompatibleBackend().generate(CHAT, clock_ms(), clock_ms))
    assert result.usage.first_meaningful_token_ms > result.usage.first_token_ms
    assert result.text == "嗯，明天下午"
    assert result.usage.usage_source == "tokenizer_estimated"
    assert result.usage.completion_tokens == estimate_tokens("  <think>推理</think>嗯，明天下午")
    assert TokenizerAdapter().count("") == 0


@pytest.mark.parametrize("phase", ["headers", "prefill", "decode"])
def test_socket_shutdown_unblocks_reader(monkeypatch, phase):
    # Exercise urllib and http.client end to end with a blocking HTTP file.
    # The read cannot finish until the abort watcher shuts down its socket.
    waiting = threading.Event()
    shutdown = threading.Event()
    incoming = b"" if phase == "headers" else b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"
    if phase == "decode":
        incoming += delta("排练")

    class ResponseFile(io.BytesIO):
        def readline(self, *args):
            line = super().readline(*args)
            if line:
                return line
            waiting.set()
            assert shutdown.wait(2), "blocking read was never interrupted"
            raise OSError("socket closed")

    stream = ResponseFile(incoming)

    class Socket:
        def sendall(self, data):
            pass

        def makefile(self, mode):
            return stream

        def shutdown(self, how):
            assert how == socket.SHUT_RDWR
            shutdown.set()

        def close(self):
            pass

    monkeypatch.setattr(http.client.HTTPConnection, "connect", lambda conn: setattr(conn, "sock", Socket()))
    backend = OpenAICompatibleBackend("http://example.invalid/v1")

    async def abort():
        signal = asyncio.Event()
        task = asyncio.create_task(backend.generate(BG, clock_ms(), clock_ms, abort_event=signal))
        assert await asyncio.to_thread(waiting.wait, 2)
        signal.set()
        with pytest.raises(PreemptedStreamInterrupt) as raised:
            await asyncio.wait_for(task, 1)
        return raised.value

    intr = asyncio.run(abort())
    assert stream.closed and shutdown.is_set()
    assert intr.partial_text == ("排练" if phase == "decode" else "")
    usage = intr.partial_usage
    assert usage.usage_source == "tokenizer_estimated"
    assert usage.exec_started_ms <= usage.abort_requested_ms <= usage.stream_closed_ms
    assert usage.server_request_id == ("server-123" if phase == "decode" else "")
    if phase != "decode":
        assert usage.completion_tokens == 0 and usage.first_meaningful_token_ms is None


def test_mock_extracts_distinct_facts_and_opaque_sources():
    text = """【新到达信号(6条)】:
- [id=ev#001 | event_t=20] 皮肤科复诊改至 14:45，诊室 817
- [id=ev#002 | event_t=30] 高铁 D7654 检票口改至 F9
- [id=ev#003 | event_t=35] 厨房燃气报警
- [id=ev#004 | event_t=40] 订单 ZT887 已取消
- [id=ev#005 | event_t=41] 订单 ZT887 重开，送达时间 18:50
- [id=ev#006 | event_t=42] PR #761 测试通过"""
    reply = MockLowConcurrencyBackend._synthesize_response(replace(BG, purpose="semantic_extract", user_prompt=text))
    ops = json.loads(reply)["operations"]
    assert len(ops) == 6 and len({op["matter_key"] for op in ops}) == 5
    assert [op["source_event_ids"] for op in ops] == [[f"ev#{i:03d}"] for i in range(1, 7)]
    assert ops[0]["scheduled_time"] == "14:45" and "817" in ops[0]["location"]
    assert "F9" in ops[1]["location"] and "D7654" in ops[1]["notify_text"]
    assert ops[2]["urgency"] == "critical"
    assert ops[3]["op"] == "cancel" and ops[4]["op"] == "reopen"
    assert ops[3]["matter_key"] == ops[4]["matter_key"] and ops[4]["scheduled_time"] == "18:50"
    assert "通过" in ops[5]["notify_text"] and "失败" not in reply


@pytest.mark.parametrize(("cue", "polarity"), [("失败", "failure"), ("成功", "success")])
def test_mock_policy_polarity_and_dynamic_topic(cue, polarity):
    req = replace(CHAT, purpose="policy_compile", user_prompt=f"未来45分钟，只提醒我归档服务{cue}，其他静默")
    policy = json.loads(MockLowConcurrencyBackend._synthesize_response(req))
    assert policy["condition_polarity"] == polarity and policy["notify_topics"] == ["归档服务"]
    assert policy["ttl_minutes"] == 45 and policy["default_route"] == "silent_record"


def test_mock_uses_latest_state_without_echoing_previous_or_evidence():
    req = replace(BG, user_prompt="前状态: 上课 09:30\n新状态: 上课 10:00 | 证据: ref#007")
    assert MockLowConcurrencyBackend._synthesize_response(req) == "上课 10:00"


def test_explicit_cancellation_preserves_partial_and_frees_slot(store):
    backend = ControlledBackend()
    gateway = PriorityModelGateway(backend, store)

    async def cancel():
        task = asyncio.create_task(gateway.execute(BG))
        await backend.streaming.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(gateway.execute(CHAT), 1)

    asyncio.run(cancel())
    bg, fg = sorted(store.list_usage(), key=lambda row: row.lane)
    assert bg.status == "cancelled" and bg.total_tokens == 13
    assert bg.stream_closed_ms <= bg.slot_released_ms <= fg.exec_started_ms
    assert len(backend.calls) == 2


def test_revalidate_new_revision_on_second_interruption(store):
    backend = ControlledBackend(pauses=2)
    gateway = PriorityModelGateway(backend, store, preempt_mode="version_aware_resume")
    validated = []

    def validate(req, partial, now):
        validated.append((req.bound_matter_rev, req.bound_policy_rev, partial))
        if req.bound_matter_rev == 1:
            return RecoveryDecision(RecoveryAction.RESTART, "postponed", updated_user_prompt="排练 10:00",
                                    latest_matter_rev=2, latest_policy_rev=5)
        return RecoveryDecision(RecoveryAction.RESUME, "still current")

    result = asyncio.run(handoff(gateway, replace(BG, recovery_validator=validate), count=2))
    assert validated == [(1, 1, "排练 09:30"), (2, 5, "排练 10:00")]
    assert result.text == "排练 10:00。" and result.preempt_count == 2
    assert [r.recovery_action for r in store.list_usage() if r.lane == "background"] == [
        "none", "restart", "resume"
    ]


def test_mock_gate_changes_and_negated_policy_clause():
    req = replace(BG, purpose="semantic_extract", user_prompt=(
        "【新到达信号(2条)】:\n"
        "- [ev#005] ZZ198 航班登机口由C17改到G21\n"
        "- [ev#006] 原G21作废，ZZ198还是C17"
    ))
    first, second = json.loads(MockLowConcurrencyBackend._synthesize_response(req))["operations"]
    assert first["matter_key"] == second["matter_key"] == "flight:zz198"
    assert first["location"] == "登机口G21" and second["location"] == "登机口C17"
    assert second["op"] == "revert"

    req = replace(CHAT, purpose="policy_compile", user_prompt="只提醒我构建失败，不要提醒成功")
    policy = json.loads(MockLowConcurrencyBackend._synthesize_response(req))
    assert policy["condition_polarity"] == "failure" and policy["notify_topics"] == ["构建"]


def test_mock_decode_interrupt_resumes_exactly_once(store):
    started_decode = asyncio.Event()
    backend = MockLowConcurrencyBackend(speedup=100, decode_tok_per_s=20)
    gateway = PriorityModelGateway(backend, store)
    original = backend.generate

    async def generate(req, **kwargs):
        if req.lane == "background" and kwargs["attempt"] == 1:
            now = kwargs["now_ms_fn"]
            calls = 0

            def clock():
                nonlocal calls
                calls += 1
                if calls == 2:
                    started_decode.set()
                return now()

            kwargs["now_ms_fn"] = clock
        return await original(req, **kwargs)

    backend.generate = generate

    async def run():
        task = asyncio.create_task(gateway.execute(BG))
        await asyncio.wait_for(started_decode.wait(), 1)
        await gateway.execute(CHAT, priority_rank=0)
        return await task

    result = asyncio.run(run())
    assert result.text == BG.user_prompt and result.recovery_action == RecoveryAction.RESUME
    partial, resumed = [r for r in store.list_usage() if r.lane == "background"]
    assert partial.completion_tokens > 0
    assert partial.usage_source == resumed.usage_source == "mock_simulated"
    assert resumed.cached_tokens == gateway.stats.cached_tokens_on_resume > 0


@pytest.mark.parametrize("body", [
    b"", b"plain text", b"data: [DONE]\n", delta("部分"),
    delta("部分") + sse(error={"message": "failed"}) + b"data: [DONE]\n",
    delta("部分") + b"data: {bad frame}\n",
    delta("部分") + sse(choices=[{"finish_reason": "length"}]) + b"data: [DONE]\n",
])
def test_failed_sse_records_one_attempt(monkeypatch, store, body):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(body))
    gateway = PriorityModelGateway(OpenAICompatibleBackend(), store)
    with pytest.raises(RuntimeError, match="SSE"):
        asyncio.run(gateway.execute(CHAT))
    row, = store.list_usage()
    assert row.status == "error" and row.prompt_tokens > 0
    assert bool(row.completion_tokens) == body.startswith(delta("部分"))


def test_mock_output_respects_remaining_budget():
    backend = MockLowConcurrencyBackend(speedup=1000)
    req = replace(BG, max_tokens=1, user_prompt="新状态：荷花池荷叶调查")
    result = asyncio.run(backend.generate(req, clock_ms(), clock_ms))
    assert result.text == "荷" and result.usage.completion_tokens == 1
    resumed = asyncio.run(backend.generate(replace(req, max_tokens=5), clock_ms(), clock_ms, assistant_prefix="荷花池荷"))
    assert resumed.text == "荷花池荷叶" and resumed.usage.completion_tokens == 1
