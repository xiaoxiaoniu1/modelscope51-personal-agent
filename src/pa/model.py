"""Low-concurrency model gateway, interruptible OpenAI SSE and version-aware recovery."""

from __future__ import annotations

import asyncio
import http.client
import json
import math
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from collections.abc import Callable
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from typing import Any, Protocol

from pa.schema import BackendCapabilities, RecoveryAction, RecoveryDecision, UsageRecord
from pa.store import SQLiteStore

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_blocks(text: str, *, strip_edges: bool = True) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip() if strip_edges else cleaned


def estimate_tokens(text: str) -> int:
    """Deterministic logical token estimator for Chinese+ASCII mixed text."""
    if not text:
        return 1
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(4, cjk + math.ceil(other / 3.6))


class TokenizerAdapter:
    """Local counts are estimates even with a model-specific tokenizer."""

    usage_source = "tokenizer_estimated"

    def __init__(self) -> None:
        self.tokenizer = None
        path = os.getenv("PA_TOKENIZER_JSON")
        if path and os.path.isfile(path):
            try:
                from tokenizers import Tokenizer
            except ImportError:
                return
            self.tokenizer = Tokenizer.from_file(path)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is None:
            return estimate_tokens(text)
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)


@dataclass(slots=True)
class GenerationRequest:
    request_id: str
    trace_id: str
    purpose: str
    lane: str  # foreground | background
    system_prompt: str
    user_prompt: str
    max_tokens: int = 128
    temperature: float = 0.0
    json_schema: dict[str, Any] | None = None
    preemptible: bool = True
    bound_matter_key: str = ""
    bound_matter_rev: int | None = None
    bound_policy_rev: int | None = None
    deadline_ms: int | None = None
    allow_prefix_resume: bool = True
    recovery_validator: Callable[[GenerationRequest, str, int], RecoveryDecision] | None = None
    hard_expires_at_ms: int | None = None


@dataclass(slots=True)
class GenerationResult:
    text: str
    usage: UsageRecord
    was_preempted_and_resumed: bool = False
    preempt_count: int = 0
    recovery_action: RecoveryAction = RecoveryAction.NONE
    incomplete: bool = False
    discarded_or_rerouted: bool = False
    bound_policy_rev: int | None = None


class StreamGenerationError(RuntimeError):
    def __init__(self, partial_usage: UsageRecord) -> None:
        super().__init__("OpenAI SSE generation failed or ended without a complete reply")
        self.partial_usage = partial_usage


class PreemptedStreamInterrupt(Exception):
    """Raised internally when a background SSE stream yields its single slot to an arriving foreground Chat."""

    def __init__(self, partial_text: str, partial_usage: UsageRecord) -> None:
        super().__init__("Background stream preempted by foreground request")
        self.partial_text = partial_text
        self.partial_usage = partial_usage


class OnlineLatencyEstimator:
    """
    Online EWMA linear estimator for single/dual-slot inference service duration and rolling load `rho_t`:
        T_est(N_in, N_out) = base_ms + prefill_ms_per_tok * N_in + decode_ms_per_tok * N_out
    """

    def __init__(
        self,
        base_ms: float = 35.0,
        prefill_ms_per_tok: float = 0.45,
        decode_ms_per_tok: float = 14.0,
        ewma_alpha: float = 0.25,
    ) -> None:
        self.base_ms = base_ms
        self.prefill_ms_per_tok = prefill_ms_per_tok
        self.decode_ms_per_tok = decode_ms_per_tok
        self.ewma_alpha = ewma_alpha
        self._busy_history: deque[tuple[int, int]] = deque(maxlen=24)  # (done_ms, busy_duration_ms)

    def predict_ms(self, prompt_tokens: int, expected_output_tokens: int) -> int:
        est = (
            self.base_ms
            + self.prefill_ms_per_tok * max(1, prompt_tokens)
            + self.decode_ms_per_tok * max(1, expected_output_tokens)
        )
        return max(15, int(est))

    def observe(self, usage: UsageRecord, exec_started_ms: int) -> None:
        prefill_dur = max(1, usage.first_token_ms - exec_started_ms)
        decode_dur = max(1, usage.done_ms - usage.first_token_ms)
        eff_prompt = max(1, usage.prompt_tokens - usage.cached_tokens)

        obs_pre = prefill_dur / max(16, eff_prompt)
        obs_dec = decode_dur / max(1, usage.completion_tokens)
        a = self.ewma_alpha
        self.prefill_ms_per_tok = (1.0 - a) * self.prefill_ms_per_tok + a * min(5.0, obs_pre)
        self.decode_ms_per_tok = (1.0 - a) * self.decode_ms_per_tok + a * min(80.0, obs_dec)
        self._busy_history.append((usage.done_ms, max(1, usage.done_ms - exec_started_ms)))

    def rolling_utilization(self, now_ms: int, concurrency: int, queued_bg: int, window_ms: int = 3000) -> float:
        cutoff = now_ms - window_ms
        recent_busy = sum(dur for end_t, dur in self._busy_history if end_t >= cutoff)
        hist_rho = recent_busy / max(1.0, float(window_ms * concurrency))
        queue_pressure = (queued_bg * 0.22) / max(1, concurrency)
        return round(min(2.0, hist_rho + queue_pressure), 3)


class ModelBackend(Protocol):
    model_id: str
    capabilities: BackendCapabilities

    async def generate(
        self,
        req: GenerationRequest,
        submitted_ms: int,
        now_ms_fn,
        abort_event: asyncio.Event | None = None,
        assistant_prefix: str = "",
        attempt: int = 1,
    ) -> GenerationResult: ...


_SOCKET_ERRORS = (OSError, ValueError, http.client.HTTPException, urllib.error.URLError)


class _InterruptibleHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    """Expose the socket before urllib blocks reading even the HTTP headers."""

    def __init__(self, register: Callable[[socket.socket], None]) -> None:
        super().__init__()
        self.register = register

    def do_open(self, http_class, req, **kwargs):
        register = self.register

        class Connection(http_class):
            def getresponse(self):
                register(self.sock)
                return super().getresponse()

        return super().do_open(Connection, req, **kwargs)


def _has_meaningful_text(text: str) -> bool:
    # Both a think tag and a filler can be split across SSE frames.
    visible = strip_think_blocks(text)
    if "<think>".startswith(visible):
        return False
    visible = re.sub(r"^(?:(?:好的?|嗯+|当然|让我看看|ok(?:ay)?|sure)\b|[\s，。！、：,.!:…-])+", "", visible, flags=re.I)
    return bool(visible)


class OpenAICompatibleBackend:
    """OpenAI-compatible streaming backend with explicit server capabilities."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model_id: str = "qwen3-4b",
        api_key: str = "EMPTY",
        timeout_s: float = 60.0,
        capabilities: BackendCapabilities | None = None,
        backend_profile: str = "vllm",
    ) -> None:
        if backend_profile not in ("vllm", "polystrata", "llamacpp", "generic_openai"):
            raise ValueError(f"Unknown backend profile: {backend_profile}")
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.capabilities = capabilities or BackendCapabilities(
            supports_stream_abort=True,
            supports_continue_final_message=backend_profile == "vllm",
            supports_prefix_cache_stats=True,
            supports_guided_json=True,
            supports_chat_template_kwargs=backend_profile == "vllm",
        )
        self.tokenizer = TokenizerAdapter()

    async def generate(
        self,
        req: GenerationRequest,
        submitted_ms: int,
        now_ms_fn,
        abort_event: asyncio.Event | None = None,
        assistant_prefix: str = "",
        attempt: int = 1,
    ) -> GenerationResult:
        if not self.capabilities.supports_stream_abort:
            abort_event = None
        if (not self.capabilities.supports_continue_final_message
                or not req.allow_prefix_resume or req.json_schema is not None):
            assistant_prefix = ""

        messages = [
            {"role": "system", "content": req.system_prompt},
            {"role": "user", "content": req.user_prompt},
        ]
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.capabilities.supports_chat_template_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if assistant_prefix:
            messages.append({"role": "assistant", "content": assistant_prefix})
            payload["max_tokens"] = max(1, req.max_tokens - self.tokenizer.count(assistant_prefix))
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
        if req.json_schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": req.json_schema}

        http_req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        lock = threading.Lock()
        active_resp_holder: list[Any] = []
        abort_requested_ns_holder: list[int] = []
        abort_requested_ms = None
        chunks: list[str] = []
        server_request_id = ""
        reported = None
        first_visible_ns = first_meaningful_ns = None
        started = now_ms_fn()
        start_ns = time.monotonic_ns()

        def register(sock: socket.socket) -> None:
            with lock:
                if abort_requested_ns_holder:
                    raise OSError("stream cancelled before response")
                active_resp_holder[:] = [sock]

        def interrupt() -> None:
            nonlocal abort_requested_ms
            with lock:
                if abort_requested_ns_holder:
                    return
                abort_requested_ns_holder.append(time.monotonic_ns())
                abort_requested_ms = now_ms_fn()
                sock = active_resp_holder[0] if active_resp_holder else None
            # HTTPResponse.close() alone can wait for the buffered reader's
            # lock. Shutdown wakes the reader, which owns and closes the response.
            if sock is not None:
                with suppress(*_SOCKET_ERRORS):
                    sock.shutdown(socket.SHUT_RDWR)

        async def watch_abort(event: asyncio.Event) -> None:
            await event.wait()
            interrupt()

        def _stream_call() -> None:
            nonlocal first_visible_ns, first_meaningful_ns, server_request_id, reported
            finished = False
            finish_reason = None
            try:
                if abort_event is None:
                    resp = urllib.request.urlopen(http_req, timeout=self.timeout_s)
                else:
                    opener = urllib.request.build_opener(_InterruptibleHandler(register))
                    if abort_event.is_set():
                        return
                    resp = opener.open(http_req, timeout=self.timeout_s)
                try:
                    for raw_line in resp:
                        if abort_event is not None and abort_event.is_set():
                            break
                        line = raw_line.decode("utf-8").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            finished = True
                            break
                        if not data:
                            continue
                        obj = json.loads(data)
                        if obj.get("error") is not None:
                            raise ValueError("Upstream generation failed")
                        server_request_id = str(obj.get("id") or server_request_id)
                        choices = obj.get("choices") or []
                        if choices:
                            finish_reason = choices[0].get("finish_reason") or finish_reason
                            delta = choices[0].get("delta") or {}
                            content = delta.get("content") or ""
                            if not isinstance(content, str):
                                raise ValueError("Expected text delta")
                            if content:
                                chunks.append(content)
                                if first_visible_ns is None and content.strip():
                                    first_visible_ns = time.monotonic_ns()
                                if first_meaningful_ns is None and _has_meaningful_text("".join(chunks)):
                                    first_meaningful_ns = time.monotonic_ns()
                        usage = obj.get("usage")
                        if isinstance(usage, dict) and int(usage.get("prompt_tokens") or 0) > 0:
                            details = usage.get("prompt_tokens_details") or {}
                            reported = (int(usage["prompt_tokens"]), int(usage.get("completion_tokens") or 0),
                                        int(details.get("cached_tokens") or 0))
                    if finish_reason and finish_reason != "stop":
                        raise ValueError("Incomplete generation")
                    if not finished and not finish_reason:
                        raise ValueError("Unexpected EOF in SSE stream")
                finally:
                    resp.close()
            except _SOCKET_ERRORS:
                if abort_event is None or not abort_event.is_set():
                    raise
            finally:
                with lock:
                    active_resp_holder.clear()

        watcher = asyncio.create_task(watch_abort(abort_event)) if abort_event is not None else None
        stream_error = None
        try:
            await asyncio.to_thread(_stream_call)
        except (*_SOCKET_ERRORS, AttributeError, KeyError, TypeError, OverflowError) as exc:
            stream_error = exc
        except asyncio.CancelledError:
            if abort_event is not None:
                abort_event.set()
                interrupt()
            raise
        finally:
            if watcher is not None:
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher

        aborted = abort_event is not None and abort_event.is_set()
        if aborted and abort_requested_ms is None:
            interrupt()
        done = now_ms_fn()

        def event_ms(ns: int) -> int:
            return min(done, started + (ns - start_ns) // 1_000_000)

        raw = "".join(chunks)
        visible = strip_think_blocks(raw, strip_edges=False)
        combined = assistant_prefix + visible
        if reported:
            prompt_tokens, completion_tokens, cached_tokens = reported
        else:
            prompt_tokens = sum(self.tokenizer.count(m["content"]) for m in messages)
            completion_tokens = self.tokenizer.count(raw)
            cached_tokens = 0
        usage = UsageRecord(
            trace_id=req.trace_id, request_id=req.request_id, attempt=attempt, purpose=req.purpose,
            lane=req.lane, model_id=self.model_id, prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens, cached_tokens=cached_tokens, submitted_ms=submitted_ms,
            first_token_ms=event_ms(first_visible_ns) if first_visible_ns is not None else done,
            first_meaningful_token_ms=event_ms(first_meaningful_ns) if first_meaningful_ns is not None else None,
            done_ms=done, exec_started_ms=started, abort_requested_ms=abort_requested_ms,
            stream_closed_ms=done if aborted else None, server_request_id=server_request_id,
            usage_source="server_reported" if reported else self.tokenizer.usage_source,
            status="preempted" if aborted else "resumed_ok" if assistant_prefix else "ok",
        )
        if aborted:
            raise PreemptedStreamInterrupt(combined, usage)
        if stream_error is not None or not visible.strip():
            usage.status = "error"
            raise StreamGenerationError(usage) from stream_error
        return GenerationResult(combined.strip(), usage)


@dataclass(slots=True)
class GatewayPreemptionStats:
    preemptions_triggered: int = 0
    resumes_completed: int = 0
    restarts_completed: int = 0
    discards_completed: int = 0
    reroutes_completed: int = 0
    corrections_triggered: int = 0
    cache_miss_fallbacks: int = 0
    incomplete_aborts: int = 0
    cached_tokens_on_resume: int = 0
    total_cached_tokens: int = 0
    slot_entry_discards: int = 0
    slot_entry_reroutes: int = 0
    slot_entry_rebuilds: int = 0


class VersionAwareRecoveryController:
    """Validate against live business state, then apply transport constraints."""

    @staticmethod
    def decide(
        req: GenerationRequest, partial_text: str, now_ms: int, mode: str, capabilities: BackendCapabilities
    ) -> RecoveryDecision:
        if mode == "version_aware_resume" and req.hard_expires_at_ms is not None and now_ms > req.hard_expires_at_ms:
            return RecoveryDecision(RecoveryAction.DISCARD, "hard_expired")
        if mode == "version_aware_resume" and req.recovery_validator is not None:
            decision = req.recovery_validator(req, partial_text, now_ms)
        elif mode == "version_aware_resume" and req.deadline_ms is not None and now_ms > req.deadline_ms:
            return RecoveryDecision(RecoveryAction.DISCARD, "expired")
        elif mode in ("prefix_resume", "version_aware_resume"):
            decision = RecoveryDecision(RecoveryAction.RESUME, "continue partial generation")
        else:
            return RecoveryDecision(RecoveryAction.RESTART, "restart from token zero")

        if decision.action == RecoveryAction.RESUME and (
            req.json_schema is not None or not capabilities.supports_continue_final_message
            or not req.allow_prefix_resume or not partial_text.strip()
        ):
            return replace(decision, action=RecoveryAction.RESTART, reason="prefix continuation unavailable")
        return decision


@dataclass(slots=True)
class _Waiter:
    rank: int
    slack_ms: int
    lane: str
    enqueued_ms: int
    ready: asyncio.Future[bool]
    task: asyncio.Task
    base_rank: int


class PriorityModelGateway:
    """Shared admission, least-slack scheduling, preemption and per-attempt accounting."""

    def __init__(
        self,
        backend: ModelBackend,
        store: SQLiteStore,
        concurrency: int = 1,
        reserve_foreground_slot: bool = True,
        preempt_mode: str = "prefix_resume",
        now_ms_fn=None,
        max_preempt_attempts: int = 3,
        max_bg_wait_ms: int = 10_000,
        enable_slot_entry_freshness: bool = False,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if preempt_mode not in ("none", "abort_restart", "prefix_resume", "version_aware_resume"):
            raise ValueError(f"Unsupported preempt_mode: {preempt_mode}")
        self.backend = backend
        self.store = store
        self.concurrency = concurrency
        self.preempt_mode = preempt_mode
        self.max_preempt_attempts = max_preempt_attempts
        self.max_bg_wait_ms = max_bg_wait_ms
        self.enable_slot_entry_freshness = enable_slot_entry_freshness
        self.capabilities = getattr(backend, "capabilities", BackendCapabilities())
        if reserve_foreground_slot and concurrency >= 2:
            self.max_background_slots = concurrency - 1
        else:
            self.max_background_slots = concurrency
        self._now_ms_fn = now_ms_fn or (lambda: int(time.monotonic() * 1000))

        self.estimator = OnlineLatencyEstimator()
        self.stats = GatewayPreemptionStats()

        self._active_total = 0
        self._active_bg = 0
        self._active_bg_abort_events: dict[asyncio.Event, tuple[asyncio.Task, bool]] = {}
        self._boosts: Counter[asyncio.Task] = Counter()
        self._waiters: list[_Waiter] = []

    def _preempt_background(self, rank: int) -> None:
        if self._active_total < self.concurrency:
            return
        for event, (task, aged) in self._active_bg_abort_events.items():
            if task not in self._boosts and not event.is_set() and (not aged or rank == 0):
                event.set()
                self.stats.preemptions_triggered += 1
                break

    @contextmanager
    def inherit_priority(self, tasks: list[asyncio.Task]):
        # One extraction task owns all slices and retries, even before it first queues.
        self._boosts.update(tasks)
        for waiter in self._waiters:
            if waiter.task in tasks:
                waiter.rank = 0
                self._preempt_background(0)
        self._wake_next()
        try:
            yield
        finally:
            for task in tasks:
                self._boosts[task] -= 1
                if not self._boosts[task]:
                    del self._boosts[task]
            for waiter in self._waiters:
                if waiter.task not in self._boosts:
                    waiter.rank = waiter.base_rank

    def current_utilization(self) -> float:
        queued_bg = sum(w.lane == "background" and not w.ready.done() for w in self._waiters)
        return self.estimator.rolling_utilization(
            now_ms=self._now_ms_fn(),
            concurrency=self.concurrency,
            queued_bg=queued_bg + self._active_bg,
        )

    async def execute(
        self,
        req: GenerationRequest,
        priority_rank: int = 1,
        deadline_ms: int | None = None,
        slack_ms: int = 0,
        respect_priority: bool = True,
        on_usage: Callable[[UsageRecord], None] | None = None,
    ) -> GenerationResult:
        if deadline_ms is not None:
            req = replace(req, deadline_ms=deadline_ms)
        if req.lane == "background" and not self.capabilities.supports_stream_abort:
            req = replace(req, max_tokens=min(req.max_tokens, 96))
        est_in = estimate_tokens(req.system_prompt) + estimate_tokens(req.user_prompt)
        est_dur = self.estimator.predict_ms(est_in, min(req.max_tokens, 64))
        now_0 = self._now_ms_fn()
        computed_slack = (req.deadline_ms - now_0 if req.deadline_ms is not None else slack_ms) - est_dur

        preempt_count = 0
        partial_text = ""
        last_partial: UsageRecord | None = None
        task = asyncio.current_task()

        while True:
            submitted_ms = self._now_ms_fn() if preempt_count else now_0
            if respect_priority and (req.lane == "foreground" or task in self._boosts):
                self._preempt_background(0 if task in self._boosts else priority_rank)

            aged = await self._acquire(
                req.lane, priority_rank if respect_priority else 1, computed_slack if respect_priority else 0,
                enqueued_ms=now_0,
            )
            started = self._now_ms_fn()
            abort_ev = None
            usage = None
            action = RecoveryAction.NONE
            assistant_prefix = ""
            try:
                decision = None
                if last_partial is not None:
                    decision = VersionAwareRecoveryController.decide(
                        req, partial_text, started, self.preempt_mode, self.capabilities
                    )
                elif (self.enable_slot_entry_freshness and self.preempt_mode == "version_aware_resume"
                      and (req.recovery_validator is not None or req.hard_expires_at_ms is not None)):
                    # No prefix exists on first admission. Check business state only.
                    if req.hard_expires_at_ms is not None and started > req.hard_expires_at_ms:
                        decision = RecoveryDecision(RecoveryAction.DISCARD, "hard_expired")
                    elif req.recovery_validator is not None:
                        decision = req.recovery_validator(req, "", started)
                    else:
                        decision = RecoveryDecision(RecoveryAction.RESUME, "unchanged")

                if decision is not None:
                    if decision.action in (RecoveryAction.DISCARD, RecoveryAction.REROUTE):
                        if last_partial is None:
                            if decision.action == RecoveryAction.DISCARD:
                                self.stats.slot_entry_discards += 1
                            else:
                                self.stats.slot_entry_reroutes += 1
                            skipped_usage = UsageRecord(
                                trace_id=req.trace_id, request_id=req.request_id, attempt=0,
                                purpose=req.purpose, lane=req.lane, model_id=self.backend.model_id,
                                prompt_tokens=0, completion_tokens=0, cached_tokens=0,
                                submitted_ms=submitted_ms, first_token_ms=started, done_ms=started,
                                exec_started_ms=started, slot_released_ms=started,
                                status="skipped_before_exec", recovery_action=decision.action.value,
                            )
                            return GenerationResult("", skipped_usage, recovery_action=decision.action,
                                                    discarded_or_rerouted=True)
                        if decision.action == RecoveryAction.DISCARD:
                            self.stats.discards_completed += 1
                        else:
                            self.stats.reroutes_completed += 1
                        return GenerationResult(
                            "", last_partial, preempt_count=preempt_count,
                            recovery_action=decision.action, discarded_or_rerouted=True,
                        )
                    if decision.action == RecoveryAction.RESUME and last_partial is not None:
                        action = decision.action
                        assistant_prefix = partial_text
                    elif decision.action in (RecoveryAction.RESTART, RecoveryAction.CORRECT):
                        action = decision.action
                        if last_partial is None:
                            self.stats.slot_entry_rebuilds += 1
                        if action == RecoveryAction.CORRECT:
                            self.stats.corrections_triggered += 1
                        req = replace(
                            req,
                            user_prompt=decision.updated_user_prompt or req.user_prompt,
                            system_prompt=decision.updated_system_prompt or req.system_prompt,
                            bound_matter_rev=decision.latest_matter_rev if decision.latest_matter_rev is not None
                            else req.bound_matter_rev,
                            bound_policy_rev=decision.latest_policy_rev if decision.latest_policy_rev is not None
                            else req.bound_policy_rev,
                        )

                if (req.lane == "background" and req.preemptible and respect_priority
                        and self.preempt_mode != "none" and self.capabilities.supports_stream_abort):
                    abort_ev = asyncio.Event()
                    self._active_bg_abort_events[abort_ev] = task, aged

                generation = asyncio.create_task(self.backend.generate(
                    req, submitted_ms=submitted_ms, now_ms_fn=self._now_ms_fn,
                    abort_event=abort_ev, assistant_prefix=assistant_prefix, attempt=preempt_count + 1,
                ))
                try:
                    res = await asyncio.shield(generation)
                except StreamGenerationError as exc:
                    usage = exc.partial_usage
                    raise
                except asyncio.CancelledError:
                    # Let the backend account for work up to socket close (or
                    # request boundary for non-abortable calls) before release.
                    if abort_ev is not None:
                        abort_ev.set()
                    try:
                        usage = (await generation).usage
                    except (PreemptedStreamInterrupt, StreamGenerationError) as intr:
                        usage = intr.partial_usage
                    usage.status = "cancelled"
                    raise
                usage = res.usage
                self.estimator.observe(usage, exec_started_ms=started)
                if assistant_prefix:
                    self.stats.resumes_completed += 1
                    if not usage.cached_tokens:
                        self.stats.cache_miss_fallbacks += 1
                elif preempt_count:
                    self.stats.restarts_completed += 1
                res.was_preempted_and_resumed = bool(assistant_prefix)
                res.preempt_count = preempt_count
                res.recovery_action = action
                res.bound_policy_rev = req.bound_policy_rev
                return res
            except PreemptedStreamInterrupt as intr:
                usage = last_partial = intr.partial_usage
                partial_text = intr.partial_text
                preempt_count += 1
                if preempt_count > self.max_preempt_attempts:
                    self.stats.incomplete_aborts += 1
                    usage.status = "incomplete_aborted"
                    return GenerationResult("", usage, preempt_count=preempt_count, incomplete=True)
            finally:
                if abort_ev is not None:
                    self._active_bg_abort_events.pop(abort_ev)
                self._release(req.lane)
                # Only attempts that actually ran have a new ledger row.
                if usage is not None:
                    usage.slot_released_ms = self._now_ms_fn()
                    usage.exec_started_ms = started
                    usage.recovery_action = action.value
                    self.stats.total_cached_tokens += usage.cached_tokens
                    if assistant_prefix:
                        self.stats.cached_tokens_on_resume += usage.cached_tokens
                    self.store.record_usage(usage)
                    if on_usage:
                        on_usage(usage)

    async def _acquire(self, lane: str, priority_rank: int, slack_ms: int, *, enqueued_ms: int) -> bool:
        ready = asyncio.get_running_loop().create_future()
        task = asyncio.current_task()
        rank = 0 if task in self._boosts else priority_rank
        waiter = _Waiter(rank, slack_ms, lane, enqueued_ms, ready, task, priority_rank)
        self._waiters.append(waiter)
        self._wake_next()
        try:
            return await ready
        except asyncio.CancelledError:
            if ready.cancelled():
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
            else:
                # Cancelled just after the waiter was granted its slot.
                self._release(lane)
            raise

    def _release(self, lane: str) -> None:
        self._active_total -= 1
        if lane == "background":
            self._active_bg -= 1
        self._wake_next()

    def _wake_next(self) -> None:
        if self._active_total >= self.concurrency or not self._waiters:
            return
        now = self._now_ms_fn()

        def aged(w: _Waiter) -> bool:
            return w.lane == "background" and w.rank > 0 and now - w.enqueued_ms >= self.max_bg_wait_ms

        def order(w: _Waiter) -> tuple[int, float]:
            # Stable FIFO among aged jobs, behind critical (rank 0) traffic.
            return (1, -math.inf) if aged(w) else (w.rank, w.slack_ms)

        for waiter in sorted(self._waiters, key=order):
            if self._active_total >= self.concurrency:
                break
            if waiter.ready.done():
                self._waiters.remove(waiter)
                continue
            if waiter.lane == "background":
                if self._active_bg >= self.max_background_slots and waiter.task not in self._boosts:
                    continue
                self._active_bg += 1
            self._waiters.remove(waiter)
            self._active_total += 1
            waiter.ready.set_result(aged(waiter))


from pa.mock_backend import MockLowConcurrencyBackend as MockLowConcurrencyBackend  # noqa: E402
