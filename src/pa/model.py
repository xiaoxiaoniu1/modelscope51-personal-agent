"""
Model-agnostic low-concurrency gateway (concurrency=1 or 2) with:
- Online Latency Regression Estimator (`T_est = t0 + beta_in * N_in + beta_out * N_out`) & utilization `rho_t`
- Client-Driven SSE Stream Preemption (`abort_event`) freeing single-slot GPUs in ~10-30ms when Chat arrives
- Prefix-KV-Cache Zero-Waste Continuation (`continue_final_message=True`) resuming interrupted background work
- Guided JSON Schema (`response_format`) support for universal structured matter extraction & policy AST compilation
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

from pa.schema import UsageRecord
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


@dataclass(slots=True)
class GenerationResult:
    text: str
    usage: UsageRecord
    was_preempted_and_resumed: bool = False
    preempt_count: int = 0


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

    async def generate(
        self,
        req: GenerationRequest,
        submitted_ms: int,
        now_ms_fn,
        abort_event: asyncio.Event | None = None,
        assistant_prefix: str = "",
        attempt: int = 1,
    ) -> GenerationResult: ...


class MockLowConcurrencyBackend:
    """
    Deterministic single/dual-slot inference simulator supporting fine-grained token-step preemption,
    Prefix-KV-Cache continuation (`cached_tokens`), and Guided-JSON responses for offline CI testing.
    """

    def __init__(
        self,
        model_id: str = "mock-qwen3-4b-q4",
        speedup: float = 10.0,
        prefill_tok_per_s: float = 950.0,
        decode_tok_per_s: float = 55.0,
        base_overhead_ms: float = 35.0,
    ) -> None:
        self.model_id = model_id
        self.speedup = max(0.1, speedup)
        self.prefill_tok_per_s = prefill_tok_per_s
        self.decode_tok_per_s = decode_tok_per_s
        self.base_overhead_ms = base_overhead_ms

    async def generate(
        self,
        req: GenerationRequest,
        submitted_ms: int,
        now_ms_fn,
        abort_event: asyncio.Event | None = None,
        assistant_prefix: str = "",
        attempt: int = 1,
    ) -> GenerationResult:
        base_prompt_tokens = estimate_tokens(req.system_prompt) + estimate_tokens(req.user_prompt) + 8
        prefix_tokens = estimate_tokens(assistant_prefix) if assistant_prefix else 0
        prompt_tokens = base_prompt_tokens + prefix_tokens
        cached_tokens = (base_prompt_tokens + prefix_tokens - 4) if assistant_prefix else 0

        full_reply = self._synthesize_response(req)
        if assistant_prefix and full_reply.startswith(assistant_prefix):
            remaining_reply = full_reply[len(assistant_prefix) :]
        elif assistant_prefix:
            remaining_reply = full_reply[min(len(full_reply) // 2, len(assistant_prefix)) :]
        else:
            remaining_reply = full_reply

        target_completion_tokens = min(req.max_tokens, max(1, estimate_tokens(remaining_reply)))
        uncached_prompt = max(4, prompt_tokens - cached_tokens)
        prefill_ms = (self.base_overhead_ms * (0.35 if cached_tokens else 1.0)) + (
            uncached_prompt / self.prefill_tok_per_s
        ) * 1000.0

        await asyncio.sleep((prefill_ms / 1000.0) / self.speedup)
        first_token_ms = now_ms_fn()

        # Stream decode in slices of ~8 tokens so foreground preemption interrupts mid-generation realistically!
        slice_size = 6
        generated_toks = 0
        total_chars = max(1, len(remaining_reply))
        while generated_toks < target_completion_tokens:
            step = min(slice_size, target_completion_tokens - generated_toks)
            step_ms = (step / self.decode_tok_per_s) * 1000.0
            await asyncio.sleep((step_ms / 1000.0) / self.speedup)
            generated_toks += step
            if (
                abort_event is not None
                and abort_event.is_set()
                and generated_toks < target_completion_tokens
            ):
                cut_chars = max(4, int(total_chars * (generated_toks / target_completion_tokens)))
                partial_chunk = remaining_reply[:cut_chars]
                now_t = now_ms_fn()
                p_usage = UsageRecord(
                    trace_id=req.trace_id,
                    request_id=req.request_id,
                    attempt=attempt,
                    purpose=req.purpose,
                    lane=req.lane,
                    model_id=self.model_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=generated_toks,
                    cached_tokens=cached_tokens,
                    submitted_ms=submitted_ms,
                    first_token_ms=max(submitted_ms + 1, first_token_ms),
                    done_ms=max(first_token_ms + 1, now_t),
                    status="preempted",
                )
                raise PreemptedStreamInterrupt(
                    partial_text=assistant_prefix + partial_chunk,
                    partial_usage=p_usage,
                )

        done_ms = now_ms_fn()
        usage = UsageRecord(
            trace_id=req.trace_id,
            request_id=req.request_id,
            attempt=attempt,
            purpose=req.purpose,
            lane=req.lane,
            model_id=self.model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=target_completion_tokens,
            cached_tokens=cached_tokens,
            submitted_ms=submitted_ms,
            first_token_ms=max(submitted_ms + 1, first_token_ms),
            done_ms=max(first_token_ms + 1, done_ms),
            status="resumed_ok" if assistant_prefix else "ok",
        )
        return GenerationResult(text=assistant_prefix + remaining_reply, usage=usage)

    @staticmethod
    def _synthesize_response(req: GenerationRequest) -> str:
        u = req.user_prompt
        if req.purpose == "policy_compile":
            ttl = 30
            if "两小时" in u or "2小时" in u or "120分钟" in u:
                ttl = 120
            elif "一小时" in u or "1小时" in u or "60分钟" in u:
                ttl = 60
            elif "40分钟" in u:
                ttl = 40
            topics = [
                kw
                for kw in ("组会", "面试", "一面", "服务器", "3090", "报错", "CI", "GitHub", "航班", "登机口", "导师")
                if kw.lower() in u.lower()
            ]
            route = "ignore" if "忽略" in u else ("silent_record" if "静默" in u else "digest")
            return json.dumps(
                {
                    "ttl_minutes": ttl,
                    "default_route": route,
                    "notify_topics": topics or ["紧急事项"],
                    "allow_critical_override": True,
                },
                ensure_ascii=False,
            )

        if req.purpose == "semantic_extract":
            return MockLowConcurrencyBackend._synthesize_semantic_json(u)

        if req.purpose == "chat_qa":
            m_lines = [
                ln.strip()
                for ln in u.splitlines()
                if any(
                    tag in ln
                    for tag in ("meeting:", "incident:", "urgent:", "ci:", "flight:", "组会", "一面", "服务器", "登机口")
                )
            ]
            if m_lines:
                return "根据当前最新事项状态：" + "；".join(m_lines[:3]) + "。如需查看原始截图或语音证据可随时展开。"
            return "当前未检测到待变更的紧急事项，一切按原计划进行。"

        if req.purpose in ("digest", "long_digest"):
            items = [ln.strip() for ln in u.splitlines() if ln.strip().startswith("- ")]
            base = f"【稍后汇总】共整理 {len(items)} 条延后消息：" + "；".join(items[:5])
            if req.purpose == "long_digest":
                return (
                    base
                    + "。详细归档说明：各会话非紧急讨论、链接海报与日常拼单信息均已按用户免打扰策略折叠归档，"
                    "未占用前台通知通道；如需按原始时间戳展开对应群聊记录与截图证据链，可在审计面板按事项键检索。"
                )
            return base

        # Signal judgement
        if any(
            ack in u
            for ack in ("收到\n", "内容: 收到", "内容: +1", "内容: 好的", "内容: ok", "内容: 明白", "内容: 了解", "内容: \n")
        ):
            return '{"action":"ignore","reason":"静音或群聊附和无实质事项变更"}'
        if "PR #412" in u or "CI" in u or "actions" in u.lower():
            return "【CI故障告警】GitHub PR #412 集成测试流水线失败，请及时检查构建日志。"
        if "登机口" in u or "CA1502" in u:
            gate = "B12" if ("改回" in u or "还是" in u or "恢复" in u or "B12" in u.split("C05")[-1]) else "C05"
            return f"【航班登机口提醒】CA1502 航班最新登机口确认变更为 {gate}。"
        if any(k in u for k in ("3090", "CUDA", "爆显存", "共享盘")):
            return "【3090服务器紧急告警】共享盘达 99% 且训练进程发生 CUDA out of memory 退出，请立即处理！"
        if any(k in u for k in ("omnidesk-postgres", "Exited", "数据库容器", "容器服务告警")):
            return "【容器故障告警】OmniDesk postgres 数据库容器异常退出 (code 137)！"
        if "导师" in u or "消融实验" in u:
            return "【导师急事提醒】导师要求 11:00 前发送消融实验对比表。"
        if "顺丰" in u or "冷链" in u or "生鲜" in u or "升先" in u:
            return "【生鲜快递急取】顺丰冷链已到北邮西门，请在半小时内取件。"
        if "取消" in u:
            return "【紧急提醒】组会已确认取消，改为线上提交周报。"
        if "一面" in u or "实习" in u:
            for t_cand in ("14:30", "两点半", "15:30", "三点半", "16:00", "15:00"):
                if t_cand in u:
                    return f"【实习一面时间提醒】AI Agent 研发实习一面最新时间：{t_cand}。"
        if "302" in u and ("10:00" in u or "十点" in u):
            return "【组会更正提醒】此前 09:30 改期作废，组会恢复为 10:00，地点更新为 302会议室。"
        if "302" in u:
            return "【组会变动提醒】组会时间 10:00，地点更新为 302会议室。"
        if ("还是十点" in u or "10:00" in u) and ("作废" in u or "reverted" in u or "09:30" in u):
            return "【组会时间恢复提醒】此前 09:30 改期已作废，组会恢复为 10:00。"
        if "09:30" in u or "九点半" in u:
            return "【组会改期提醒】组会时间调整为 09:30。"
        return '{"action":"digest","summary":"普通办公消息已记录待汇总"}'

    @staticmethod
    def _synthesize_semantic_json(u: str) -> str:
        sig_part = u.split("【新到达信号", 1)[-1] if "【新到达信号" in u else u
        ops: list[dict[str, str]] = []
        if "PR #412" in sig_part or "412" in sig_part:
            ops.append(
                {
                    "op": "upsert",
                    "matter_key": "ci:pr-412",
                    "title": "GitHub PR #412 CI",
                    "scheduled_time": "",
                    "location": "GitHub Actions",
                    "urgency": "critical",
                    "notify_text": "【CI故障告警】GitHub PR #412 单元测试与构建失败，请及时排查。",
                }
            )
        if "1502" in sig_part or "登机口" in sig_part:
            is_rev = any(k in sig_part for k in ("恢复为B12", "还是B12", "改回B12", "作废"))
            gate = "B12" if is_rev else ("C05" if "C05" in sig_part else "B12")
            ops.append(
                {
                    "op": "revert" if is_rev else "upsert",
                    "matter_key": "flight:ca1502",
                    "title": "CA1502航班登机",
                    "scheduled_time": "",
                    "location": f"登机口{gate}",
                    "urgency": "critical",
                    "notify_text": f"【航班登机口变动】CA1502 航班最新登机口为 {gate}。",
                }
            )
        if not ops:
            ops.append(
                {
                    "op": "noop",
                    "matter_key": "general:chat",
                    "title": "普通消息",
                    "scheduled_time": "",
                    "location": "",
                    "urgency": "low",
                    "notify_text": "",
                }
            )
        return json.dumps({"operations": ops}, ensure_ascii=False)


class OpenAICompatibleBackend:
    """
    Standard OpenAI-compatible streaming client for vLLM, PolyStrata, llama.cpp, or Ollama.
    Supports:
    - Real SSE TTFT measurement & server-reported `cached_tokens` accounting
    - Mid-stream socket close (`abort_event`) for <20ms single-slot GPU preemption
    - `continue_final_message=True` Prefix-KV-Cache continuation from interrupted assistant output
    - Guided JSON Schema (`response_format`) for universal matter extraction & policy AST compilation
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model_id: str = "qwen3-4b",
        api_key: str = "EMPTY",
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key
        self.timeout_s = timeout_s

    async def generate(
        self,
        req: GenerationRequest,
        submitted_ms: int,
        now_ms_fn,
        abort_event: asyncio.Event | None = None,
        assistant_prefix: str = "",
        attempt: int = 1,
    ) -> GenerationResult:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": req.system_prompt},
            {"role": "user", "content": req.user_prompt},
        ]
        rem_tokens = req.max_tokens
        if assistant_prefix:
            messages.append({"role": "assistant", "content": assistant_prefix})
            rem_tokens = max(16, req.max_tokens - estimate_tokens(assistant_prefix))

        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": rem_tokens,
            "temperature": req.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        is_local = any(h in self.base_url for h in ("127.0.0.1", "localhost", "10.", "192.168."))
        if is_local:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            if assistant_prefix:
                payload["continue_final_message"] = True
                payload["add_generation_prompt"] = False

        if req.json_schema is not None and not assistant_prefix:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": req.json_schema,
            }

        def _stream_call() -> tuple[str, int | None, int, int, int, bool]:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            http_req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            chunks: list[str] = []
            first_visible_ns: int | None = None
            p_tok = 0
            c_tok = 0
            cached_tok = 0
            aborted = False
            resp = urllib.request.urlopen(http_req, timeout=self.timeout_s)
            try:
                for raw_line in resp:
                    if abort_event is not None and abort_event.is_set() and chunks:
                        aborted = True
                        resp.close()
                        break
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content") or ""
                        if content:
                            if first_visible_ns is None and content.strip():
                                first_visible_ns = time.monotonic_ns()
                            chunks.append(content)
                    usage_obj = obj.get("usage")
                    if isinstance(usage_obj, dict):
                        p_tok = int(usage_obj.get("prompt_tokens") or p_tok)
                        c_tok = int(usage_obj.get("completion_tokens") or c_tok)
                        details = usage_obj.get("prompt_tokens_details") or {}
                        cached_tok = int(details.get("cached_tokens") or cached_tok)
            finally:
                try:
                    resp.close()
                except Exception:
                    pass

            raw_joined = "".join(chunks)
            if aborted:
                new_text = strip_think_blocks(raw_joined, strip_edges=False).lstrip("\n")
            elif assistant_prefix:
                new_text = strip_think_blocks(raw_joined, strip_edges=False)
            else:
                new_text = strip_think_blocks(raw_joined, strip_edges=True)
            if p_tok == 0:
                p_tok = (
                    estimate_tokens(req.system_prompt)
                    + estimate_tokens(req.user_prompt)
                    + (estimate_tokens(assistant_prefix) if assistant_prefix else 0)
                )
            if c_tok == 0:
                c_tok = estimate_tokens(new_text)
            return new_text, first_visible_ns, p_tok, c_tok, cached_tok, aborted

        t0_ns = time.monotonic_ns()
        t0_clock_ms = now_ms_fn()
        new_text, first_ns, p_tok, c_tok, cached_tok, aborted = await asyncio.to_thread(_stream_call)
        done_ms = now_ms_fn()
        if first_ns is not None:
            first_ms = t0_clock_ms + max(1, int((first_ns - t0_ns) / 1_000_000))
        else:
            first_ms = done_ms

        if aborted:
            combined_text = (assistant_prefix + new_text) if assistant_prefix else new_text
        else:
            combined_text = (assistant_prefix + new_text).strip() if assistant_prefix else new_text
        if aborted:
            p_usage = UsageRecord(
                trace_id=req.trace_id,
                request_id=req.request_id,
                attempt=attempt,
                purpose=req.purpose,
                lane=req.lane,
                model_id=self.model_id,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cached_tokens=cached_tok,
                submitted_ms=submitted_ms,
                first_token_ms=min(done_ms, max(submitted_ms, first_ms)),
                done_ms=max(submitted_ms + 1, done_ms),
                status="preempted",
            )
            raise PreemptedStreamInterrupt(partial_text=combined_text, partial_usage=p_usage)

        usage = UsageRecord(
            trace_id=req.trace_id,
            request_id=req.request_id,
            attempt=attempt,
            purpose=req.purpose,
            lane=req.lane,
            model_id=self.model_id,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cached_tokens=cached_tok,
            submitted_ms=submitted_ms,
            first_token_ms=min(done_ms, max(submitted_ms, first_ms)),
            done_ms=max(submitted_ms + 1, done_ms),
            status="resumed_ok" if assistant_prefix else "ok",
        )
        return GenerationResult(text=combined_text, usage=usage)


@dataclass(slots=True)
class GatewayPreemptionStats:
    preemptions_triggered: int = 0
    resumes_completed: int = 0
    cached_tokens_on_resume: int = 0
    total_cached_tokens: int = 0


class PriorityModelGateway:
    """
    Shared low-concurrency admission & preemption controller (concurrency = 1 or 2).
    - Orders Foreground waiters by Online Least-Slack-Time (`slack = deadline - now - T_est`).
    - Supports three single-slot preemption policies for rigorous ablation:
        * 'none'          : Passive non-preemptive wait at request boundary
        * 'abort_restart' : Preempt active background SSE stream, restart from token 0 later
        * 'prefix_resume' : Preempt active background SSE stream, resume via Prefix KV Cache continuation
    """

    def __init__(
        self,
        backend: ModelBackend,
        store: SQLiteStore,
        concurrency: int = 1,
        reserve_foreground_slot: bool = True,
        preempt_mode: str = "prefix_resume",
        now_ms_fn=None,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if preempt_mode not in ("none", "abort_restart", "prefix_resume"):
            raise ValueError(f"Unsupported preempt_mode: {preempt_mode}")
        self.backend = backend
        self.store = store
        self.concurrency = concurrency
        self.preempt_mode = preempt_mode
        if reserve_foreground_slot and concurrency >= 2:
            self.max_background_slots = concurrency - 1
        else:
            self.max_background_slots = concurrency
        self._now_ms_fn = now_ms_fn or (lambda: int(time.monotonic() * 1000))

        self.estimator = OnlineLatencyEstimator()
        self.stats = GatewayPreemptionStats()

        self._active_total = 0
        self._active_bg = 0
        self._active_bg_abort_events: dict[str, asyncio.Event] = {}
        self._seq = 0
        self._waiters: list[tuple[int, int, int, asyncio.Future[None], str]] = []

    def current_utilization(self) -> float:
        queued_bg = sum(1 for _, _, _, fut, ln in self._waiters if not fut.done() and ln == "background")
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
    ) -> GenerationResult:
        est_in = estimate_tokens(req.system_prompt) + estimate_tokens(req.user_prompt)
        est_dur = self.estimator.predict_ms(est_in, min(req.max_tokens, 64))
        now_0 = self._now_ms_fn()
        computed_slack = (deadline_ms - now_0 - est_dur) if deadline_ms is not None else (slack_ms - est_dur)

        attempt = 1
        assistant_prefix = ""
        preempt_count = 0
        first_submitted_ms = now_0

        while True:
            submitted_ms = first_submitted_ms if attempt == 1 else self._now_ms_fn()
            # Trigger mid-stream background preemption if foreground arrives while single slot is busy with bg!
            if (
                respect_priority
                and req.lane == "foreground"
                and self._active_total >= self.concurrency
                and self._active_bg > 0
                and self.preempt_mode != "none"
            ):
                for ev in self._active_bg_abort_events.values():
                    if not ev.is_set():
                        ev.set()
                        self.stats.preemptions_triggered += 1
                        break

            await self._acquire(
                req.lane,
                priority_rank if respect_priority else 1,
                computed_slack if respect_priority else 0,
            )
            exec_started_ms = self._now_ms_fn()
            abort_ev: asyncio.Event | None = None
            if req.lane == "background" and req.preemptible and respect_priority and self.preempt_mode != "none":
                abort_ev = asyncio.Event()
                self._active_bg_abort_events[req.request_id] = abort_ev

            try:
                res = await self.backend.generate(
                    req,
                    submitted_ms=submitted_ms,
                    now_ms_fn=self._now_ms_fn,
                    abort_event=abort_ev,
                    assistant_prefix=assistant_prefix,
                    attempt=attempt,
                )
                self.store.record_usage(res.usage)
                self.estimator.observe(res.usage, exec_started_ms=exec_started_ms)
                self.stats.total_cached_tokens += res.usage.cached_tokens
                if preempt_count > 0:
                    self.stats.resumes_completed += 1
                    self.stats.cached_tokens_on_resume += res.usage.cached_tokens
                    res.was_preempted_and_resumed = True
                    res.preempt_count = preempt_count
                return res
            except PreemptedStreamInterrupt as intr:
                self.store.record_usage(intr.partial_usage)
                self.stats.total_cached_tokens += intr.partial_usage.cached_tokens
                preempt_count += 1
                attempt += 1
                if self.preempt_mode == "prefix_resume":
                    assistant_prefix = intr.partial_text
                else:
                    assistant_prefix = ""
                if attempt > 4:
                    # Safety cap: return partial result if preempted repeatedly
                    return GenerationResult(
                        text=intr.partial_text,
                        usage=intr.partial_usage,
                        was_preempted_and_resumed=True,
                        preempt_count=preempt_count,
                    )
            finally:
                self._active_bg_abort_events.pop(req.request_id, None)
                self._release(req.lane)

    async def _acquire(self, lane: str, priority_rank: int, slack_ms: int) -> None:
        if self._can_dispatch(lane) and not self._has_higher_waiter(lane, priority_rank, slack_ms):
            self._active_total += 1
            if lane == "background":
                self._active_bg += 1
            return

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        self._waiters.append((priority_rank, slack_ms, self._seq, fut, lane))
        self._waiters.sort(key=lambda item: (item[0], item[1], item[2]))
        await fut

    def _can_dispatch(self, lane: str) -> bool:
        if self._active_total >= self.concurrency:
            return False
        if lane == "background" and self._active_bg >= self.max_background_slots:
            return False
        return True

    def _has_higher_waiter(self, lane: str, priority_rank: int, slack_ms: int) -> bool:
        for w_rank, w_slack, _, fut, _ in self._waiters:
            if not fut.done() and (w_rank, w_slack) < (priority_rank, slack_ms):
                return True
        if lane == "background":
            return any(not fut.done() and w_lane == "foreground" for _, _, _, fut, w_lane in self._waiters)
        return False

    def _release(self, lane: str) -> None:
        self._active_total -= 1
        if lane == "background":
            self._active_bg -= 1
        self._wake_next()

    def _wake_next(self) -> None:
        i = 0
        while i < len(self._waiters):
            _, _, _, fut, w_lane = self._waiters[i]
            if fut.done():
                self._waiters.pop(i)
                continue
            if self._can_dispatch(w_lane):
                self._waiters.pop(i)
                self._active_total += 1
                if w_lane == "background":
                    self._active_bg += 1
                fut.set_result(None)
                continue
            i += 1
