"""Model-agnostic low-concurrency gateway (concurrency=1 or 2) with mock simulator and OpenAI SSE adapter."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from pa.schema import UsageRecord
from pa.store import SQLiteStore

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_blocks(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def estimate_tokens(text: str) -> int:
    """Deterministic logical token estimator for Chinese+ASCII mixed text when using offline mock backend."""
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


@dataclass(slots=True)
class GenerationResult:
    text: str
    usage: UsageRecord


class ModelBackend(Protocol):
    model_id: str

    async def generate(
        self,
        req: GenerationRequest,
        submitted_ms: int,
        now_ms_fn,
    ) -> GenerationResult: ...


class MockLowConcurrencyBackend:
    """
    Deterministic single/dual-slot inference simulator.
    Models realistic prefill + per-token decode duration so slot contention and TTFT blocking
    are faithfully reproduced offline without requiring GPU weights or API keys.
    """

    def __init__(
        self,
        model_id: str = "mock-qwen3-4b-q4",
        speedup: float = 10.0,
        prefill_tok_per_s: float = 900.0,
        decode_tok_per_s: float = 55.0,
        base_overhead_ms: float = 45.0,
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
    ) -> GenerationResult:
        prompt_tokens = estimate_tokens(req.system_prompt) + estimate_tokens(req.user_prompt) + 8
        reply_text = self._synthesize_response(req)
        completion_tokens = min(req.max_tokens, estimate_tokens(reply_text))

        prefill_ms = self.base_overhead_ms + (prompt_tokens / self.prefill_tok_per_s) * 1000.0
        decode_ms = (max(1, completion_tokens) / self.decode_tok_per_s) * 1000.0

        await asyncio.sleep((prefill_ms / 1000.0) / self.speedup)
        first_token_ms = now_ms_fn()

        await asyncio.sleep((decode_ms / 1000.0) / self.speedup)
        done_ms = now_ms_fn()

        usage = UsageRecord(
            trace_id=req.trace_id,
            request_id=req.request_id,
            attempt=1,
            purpose=req.purpose,
            lane=req.lane,
            model_id=self.model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=0,
            submitted_ms=submitted_ms,
            first_token_ms=max(submitted_ms + 1, first_token_ms),
            done_ms=max(first_token_ms + 1, done_ms),
            status="ok",
        )
        return GenerationResult(text=reply_text, usage=usage)

    @staticmethod
    def _synthesize_response(req: GenerationRequest) -> str:
        u = req.user_prompt
        if req.purpose == "chat_qa":
            # Extract current active matters from injected working-set context
            m_lines = [
                ln.strip()
                for ln in u.splitlines()
                if any(tag in ln for tag in ("meeting:", "incident:", "urgent:", "组会", "一面", "服务器"))
            ]
            if m_lines:
                return "根据当前最新事项状态：" + "；".join(m_lines[:3]) + "。如需查看原始截图或语音证据可随时展开。"
            return "当前未检测到待变更的会议安排，一切按原计划进行。"

        if req.purpose == "digest":
            items = [ln.strip() for ln in u.splitlines() if ln.strip().startswith("- ")]
            return f"【稍后汇总】共整理 {len(items)} 条群消息增量：" + "；".join(items[:4])

        # Signal judgement (direct / window / matter)
        if any(ack in u for ack in ("收到\n", "内容: 收到", "内容: +1", "内容: 好的", "内容: ok", "内容: 明白", "内容: 了解", "内容: \n")):
            return '{"action":"ignore","reason":"静音或群聊附和无实质事项变更"}'
        if any(k in u for k in ("3090", "CUDA", "爆显存", "共享盘")):
            return "【3090服务器紧急告警】共享盘达 99% 且训练进程发生 CUDA out of memory 退出，请立即处理！"
        if any(k in u for k in ("omnidesk-postgres", "Exited (137)", "数据库容器")):
            return "【容器故障告警】OmniDesk postgres 数据库容器异常退出 (code 137)！"
        if "导师" in u or "消融实验" in u:
            return "【导师急事提醒】导师要求 11:00 前发送消融实验对比表。"
        if "顺丰" in u or "冷链" in u or "生鲜" in u:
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


class OpenAICompatibleBackend:
    """
    Standard OpenAI-compatible streaming client for llama.cpp (`llama-server`), PolyStrata, vLLM, or Ollama.
    Measures true SSE first-content-token latency (TTFT) and exact server-reported usage.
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
    ) -> GenerationResult:
        payload: dict = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": req.system_prompt},
                {"role": "user", "content": req.user_prompt},
            ],
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if any(h in self.base_url for h in ("127.0.0.1", "localhost", "10.", "192.168.")):
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        def _stream_call() -> tuple[str, int | None, int, int, int]:
            body = json.dumps(payload).encode("utf-8")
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
            with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
                for raw_line in resp:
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
            text_out = strip_think_blocks("".join(chunks))
            if p_tok == 0:
                p_tok = estimate_tokens(req.system_prompt) + estimate_tokens(req.user_prompt)
            if c_tok == 0:
                c_tok = estimate_tokens(text_out)
            return text_out, first_visible_ns, p_tok, c_tok, cached_tok

        t0_ns = time.monotonic_ns()
        t0_clock_ms = now_ms_fn()
        text_out, first_ns, p_tok, c_tok, cached_tok = await asyncio.to_thread(_stream_call)
        done_ms = now_ms_fn()
        if first_ns is not None:
            first_ms = t0_clock_ms + max(1, int((first_ns - t0_ns) / 1_000_000))
        else:
            first_ms = done_ms

        usage = UsageRecord(
            trace_id=req.trace_id,
            request_id=req.request_id,
            attempt=1,
            purpose=req.purpose,
            lane=req.lane,
            model_id=self.model_id,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cached_tokens=cached_tok,
            submitted_ms=submitted_ms,
            first_token_ms=min(done_ms, max(submitted_ms, first_ms)),
            done_ms=max(submitted_ms + 1, done_ms),
            status="ok",
        )
        return GenerationResult(text=text_out, usage=usage)


class PriorityModelGateway:
    """
    Shared low-concurrency admission controller (concurrency = 1 or 2).
    - Foreground requests (Chat Q&A, live policy parsing, near-deadline urgent matters) always jump ahead
      of queued background requests at the very next slot boundary.
    - When concurrency == 2, background tasks may hold at most 1 slot so 1 slot remains open for Chat.
    """

    def __init__(
        self,
        backend: ModelBackend,
        store: SQLiteStore,
        concurrency: int = 1,
        reserve_foreground_slot: bool = True,
        now_ms_fn=None,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self.backend = backend
        self.store = store
        self.concurrency = concurrency
        if reserve_foreground_slot and concurrency >= 2:
            self.max_background_slots = concurrency - 1
        else:
            self.max_background_slots = concurrency
        self._now_ms_fn = now_ms_fn or (lambda: int(time.monotonic() * 1000))

        self._active_total = 0
        self._active_bg = 0
        self._seq = 0
        self._waiters: list[tuple[int, int, int, asyncio.Future[None], str]] = []
        # tuple: (lane_rank, deadline_slack_ms, seq, future, lane)

    async def execute(
        self,
        req: GenerationRequest,
        priority_rank: int = 1,
        slack_ms: int = 0,
        respect_priority: bool = True,
    ) -> GenerationResult:
        submitted_ms = self._now_ms_fn()
        await self._acquire(req.lane, priority_rank if respect_priority else 1, slack_ms if respect_priority else 0)
        try:
            res = await self.backend.generate(req, submitted_ms=submitted_ms, now_ms_fn=self._now_ms_fn)
            self.store.record_usage(res.usage)
            return res
        finally:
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
