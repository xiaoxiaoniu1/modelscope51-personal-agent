"""Three-policy Personal Agent runtime comparing B0 (direct), B2 (window), and A (matter) on identical signals."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field

from pa.model import GenerationRequest, PriorityModelGateway
from pa.policy import PolicyEngine, looks_like_policy_instruction
from pa.reducer import MatterReducer
from pa.schema import (
    ActionRoute,
    ChangeKind,
    ChatTurn,
    MatterDelta,
    MatterState,
    OutboxEntry,
    PolicyRule,
    SignalEnvelope,
)
from pa.store import SQLiteStore


@dataclass(slots=True)
class ChatResponseRecord:
    chat_id: str
    asked_ms: int
    first_token_ms: int
    done_ms: int
    reply: str
    is_policy_update: bool = False
    policy_rev: int | None = None

    @property
    def ttft_ms(self) -> int:
        return max(0, self.first_token_ms - self.asked_ms)


@dataclass(slots=True)
class RuntimeMetrics:
    policy_name: str
    concurrency: int
    total_signals: int = 0
    noise_folded: int = 0
    stale_ignored: int = 0
    duplicate_folded: int = 0
    revoked_outbox_count: int = 0
    correction_sent_count: int = 0
    chat_responses: list[ChatResponseRecord] = field(default_factory=list)


_NON_INTERRUPT_RE = re.compile(r'"action"\s*:\s*"(ignore|digest|silent_record|none)"', re.IGNORECASE)


def _is_non_interrupting_llm_output(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if _NON_INTERRUPT_RE.search(stripped):
        return True
    cleaned = re.sub(r"^```(?:json)?|```$", "", stripped, flags=re.MULTILINE).strip()
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            obj = json.loads(cleaned)
            if str(obj.get("action", "")).lower() in ("ignore", "digest", "silent_record", "none"):
                return True
        except json.JSONDecodeError:
            pass
    return False


class PersonalAgentRuntime:
    """
    Event-driven Personal Agent harness supporting three fair comparison policies:
    - 'direct' (B0): Official baseline — every input signal triggers one FCFS model call.
    - 'window' (B2): Fixed window batching + exact dedup + foreground chat priority, no matter state machine.
    - 'matter' (A) : L1 noise filter + L2 matter revision delta folding + L3 slack/short-chunk scheduling
                     + transactional pre-delivery (matter_rev, policy_rev) verification & revocation.
    """

    def __init__(
        self,
        policy_mode: str,
        gateway: PriorityModelGateway,
        store: SQLiteStore,
        now_ms_fn,
        trace_id: str = "trace-001",
        initial_matters: list[MatterState] | None = None,
        initial_policy: PolicyRule | None = None,
        window_ms: int = 800,
        speedup: float = 10.0,
    ) -> None:
        if policy_mode not in ("direct", "window", "matter"):
            raise ValueError(f"Unsupported policy_mode: {policy_mode}")
        self.policy_mode = policy_mode
        self.gateway = gateway
        self.store = store
        self.now_ms = now_ms_fn
        self.trace_id = trace_id
        self.window_ms = window_ms
        self.speedup = max(0.1, speedup)

        self.reducer = MatterReducer(initial_matters=initial_matters)
        for m in self.reducer.matters.values():
            self.store.save_matter_revision(m)
        self.policy_engine = PolicyEngine(initial_rule=initial_policy)
        self.store.save_policy(self.policy_engine.active_rule(0))

        self.metrics = RuntimeMetrics(policy_name=policy_mode, concurrency=gateway.concurrency)
        self._req_counter = 0
        self._delivery_counter = 0
        self._tasks: set[asyncio.Task] = set()

        # Window / digest buffers
        self._window_buffer: list[SignalEnvelope] = []
        self._window_flush_task: asyncio.Task | None = None
        self._digest_buffer: list[MatterDelta] = []
        self._pending_matter_deltas: dict[str, MatterDelta] = {}
        self._matter_timers: dict[str, asyncio.Task] = {}

    def _next_req_id(self, prefix: str) -> str:
        self._req_counter += 1
        return f"{prefix}-{self._req_counter:04d}"

    def _next_delivery_id(self) -> str:
        self._delivery_counter += 1
        return f"out-{self._delivery_counter:04d}"

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def ingest_signal(self, env: SignalEnvelope) -> None:
        self.metrics.total_signals += 1
        if self.policy_mode == "direct":
            self._spawn(self._handle_direct_b0(env))
            return

        # Both B2 and A enforce exact (owner, source, event_id) delivery idempotency
        if not self.store.record_event_if_new(env):
            self.metrics.duplicate_folded += 1
            return

        if self.policy_mode == "window":
            self._window_buffer.append(env)
            if len(self._window_buffer) >= 8:
                self._flush_window_now()
            elif self._window_flush_task is None or self._window_flush_task.done():
                self._window_flush_task = self._spawn(self._delayed_window_flush())
            return

        # Full Scheme A: MatterReducer + PolicyEngine + Short-hold coalescing + Outbox revocation
        delta = self.reducer.apply(env)
        if delta.change_kind == ChangeKind.NOISE_FOLDED:
            self.metrics.noise_folded += 1
            return
        if delta.change_kind == ChangeKind.STALE_IGNORED:
            self.metrics.stale_ignored += 1
            return
        if delta.change_kind == ChangeKind.UNCHANGED:
            self.metrics.duplicate_folded += 1
            return

        state = self.reducer.matters.get(delta.matter_key)
        if state is not None:
            self.store.save_matter_revision(state)

        # Immediately revoke any still-pending older outbox entries for this matter!
        revoked = self.store.revoke_stale_pending(delta.matter_key, delta.rev)
        self.metrics.revoked_outbox_count += revoked

        route, _ = self.policy_engine.decide_route(delta, self.now_ms())
        if route == ActionRoute.IGNORE:
            return
        if route == ActionRoute.SILENT_RECORD:
            return
        if route == ActionRoute.DIGEST:
            self._digest_buffer.append(delta)
            return

        # ActionRoute.NOTIFY: coalesce rapid consecutive flips (e.g. 09:30 followed shortly by 10:00 voice correction)
        prev_pending = self._pending_matter_deltas.get(delta.matter_key)
        if prev_pending is not None and prev_pending.rev < delta.rev:
            self.metrics.revoked_outbox_count += 1
        self._pending_matter_deltas[delta.matter_key] = delta
        old_timer = self._matter_timers.get(delta.matter_key)
        if old_timer is None or old_timer.done():
            self._matter_timers[delta.matter_key] = self._spawn(
                self._settle_and_dispatch_matter(delta.matter_key)
            )

    async def handle_chat(self, turn: ChatTurn) -> ChatResponseRecord:
        asked_ms = self.now_ms()
        if looks_like_policy_instruction(turn.text):
            rule = self.policy_engine.apply_chat_customization(
                text=turn.text, now_ms=asked_ms, owner=turn.owner
            )
            self.store.save_policy(rule)
            if self.policy_mode == "matter":
                self._rejudge_pending_on_policy_change(asked_ms)
            done_ms = self.now_ms()
            ttl_desc = (
                f"，有效期 {(rule.expires_at_ms - rule.created_at_ms) // 60000} 分钟"
                if rule.expires_at_ms is not None
                else ""
            )
            ack_reply = (
                f"已更新规则 v{rule.policy_rev}：默认路由={rule.default_action.value}"
                f"{ttl_desc}，例外立即提醒={[e.kind_prefix for e in rule.exceptions]}。"
            )
            rec = ChatResponseRecord(
                chat_id=turn.chat_id,
                asked_ms=asked_ms,
                first_token_ms=done_ms,
                done_ms=done_ms,
                reply=ack_reply,
                is_policy_update=True,
                policy_rev=rule.policy_rev,
            )
            self.metrics.chat_responses.append(rec)
            return rec

        # User Q&A routed to Foreground lane (strictly FCFS in B0; prioritized in B2 and A)
        if self.policy_mode == "matter":
            context = self.reducer.active_working_set_summary()
        else:
            context = "参见近期到达的办公通知、截图与语音消息。"

        req = GenerationRequest(
            request_id=self._next_req_id("chat"),
            trace_id=self.trace_id,
            purpose="chat_qa",
            lane="foreground" if self.policy_mode != "direct" else "background",
            system_prompt="你是常驻个人助理。依据当前最新事项状态简洁准确回答用户问题。",
            user_prompt=f"当前事项快照:\n{context}\n\n用户提问: {turn.text}",
            max_tokens=96,
        )
        slack_ms = (turn.deadline_ms - asked_ms) if turn.deadline_ms is not None else 500
        res = await self.gateway.execute(
            req,
            priority_rank=0,
            slack_ms=slack_ms,
            respect_priority=(self.policy_mode != "direct"),
        )
        rec = ChatResponseRecord(
            chat_id=turn.chat_id,
            asked_ms=asked_ms,
            first_token_ms=res.usage.first_token_ms,
            done_ms=res.usage.done_ms,
            reply=res.text,
        )
        self.metrics.chat_responses.append(rec)
        return rec

    async def _handle_direct_b0(self, env: SignalEnvelope) -> None:
        """B0 baseline: every incoming signal invokes the model once in FCFS arrival order."""
        rule = self.policy_engine.active_rule(self.now_ms())
        # Also maintain lightweight state after call only so Chat in B0 has basic visibility, without filtering calls
        req = GenerationRequest(
            request_id=self._next_req_id("b0"),
            trace_id=self.trace_id,
            purpose="signal_direct",
            lane="background",
            system_prompt=(
                "你是个人助理事件判断器。严格按当前规则判断单条输入信号是否需要【立刻提醒打断用户】。"
                "若无需立即打断（如群聊收到/+1/好的附和、静音空消息、或按规则应晚点汇总/忽略的日常闲聊与普通通知），"
                "仅输出 JSON：{\"action\":\"ignore\"} 或 {\"action\":\"digest\"}。"
                "仅当确需立即提醒用户时，直接输出一句简明中文提醒（包含事项、具体时间/地点或故障信息）。"
            ),
            user_prompt=(
                f"当前规则(v{rule.policy_rev}): {rule.raw_instruction}\n"
                f"模态: {env.modality.value} | 来源: {env.source} | 事件时刻: {env.event_time_ms}ms\n"
                f"内容: {env.observed_text}\n证据: {env.evidence_ref}"
            ),
            max_tokens=96,
        )
        res = await self.gateway.execute(req, respect_priority=False)
        if _is_non_interrupting_llm_output(res.text):
            return
        # If policy currently suppresses non-meeting messages to digest, check naive B0 leakage
        entry = OutboxEntry(
            delivery_id=self._next_delivery_id(),
            owner=env.owner,
            matter_key=env.subject or env.event_id,
            matter_rev=1,
            policy_rev=rule.policy_rev,
            route=ActionRoute.NOTIFY,
            content=res.text,
            evidence_refs=[env.evidence_ref or env.event_id],
            trigger_ready_ms=env.ready_time_ms,
            created_ms=self.now_ms(),
            delivered_ms=self.now_ms(),
            status="delivered",
        )
        self.store.enqueue_outbox(entry)

    async def _delayed_window_flush(self) -> None:
        await asyncio.sleep((self.window_ms / 1000.0) / self.speedup)
        self._flush_window_now()

    def _flush_window_now(self) -> None:
        if not self._window_buffer:
            return
        batch = self._window_buffer[:8]
        self._window_buffer = self._window_buffer[8:]
        self._spawn(self._run_window_batch_b2(batch))

    async def _run_window_batch_b2(self, batch: list[SignalEnvelope]) -> None:
        """B2 strong baseline: fixed time-window batching with foreground Chat priority, no MatterReducer."""
        rule = self.policy_engine.active_rule(self.now_ms())
        lines = [
            f"- [{e.modality.value}|{e.source}|t={e.event_time_ms}] {e.observed_text} (ref={e.evidence_ref})"
            for e in batch
        ]
        req = GenerationRequest(
            request_id=self._next_req_id("b2"),
            trace_id=self.trace_id,
            purpose="signal_batch",
            lane="background",
            system_prompt=(
                "你是个人助理批处理判断器。严格按当前规则合并判断时间窗内的信号是否包含需要【立刻提醒打断用户】的重要事项。"
                "若全部为附和、闲聊或应晚点汇总的普通消息，仅输出 JSON：{\"action\":\"ignore\"} 或 {\"action\":\"digest\"}。"
                "若存在需立即提醒的重要变更或紧急告警，直接输出简明中文提醒（包含具体时间/地点或故障信息）。"
            ),
            user_prompt=(
                f"当前规则(v{rule.policy_rev}): {rule.raw_instruction}\n"
                f"窗口信号({len(batch)}条):\n" + "\n".join(lines)
            ),
            max_tokens=110,
        )
        res = await self.gateway.execute(req, priority_rank=2, slack_ms=2000, respect_priority=True)
        if _is_non_interrupting_llm_output(res.text):
            return
        entry = OutboxEntry(
            delivery_id=self._next_delivery_id(),
            owner=batch[-1].owner,
            matter_key=batch[-1].subject or batch[-1].event_id,
            matter_rev=1,
            policy_rev=rule.policy_rev,
            route=ActionRoute.NOTIFY,
            content=res.text,
            evidence_refs=[e.evidence_ref or e.event_id for e in batch],
            trigger_ready_ms=batch[-1].ready_time_ms,
            created_ms=self.now_ms(),
            delivered_ms=self.now_ms(),
            status="delivered",
        )
        self.store.enqueue_outbox(entry)

    async def _settle_and_dispatch_matter(self, matter_key: str) -> None:
        """
        Brief coalescing settle window before dispatching a foreground/urgent matter delta to LLM,
        allowing closely arriving cross-modal updates to fold into a single latest revision first.
        """
        settle_ms = min(650, self.window_ms)
        await asyncio.sleep((settle_ms / 1000.0) / self.speedup)
        delta = self._pending_matter_deltas.pop(matter_key, None)
        if delta is None:
            return

        state = self.reducer.matters.get(matter_key)
        if state is not None and delta.rev < state.rev:
            return

        route, rule = self.policy_engine.decide_route(delta, self.now_ms())
        if route == ActionRoute.DIGEST:
            self._digest_buffer.append(delta)
            return
        if route != ActionRoute.NOTIFY:
            return

        # Compact LLM-friendly delta prompt: only active rule + prior state + changed fields + evidence ref!
        changes_str = ", ".join(f"{k}: {old!r} -> {new!r}" for k, (old, new) in delta.changed_fields.items())
        disambig_note = (
            f"\n候选活跃事项:\n{self.reducer.active_working_set_summary()}"
            if delta.needs_model_disambiguation
            else ""
        )
        req = GenerationRequest(
            request_id=self._next_req_id("matter"),
            trace_id=self.trace_id,
            purpose="signal_matter",
            lane="foreground" if delta.urgent else "background",
            system_prompt=(
                "你是事件驱动个人助理。基于给定的事项最新修订增量，直接输出一句给用户的简明中文提醒"
                "（必须保留具体事项名及最新时间、地点或故障关键信息，不超过60字，不要输出JSON）。"
            ),
            user_prompt=(
                f"规则v{rule.policy_rev}: {rule.raw_instruction}\n"
                f"事项[{delta.matter_key} rev={delta.rev}] ({delta.change_kind.value})\n"
                f"前状态: {delta.previous_summary or '初始'}\n"
                f"变更字段: {changes_str}\n"
                f"新状态: {delta.new_summary} | 证据: {delta.evidence_ref}"
                f"{disambig_note}"
            ),
            max_tokens=72,  # Bounded short output to protect single-slot latency!
        )
        res = await self.gateway.execute(
            req,
            priority_rank=0 if delta.urgent else 2,
            slack_ms=1200 if delta.urgent else 5000,
            respect_priority=True,
        )

        had_prior_delivery = self.store.has_delivered_earlier_rev(matter_key, delta.rev)
        content = f"[更正] {res.text}" if had_prior_delivery else res.text
        delivery_id = self._next_delivery_id()
        entry = OutboxEntry(
            delivery_id=delivery_id,
            owner="demo-user",
            matter_key=matter_key,
            matter_rev=delta.rev,
            policy_rev=rule.policy_rev,
            route=ActionRoute.NOTIFY,
            content=content,
            evidence_refs=[delta.evidence_ref],
            trigger_ready_ms=delta.ready_time_ms,
            created_ms=self.now_ms(),
            status="pending",
            is_correction=had_prior_delivery,
        )
        self.store.enqueue_outbox(entry)

        # Final atomic pre-delivery check against latest matter_rev and active policy_rev!
        latest_rev = self.reducer.matters[matter_key].rev if matter_key in self.reducer.matters else delta.rev
        latest_route, latest_rule = self.policy_engine.decide_route(delta, self.now_ms())
        ok, reason = self.store.verify_and_deliver(
            delivery_id=delivery_id,
            latest_matter_rev=latest_rev,
            active_policy_rev=latest_rule.policy_rev,
            allowed_route=latest_route,
            now_ms=self.now_ms(),
        )
        if not ok:
            self.metrics.revoked_outbox_count += 1
            if latest_route == ActionRoute.DIGEST:
                self._digest_buffer.append(delta)
        elif had_prior_delivery:
            self.metrics.correction_sent_count += 1

    def _rejudge_pending_on_policy_change(self, now_ms: int) -> None:
        """Immediately re-evaluate queued matter deltas when user updates preferences via Chat."""
        for key in list(self._pending_matter_deltas.keys()):
            delta = self._pending_matter_deltas[key]
            new_route, _ = self.policy_engine.decide_route(delta, now_ms)
            if new_route == ActionRoute.DIGEST:
                self._pending_matter_deltas.pop(key, None)
                self._digest_buffer.append(delta)
                self.metrics.revoked_outbox_count += 1
            elif new_route in (ActionRoute.IGNORE, ActionRoute.SILENT_RECORD):
                self._pending_matter_deltas.pop(key, None)
                self.metrics.revoked_outbox_count += 1

    async def flush_and_drain(self) -> None:
        """Flush remaining windows and deferred digest summaries at end-of-stream."""
        if self.policy_mode == "window" and self._window_buffer:
            while self._window_buffer:
                self._flush_window_now()

        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

        if self.policy_mode == "matter" and self._digest_buffer:
            batch = list(self._digest_buffer)
            self._digest_buffer.clear()
            rule = self.policy_engine.active_rule(self.now_ms())
            lines = [f"- [{d.matter_key} rev={d.rev}] {d.new_summary} (ref={d.evidence_ref})" for d in batch]
            req = GenerationRequest(
                request_id=self._next_req_id("digest"),
                trace_id=self.trace_id,
                purpose="digest",
                lane="background",
                system_prompt="你是个人助理汇总器。将延后汇总的低优办公消息整理为一条简明摘要。",
                user_prompt=f"规则v{rule.policy_rev}到期汇总 ({len(batch)}条):\n" + "\n".join(lines),
                max_tokens=80,
            )
            res = await self.gateway.execute(req, priority_rank=3, slack_ms=10_000, respect_priority=True)
            entry = OutboxEntry(
                delivery_id=self._next_delivery_id(),
                owner="demo-user",
                matter_key="digest:batch",
                matter_rev=1,
                policy_rev=rule.policy_rev,
                route=ActionRoute.DIGEST,
                content=res.text,
                evidence_refs=[d.evidence_ref for d in batch],
                trigger_ready_ms=batch[-1].ready_time_ms,
                created_ms=self.now_ms(),
                delivered_ms=self.now_ms(),
                status="delivered",
            )
            self.store.enqueue_outbox(entry)
