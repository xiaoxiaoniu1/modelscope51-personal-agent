"""
Personal Agent Runtime integrating:
1. Split-Conformal Risk-Controlled Adaptive Wake Gate (`ConformalWakeGate`)
2. MVCC Matter State Machine + Guided-JSON Universal Semantic Matter Graph (`semantic.py`)
3. Cache-Aware Single-Slot SSE Stream Preemption & Prefix-KV-Cache Resume (`PriorityModelGateway`)
4. Conversational Policy AST Compilation & Transactional SQLite Outbox `(matter_rev, policy_rev)` verification
"""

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
from pa.semantic import compile_policy_ast_via_llm, extract_universal_matter_ops
from pa.store import SQLiteStore
from pa.wake_gate import ConformalWakeGate, WakeAction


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
    conformal_gated: int = 0
    load_deferred_count: int = 0
    stale_ignored: int = 0
    duplicate_folded: int = 0
    revoked_outbox_count: int = 0
    correction_sent_count: int = 0
    semantic_graph_calls: int = 0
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
    Event-driven Personal Agent harness supporting fair comparison policies:
    - 'direct' (B0): Official baseline — every input signal triggers one FCFS model call.
    - 'window' (B2): Fixed window batching + exact dedup + foreground chat priority, no matter graph.
    - 'matter' (A) : Conformal Wake Gate + Universal MVCC Matter Graph + Cache-Aware Preemptive Scheduling
                     + Transactional pre-delivery (matter_rev, policy_rev) Outbox verification.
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
        semantic_mode: str = "hybrid",  # hybrid | llm | rule
        use_llm_policy_compiler: bool = False,
        conformal_alpha: float = 0.03,
    ) -> None:
        if policy_mode not in ("direct", "window", "matter"):
            raise ValueError(f"Unsupported policy_mode: {policy_mode}")
        if semantic_mode not in ("hybrid", "llm", "rule"):
            raise ValueError(f"Unsupported semantic_mode: {semantic_mode}")
        self.policy_mode = policy_mode
        self.gateway = gateway
        self.store = store
        self.now_ms = now_ms_fn
        self.trace_id = trace_id
        self.window_ms = window_ms
        self.speedup = max(0.1, speedup)
        self.semantic_mode = semantic_mode
        self.use_llm_policy_compiler = use_llm_policy_compiler

        self.reducer = MatterReducer(initial_matters=initial_matters)
        for m in self.reducer.matters.values():
            self.store.save_matter_revision(m)
        self.policy_engine = PolicyEngine(initial_rule=initial_policy)
        self.store.save_policy(self.policy_engine.active_rule(0))
        self.wake_gate = ConformalWakeGate(alpha=conformal_alpha)

        self.metrics = RuntimeMetrics(policy_name=policy_mode, concurrency=gateway.concurrency)
        self._req_counter = 0
        self._delivery_counter = 0
        self._tasks: set[asyncio.Task] = set()

        self._window_buffer: list[SignalEnvelope] = []
        self._window_flush_task: asyncio.Task | None = None
        self._digest_buffer: list[MatterDelta] = []
        self._pending_matter_deltas: dict[str, MatterDelta] = {}
        self._matter_timers: dict[str, asyncio.Task] = {}

        # Micro-batch buffer for Guided-JSON Universal Semantic Matter extraction on unseen domains
        self._semantic_buffer: list[SignalEnvelope] = []
        self._semantic_timer: asyncio.Task | None = None
        self._policy_compile_in_flight = 0
        self._urgent_semantic_in_flight = 0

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

        # ---------------------------------------------------------------------
        # Full Scheme A:
        # 1) Physical frame-hash dedup + Conformal Risk-Controlled Wake Gate
        # ---------------------------------------------------------------------
        if env.frame_hash:
            prev_h = self.reducer._last_frame_hash_by_source.get(env.source)
            if prev_h == env.frame_hash:
                self.metrics.noise_folded += 1
                return

        rho_now = self.gateway.current_utilization()
        gate_decision = self.wake_gate.decide(
            env, active_matters=self.reducer.matters, utilization_rho=rho_now
        )
        if gate_decision.action == WakeAction.DROP_NOISE:
            self.metrics.noise_folded += 1
            self.metrics.conformal_gated += 1
            if self.reducer._last_active_meeting_key and env.observed_text.strip():
                m_obj = self.reducer.matters.get(self.reducer._last_active_meeting_key)
                if m_obj is not None:
                    m_obj.ack_count += 1
            return

        if gate_decision.action == WakeAction.DEFER_DIGEST:
            self.metrics.load_deferred_count += 1
            delta = self.reducer.apply(env)
            if delta.change_kind not in (ChangeKind.NOISE_FOLDED, ChangeKind.UNCHANGED, ChangeKind.STALE_IGNORED):
                self._digest_buffer.append(delta)
            return

        # ---------------------------------------------------------------------
        # 2) Pure Guided-JSON LLM mode OR Hybrid (Fast structured + Universal LLM fallback for unseen domains)
        # ---------------------------------------------------------------------
        if self.semantic_mode == "llm":
            self._enqueue_semantic_microbatch(env)
            return

        if self.semantic_mode == "hybrid":
            resolved_key, _, _ = self.reducer.resolve_matter(env)
            rule_now = self.policy_engine.active_rule(self.now_ms())
            matches_focus = any(
                kw.lower() in env.observed_text.lower() for kw in rule_now.focus_keywords
            )
            if rule_now.default_action != ActionRoute.NOTIFY and rule_now.focus_keywords:
                has_strong_semantic_cue = (
                    matches_focus
                    or env.urgent_hint
                    or gate_decision.features.polarity_shift > 0
                )
            else:
                has_strong_semantic_cue = (
                    env.urgent_hint
                    or gate_decision.features.polarity_shift > 0
                    or gate_decision.features.alert_severity >= 0.45
                    or gate_decision.features.active_graph_overlap >= 0.25
                )
            if resolved_key.startswith("thread:") and has_strong_semantic_cue:
                self._enqueue_semantic_microbatch(env)
                return

        delta = self.reducer.apply(env)
        await self._route_and_schedule_delta(delta)

    def _enqueue_semantic_microbatch(self, env: SignalEnvelope) -> None:
        if env.frame_hash:
            self.reducer._last_frame_hash_by_source[env.source] = env.frame_hash
        self._semantic_buffer.append(env)
        if len(self._semantic_buffer) >= 5:
            batch = list(self._semantic_buffer)
            self._semantic_buffer.clear()
            self._spawn(self._run_semantic_microbatch(batch))
        elif self._semantic_timer is None or self._semantic_timer.done():
            self._semantic_timer = self._spawn(self._delayed_semantic_flush())

    async def _delayed_semantic_flush(self) -> None:
        # Adaptive micro-batch window: slightly longer when slot utilization is elevated
        rho = self.gateway.current_utilization()
        adaptive_ms = min(900, int(480 * (1.0 + 0.5 * max(0.0, rho - 0.5))))
        await asyncio.sleep((adaptive_ms / 1000.0) / self.speedup)
        if not self._semantic_buffer:
            return
        batch = list(self._semantic_buffer)
        self._semantic_buffer.clear()
        await self._run_semantic_microbatch(batch)

    async def _run_semantic_microbatch(self, batch: list[SignalEnvelope]) -> None:
        self.metrics.semantic_graph_calls += 1
        is_urgent_batch = any(e.urgent_hint for e in batch)
        if is_urgent_batch:
            self._urgent_semantic_in_flight += 1
        try:
            rule = self.policy_engine.active_rule(self.now_ms())
            extracted = await extract_universal_matter_ops(
                gateway=self.gateway,
                trace_id=self.trace_id,
                req_id=self._next_req_id("sem"),
                batch=batch,
                matters=self.reducer.matters,
                active_rule=rule,
            )
        finally:
            if is_urgent_batch:
                self._urgent_semantic_in_flight -= 1
        # Fold intermediate intra-batch revisions of the same matter_key so only net state is emitted
        net_by_key: dict[str, tuple[MatterDelta, str]] = {}
        ordered_non_dup: list[tuple[MatterDelta, str]] = []
        for delta, draft_text in extracted:
            if delta.change_kind in (ChangeKind.STALE_IGNORED, ChangeKind.UNCHANGED):
                ordered_non_dup.append((delta, draft_text))
                continue
            if delta.matter_key in net_by_key:
                self.metrics.revoked_outbox_count += 1
            net_by_key[delta.matter_key] = (delta, draft_text)

        final_items = ordered_non_dup + list(net_by_key.values())
        for delta, draft_text in final_items:
            if delta.change_kind == ChangeKind.STALE_IGNORED:
                self.metrics.stale_ignored += 1
                continue
            if delta.change_kind == ChangeKind.UNCHANGED:
                self.metrics.duplicate_folded += 1
                continue
            state = self.reducer.matters.get(delta.matter_key)
            if state is not None:
                self.store.save_matter_revision(state)
            revoked = self.store.revoke_stale_pending(delta.matter_key, delta.rev)
            self.metrics.revoked_outbox_count += revoked

            route, latest_rule = self.policy_engine.decide_route(delta, self.now_ms())
            if route == ActionRoute.DIGEST:
                self._digest_buffer.append(delta)
                continue
            if route != ActionRoute.NOTIFY:
                continue

            # Single-pass Guided-JSON already generated `draft_text` -> verify Outbox atomically & publish!
            had_prior = self.store.has_delivered_earlier_rev(delta.matter_key, delta.rev)
            content = f"[更正] {draft_text}" if had_prior else draft_text
            delivery_id = self._next_delivery_id()
            entry = OutboxEntry(
                delivery_id=delivery_id,
                owner="demo-user",
                matter_key=delta.matter_key,
                matter_rev=delta.rev,
                policy_rev=latest_rule.policy_rev,
                route=ActionRoute.NOTIFY,
                content=content,
                evidence_refs=[delta.evidence_ref],
                trigger_ready_ms=delta.ready_time_ms,
                created_ms=self.now_ms(),
                status="pending",
                is_correction=had_prior,
            )
            self.store.enqueue_outbox(entry)
            latest_rev = self.reducer.matters[delta.matter_key].rev
            ok, _ = self.store.verify_and_deliver(
                delivery_id=delivery_id,
                latest_matter_rev=latest_rev,
                active_policy_rev=latest_rule.policy_rev,
                allowed_route=route,
                now_ms=self.now_ms(),
            )
            if not ok:
                self.metrics.revoked_outbox_count += 1
            elif had_prior:
                self.metrics.correction_sent_count += 1

    async def _route_and_schedule_delta(self, delta: MatterDelta) -> None:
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

        revoked = self.store.revoke_stale_pending(delta.matter_key, delta.rev)
        self.metrics.revoked_outbox_count += revoked

        route, _ = self.policy_engine.decide_route(delta, self.now_ms())
        if route in (ActionRoute.IGNORE, ActionRoute.SILENT_RECORD):
            return
        if route == ActionRoute.DIGEST:
            self._digest_buffer.append(delta)
            return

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
            if self.use_llm_policy_compiler and self.policy_mode == "matter":
                self._policy_compile_in_flight += 1
                try:
                    next_rev = self.policy_engine._next_rev
                    self.policy_engine._next_rev += 1
                    rule = await compile_policy_ast_via_llm(
                        gateway=self.gateway,
                        trace_id=self.trace_id,
                        req_id=self._next_req_id("pol"),
                        instruction_text=turn.text,
                        next_rev=next_rev,
                        now_ms=asked_ms,
                        owner=turn.owner,
                    )
                    self.policy_engine._stack.append(rule)
                finally:
                    self._policy_compile_in_flight -= 1
            else:
                rule = self.policy_engine.apply_chat_customization(
                    text=turn.text, now_ms=asked_ms, owner=turn.owner
                )
            commit_ms = self.now_ms()
            self.store.save_policy(rule)
            if self.policy_mode == "matter":
                self._rejudge_pending_on_policy_change(commit_ms)
            done_ms = self.now_ms()
            ttl_desc = (
                f"，有效期 {(rule.expires_at_ms - rule.created_at_ms) // 60000} 分钟"
                if rule.expires_at_ms is not None
                else ""
            )
            ack_reply = (
                f"已更新规则 v{rule.policy_rev}：默认路由={rule.default_action.value}"
                f"{ttl_desc}，关注主题={rule.focus_keywords or [e.kind_prefix for e in rule.exceptions]}。"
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

        if self.policy_mode == "matter":
            while self._urgent_semantic_in_flight > 0:
                await asyncio.sleep(0.01)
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
            preemptible=False,
        )
        res = await self.gateway.execute(
            req,
            priority_rank=0,
            deadline_ms=turn.deadline_ms,
            slack_ms=500,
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
        rule = self.policy_engine.active_rule(self.now_ms())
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
            preemptible=False,
        )
        res = await self.gateway.execute(req, respect_priority=False)
        if _is_non_interrupting_llm_output(res.text):
            return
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
            preemptible=False,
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
        rho = self.gateway.current_utilization()
        base_settle = min(650, self.window_ms)
        adaptive_settle = min(1000, int(base_settle * (1.0 + 0.35 * max(0.0, rho - 0.6))))
        await asyncio.sleep((adaptive_settle / 1000.0) / self.speedup)
        while self._policy_compile_in_flight > 0:
            await asyncio.sleep(0.01)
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
            max_tokens=72,
            preemptible=not delta.urgent,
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

        latest_rev = self.reducer.matters[matter_key].rev if matter_key in self.reducer.matters else delta.rev
        latest_route, latest_rule = self.policy_engine.decide_route(delta, self.now_ms())
        ok, _ = self.store.verify_and_deliver(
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
        if self.policy_mode == "window" and self._window_buffer:
            while self._window_buffer:
                self._flush_window_now()

        if self._semantic_buffer:
            batch = list(self._semantic_buffer)
            self._semantic_buffer.clear()
            await self._run_semantic_microbatch(batch)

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
                max_tokens=96,
                preemptible=True,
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
