"""Event-driven baselines, versioned delivery and dependency-aware foreground chat."""

from __future__ import annotations

import asyncio
import re
import statistics
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import zip_longest

from pa.memory import MemoryQuery, infer_matter_category, memory_tokens as _entities, pack_working_memory
from pa.model import GenerationRequest, GenerationResult, PriorityModelGateway, TokenizerAdapter
from pa.policy import (
    PolicyEngine, has_policy_cue, looks_like_policy_instruction, parse_policy_instruction, restores_notifications,
)
from pa.reducer import (
    _ALERT_RE, _ASSIGN_RE, _CANCEL_CUES, _CODE_MOVE_RE, _DAY_RE, _REOPEN_CUES, _REVERT_CUES, _SCHEDULE_RE, _URGENT_RE,
    _assigned_code, _pending_evidence, MatterReducer, complete_summary, extract_location,
    is_corroborated_audio_update, is_low_value_ack, is_promotion, match_tracked_matter, perception_confidence,
    select_effective_time,
)
from pa.schema import (
    ActionRoute, ChangeKind, ChatTurn, MatterDelta, MatterState, Modality, OutboxEntry,
    PolicyRule, RecoveryAction, RecoveryDecision, SignalEnvelope, UsageRecord,
)
from pa.semantic import compile_policy_ast_via_llm, extract_universal_matter_ops
from pa.store import SQLiteStore
from pa.wake_gate import ConformalWakeGate, WakeAction, WakeFeatures

POLICIES = {
    "direct": "B0 direct",
    "direct_priority": "B1 direct_priority",
    "custom_window": "B2 custom_window (自建固定窗基线)",
    "deterministic_no_crc": "B3 deterministic_no_crc",
    "chat_only": "C0 chat_only",
    "matter": "A matter",
}


@dataclass(frozen=True, slots=True)
class AblationConfig:
    no_wake_gate: bool = False
    fixed_tau_gate: bool = False
    no_load_modulation: bool = False
    no_frame_diff: bool = False
    no_matter_versioning: bool = False
    no_event_time_watermark: bool = False
    no_outbox_recheck: bool = False
    no_stream_abort: bool = False
    no_prefix_cache: bool = False
    no_version_aware_recovery: bool = False
    no_roi_recheck: bool = False
    with_source_priors: bool = False


@dataclass(slots=True)
class ChatResponseRecord:
    chat_id: str
    asked_ms: int
    first_token_ms: int
    done_ms: int
    reply: str
    is_policy_update: bool = False
    policy_rev: int | None = None
    first_visible_token_ms: int | None = None
    first_meaningful_token_ms: int | None = None
    first_correct_fact_ms: int | None = None
    query_kind: str = "general"
    waited_dependency_ms: int = 0
    # Join a Q&A turn to its usage ledger. Policy updates need not generate a chat request.
    request_id: str | None = None
    submitted_ms: int | None = None
    inferred_dependent: bool = False
    wait_started_ms: int | None = None
    wait_ended_ms: int | None = None
    dependency_timed_out: bool = False
    snapshot_matter_revs: dict[str, int] = field(default_factory=dict)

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
    preroute_hits: int = 0
    preroute_stage_b_skipped: int = 0
    preroute_promoted_count: int = 0
    preroute_backfill_tokens: int = 0
    preroute_false_route_count: int = 0
    stage_b_calls: int = 0
    stage_b_tokens: int = 0
    stage_b_wait_p50_ms: int | None = None
    stage_b_wait_max_ms: int | None = None
    short_urgent_triggered_count: int = 0
    short_urgent_saved_calls: int = 0
    short_urgent_superseded_corrections: int = 0
    fallback_template_count: int = 0
    slot_entry_skipped_calls: int = 0
    slot_entry_discards: int = 0
    slot_entry_reroutes: int = 0
    slot_entry_rebuilds: int = 0
    digest_items_total: int = 0
    digest_items_covered: int = 0
    digest_items_superseded: int = 0
    digest_items_uncovered: int = 0


_TIMEOUT_WARNING = (
    "[系统提示：与当前提问关联的最新信号仍在后台解析（等待超时），以下是当前已确认记录，"
    "请明确告知用户最新变动仍在核实中，切勿将旧状态断言为最终最新事实。]"
)
_NON_INTERRUPT = re.compile(r'"action"\s*:\s*"(ignore|digest|silent_record|none)"', re.I)
_DIGEST_LIMIT = 10
_DIGEST_REF = re.compile(r"(?<![a-z0-9])ref#\d+(?![a-z0-9])")
_DIGEST_BOILERPLATE = re.compile(r"会话消息|今日|已更新|已同步|通知|提醒|选读")
_DIGEST_SYSTEM = (
    "你是个人助理汇总器。严格按输入先后顺序，每条用一行最简中文列出主体与核心事实（时间/地点/编号/状态）"
    "并保留对应(ref#xxx)；语音转写若含同音错字仅修正主题名词写法，必须严格保留该条消息原有的成功/失败/正常/取消结果极性"
    "（切勿把进入延后汇总的成功或正常消息误写为规则里仅立即提醒的失败条件）；"
    "严禁输出内部键名(如thread:或rev=)，严禁输出Markdown标题、导语或空行。"
)


@dataclass(slots=True)
class PreRoutedItem:
    env: SignalEnvelope
    delta: MatterDelta
    matter_key: str
    matter_rev: int
    bound_policy_rev: int
    promoted: bool = False
    delivered: bool = False


class PolicyPreRouter:
    """Accept only observations that can safely use the non-interrupt default."""

    def __init__(self, engine: PolicyEngine, reducer: MatterReducer) -> None:
        self.engine = engine
        self.reducer = reducer
        self._observations: dict[str, dict[Modality, str]] = {}

    def eligible(self, env: SignalEnvelope, features: WakeFeatures, key: str, ambiguous: bool,
                 unresolved_observation: bool, now: int) -> bool:
        text = f"{env.subject} {env.observed_text}".strip().lower()
        # Keep even rejected observations as conflict evidence for later modalities.
        identities = {f"scope:{env.scope}", key, *re.findall(r"[a-z]+\d+|\d+[a-z]+", text)}
        conflict = False
        for identity in identities:
            previous = self._observations.setdefault(identity, {})
            conflict |= any(mod != env.modality and other != text for mod, other in previous.items())
            previous[env.modality] = text
        rule = self.engine.active_rule(now)
        if rule.default_action not in (ActionRoute.DIGEST, ActionRoute.SILENT_RECORD, ActionRoute.IGNORE):
            return False
        if (ambiguous or unresolved_observation or conflict or env.urgent_hint or features.alert_severity >= 0.75
                or features.polarity_shift or not float(env.metadata.get("confidence", 1.0)) >= 0.82
                or is_low_value_ack(env.observed_text) or features.ack_template_flag
                or (key in self.reducer.matters and not key.startswith("thread:"))):
            return False
        if (_ALERT_RE.search(text) or _URGENT_RE.search(text) or has_policy_cue(rule, text)
                or re.search(r"警告|critical|断电|中断|9[0-9]%|100%", text)
                or any(cue in text for cue in (*_CANCEL_CUES, *_REOPEN_CUES, *_REVERT_CUES, "更正", "作废", "失效"))
                or re.search(r"不|未|没|否|并非|纠正|撤回|改\s*[a-z0-9]|\b(?:no|not|never|corrected)\b", text)):
            return False
        if env.subject and match_tracked_matter(
            env.subject, ((m.matter_key, m.title, m.scope) for m in self.reducer.matters.values()), env.scope,
        ):
            return False
        if any(exc.kind_prefix != "topic.ast" and not exc.keywords for exc in rule.exceptions):
            if (_SCHEDULE_RE.search(text) or _ASSIGN_RE.search(text)
                    or select_effective_time(text) or extract_location(text)):
                return False
        if key.startswith("incident:"):
            tag = "incident.alert"
        elif key.startswith("urgent:"):
            tag = "urgent.task"
        elif key.startswith("meeting:") or _SCHEDULE_RE.search(text):
            tag = "meeting.created"
        else:
            tag = "chat.general"
        probe = MatterDelta(env.event_id, key, 1, ChangeKind.CREATED, {}, "", text, env.evidence_ref,
                            env.event_time_ms, env.ready_time_ms, env.scope, tag)
        return self.engine.decide_route(probe, now)[0] == rule.default_action


class PersonalAgentRuntime:
    def __init__(
        self, policy_mode: str, gateway: PriorityModelGateway, store: SQLiteStore, now_ms_fn,
        trace_id: str = "trace-001", initial_matters: list[MatterState] | None = None,
        initial_policy: PolicyRule | None = None, window_ms: int = 800, speedup: float = 10.0,
        semantic_mode: str = "hybrid", use_llm_policy_compiler: bool = False,
        conformal_alpha: float = 0.03, max_context_tokens: int = 600,
        max_wait_s: float = 5.0, ablation: dict[str, bool] | None = None,
        use_source_priors: bool = False, preempt_mode: str = "version_aware_resume",
        enable_policy_prerouting: bool = False, enable_urgent_short_path: bool = False,
        enable_query_memory_view: bool = True,
        enable_slot_entry_freshness: bool = True,
        enable_structured_digest: bool = True,
    ) -> None:
        if policy_mode == "window":
            policy_mode = "custom_window"
        if policy_mode not in POLICIES:
            raise ValueError(f"Unsupported policy_mode: {policy_mode}")
        if semantic_mode not in ("hybrid", "llm", "rule"):
            raise ValueError(f"Unsupported semantic_mode: {semantic_mode}")
        self.policy_mode = policy_mode
        self.gateway = gateway
        self.store = store
        self.now_ms = now_ms_fn
        self.window_ms = window_ms
        self.speedup = max(0.1, speedup)
        if max_context_tokens < 0 or max_wait_s < 0:
            raise ValueError("Context and dependency wait budgets must be nonnegative")
        self.max_context_tokens = max_context_tokens
        self.max_wait_s = max_wait_s
        self.tokenizer = TokenizerAdapter()
        self.ablation = a = AblationConfig(**(ablation or {}))
        self.use_source_priors = use_source_priors or a.with_source_priors
        self.use_llm_policy_compiler = use_llm_policy_compiler
        self.enable_policy_prerouting = enable_policy_prerouting and policy_mode == "matter"
        self.enable_urgent_short_path = enable_urgent_short_path and policy_mode == "matter"
        self.enable_query_memory_view = enable_query_memory_view
        self.enable_structured_digest = enable_structured_digest
        self.enable_slot_entry_freshness = (
            enable_slot_entry_freshness and policy_mode == "matter" and not a.no_version_aware_recovery
        )
        deterministic = policy_mode == "deterministic_no_crc"
        self.stateful = deterministic or policy_mode == "matter"
        self.semantic_mode = "rule" if deterministic else semantic_mode
        if policy_mode != "matter" or a.no_stream_abort:
            preempt_mode = "none"
        elif a.no_version_aware_recovery and preempt_mode == "version_aware_resume":
            preempt_mode = "prefix_resume"
        self._priority_gateway = hasattr(gateway, "inherit_priority")
        if self._priority_gateway:
            gateway.preempt_mode = preempt_mode
            gateway.enable_slot_entry_freshness = self.enable_slot_entry_freshness
            if policy_mode == "direct":
                gateway.max_background_slots = gateway.concurrency
        self.wake_gate = ConformalWakeGate(
            alpha=conformal_alpha, enabled=not a.no_wake_gate,
            tau_alpha=0.24 if deterministic or a.fixed_tau_gate else None,
            enable_load_modulation=not (deterministic or a.no_load_modulation),
            use_urgent_hint=self.use_source_priors,
        )
        self.metrics = RuntimeMetrics(policy_mode, gateway.concurrency)
        self._aliases: dict[str, dict[str, str]] = {"ev": {}, "ref": {}}
        self._redactions: dict[str, str] = {}
        self.policy_engine = PolicyEngine(initial_policy)
        self._last_rule = self.policy_engine.active_rule(0)
        owners = {m.owner for m in initial_matters or []}
        if initial_policy is None and len(owners) == 1:
            self._last_rule.owner = next(iter(owners))
        self.reducer = MatterReducer([deepcopy(m) for m in initial_matters or [] if m.owner == self._last_rule.owner])
        self._snapshots: dict[str, list[MatterState]] = {}
        for m in self.reducer.matters.values():
            for ref in m.evidence_refs:
                self._alias("ref", ref)
            self._snapshots[m.matter_key] = [deepcopy(m)]
            self.store.save_matter_revision(m)
        self._delivery_states: dict[str, MatterState] = {}
        self._observed_history: list[tuple[int, str, str]] = []
        self._trusted_sources: dict[str, bool] = {}
        self._short_delivered: dict[tuple[str, str], int] = {}
        for rule in self.policy_engine._stack:
            self.store.save_policy(rule)
        self._prerouter = PolicyPreRouter(self.policy_engine, self.reducer)
        self._policy_lock = asyncio.Lock()
        self._req_counter = 0
        self._delivery_counter = 0
        self._tasks: set[asyncio.Task] = set()
        self._window_buffer: list[SignalEnvelope] = []
        self._window_flush_task: asyncio.Task | None = None
        self._window_last: dict[tuple, str] = {}
        self._semantic_buffer: list[SignalEnvelope] = []
        self._semantic_timer: asyncio.Task | None = None
        self._digest_buffer: list[MatterDelta] = []
        self._event_meta: dict[str, tuple[str, Modality, float]] = {}
        self._load_deferred_events: set[str] = set()
        self._pending_matter_deltas: dict[str, MatterDelta] = {}
        self._latest: dict[str, MatterDelta] = {}
        self._dispatched: dict[str, int] = {}
        self._dispatched_owner: dict[str, tuple[int, str]] = {}
        self._in_flight_batches: dict[asyncio.Task, list[set[str]]] = {}
        self._active_query_tokens: Counter[str] = Counter()
        self._stage_b_waits: list[int] = []
        self._prerouted_items: list[PreRoutedItem] = []

    def _alias(self, kind: str, raw: str) -> str:
        mapping = self._aliases[kind]
        if raw not in mapping:
            alias = f"{kind}#{len(mapping)+1:03d}"
            mapping[raw] = alias
            self.store.record_opaque_mapping(alias, kind, raw)
            if raw:
                self._redactions[raw] = alias
                if kind == "ref" and "." in raw.rsplit("/", 1)[-1]:
                    self._redactions[raw.rsplit("/", 1)[-1]] = alias
        return mapping[raw]

    def _clean(self, text: str) -> str:
        for raw in sorted((key for key in self._redactions if key in text), key=len, reverse=True):
            text = re.sub(r"(?<![a-zA-Z0-9])" + re.escape(raw) + r"(?![a-zA-Z0-9])",
                          lambda _: self._redactions[raw], text)
        return text

    def _track_usage(self, usage: UsageRecord) -> None:
        if usage.purpose == "semantic_extract":
            self.metrics.stage_b_calls += 1
            self.metrics.stage_b_tokens += usage.total_tokens
            if usage.exec_started_ms is not None:
                self._stage_b_waits.append(max(0, usage.exec_started_ms - usage.submitted_ms))
                self.metrics.stage_b_wait_p50_ms = int(statistics.median(self._stage_b_waits))
                self.metrics.stage_b_wait_max_ms = max(self._stage_b_waits)
        else:
            self.metrics.preroute_backfill_tokens += usage.total_tokens

    async def execute(self, req: GenerationRequest, *, backfill: bool = False, **kwargs) -> GenerationResult:
        """One prompt and admission boundary, including Stage B's guided requests."""
        req = replace(req, user_prompt=self._clean(req.user_prompt),
                      system_prompt=self._clean(req.system_prompt))
        if req.purpose == "semantic_extract":
            # Even urgent extraction must yield the only slot to unrelated chat.
            req = replace(req, lane="background", preemptible=True)
        if self.ablation.no_prefix_cache:
            req = replace(req, allow_prefix_resume=False,
                          system_prompt=f"[{self.store.run_id}/{req.request_id}] " + req.system_prompt)
        kwargs["respect_priority"] = self.policy_mode != "direct"
        track = backfill or req.purpose == "semantic_extract"
        if track and self._priority_gateway:
            kwargs["on_usage"] = self._track_usage
        result = await self.gateway.execute(req, **kwargs)
        if self.enable_slot_entry_freshness and self._priority_gateway:
            stats = self.gateway.stats
            self.metrics.slot_entry_discards = stats.slot_entry_discards
            self.metrics.slot_entry_reroutes = stats.slot_entry_reroutes
            self.metrics.slot_entry_skipped_calls = stats.slot_entry_discards + stats.slot_entry_reroutes
            self.metrics.slot_entry_rebuilds = stats.slot_entry_rebuilds
        if track and "on_usage" not in kwargs and getattr(result, "usage", None):
            self._track_usage(result.usage)
        return result

    def _next_req_id(self, prefix: str) -> str:
        self._req_counter += 1
        return f"{prefix}-{self._req_counter:04d}"

    def _spawn(self, coro, tokens: list[set[str]] | None = None) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        if tokens is not None:
            self._in_flight_batches[task] = tokens
            task.add_done_callback(self._in_flight_batches.pop)
        return task

    def _record(self, event_id, stage, decision, **details):
        if "skipped_stage_b" in details:
            # Preserve this extra flag in the existing SQLite decision schema.
            details["reason"] = f"skipped_stage_b={int(details.pop('skipped_stage_b'))}"
        self.store.record_decision(event_id, stage, decision, at_ms=self.now_ms(),
                                   opaque_event_id=self._aliases["ev"].get(event_id, ""), **details)

    async def ingest_signal(self, env: SignalEnvelope) -> None:
        if env.owner != self._last_rule.owner:
            return
        self._check_policy_expiry()
        self.metrics.total_signals += 1
        hinted = env.urgent_hint
        alias = self._alias("ev", env.event_id)
        ref = self._alias("ref", env.evidence_ref or env.event_id)
        env.metadata.update(opaque_event_id=alias, opaque_evidence_ref=ref)
        env = replace(env, observed_text=self._clean(env.observed_text),
                      urgent_hint=self.use_source_priors and env.urgent_hint)
        fresh = self.store.record_event_if_new(env)
        if self.enable_structured_digest and fresh:
            self._event_meta[env.event_id] = (env.source, env.modality, float(env.metadata.get("confidence", 1.0)))
        if self.ablation.no_frame_diff:
            env.frame_hash = ""
        if self.ablation.no_event_time_watermark:
            env.event_time_ms = env.ready_time_ms
        self._observed_history.append((env.ready_time_ms, alias, env.observed_text.strip()))
        self._record(env.event_id, "ingest", self.policy_mode)
        if self.policy_mode == "chat_only":
            return
        if self.policy_mode in ("direct", "direct_priority"):
            self._spawn(self._judge([env]))
            return
        if not fresh:
            self.metrics.duplicate_folded += 1
            self._record(env.event_id, "dedup", "duplicate")
            return
        if self.enable_urgent_short_path:
            # Different sources may reuse an event ID. Require all matching observations to be reliable.
            self._trusted_sources[env.event_id] = (
                self._trusted_sources.get(env.event_id, True)
                and float(env.metadata.get("confidence", 1.0)) >= 0.82
                and float(env.metadata.get("asr_min_confidence", 1.0)) >= 0.35
            )
        if self.policy_mode == "custom_window":
            channel = (env.owner, env.scope, env.source, env.subject, env.modality)
            value = env.frame_hash or env.observed_text
            if self._window_last.get(channel) == value:
                self.metrics.duplicate_folded += 1
                self._record(env.event_id, "dedup", "window_duplicate")
                return
            self._window_last[channel] = value
            self._window_buffer.append(env)
            if self._window_flush_task is None:
                self._window_flush_task = self._spawn(self._timer(self.window_ms, self._flush_window))
            return

        if env.frame_hash and self.reducer._last_frame_hash_by_source.get(env.source) == env.frame_hash:
            self.metrics.noise_folded += 1
            self._record(env.event_id, "dedup", "frame")
            return
        gate = self.wake_gate.decide(env, self.reducer.matters, self.gateway.current_utilization())
        self._record(env.event_id, "wake", gate.action, score=gate.score,
                     tau_drop=gate.tau_alpha, tau_defer=gate.tau_defer)
        confidence, minimum = perception_confidence(env)
        marginal_audio = (
            confidence < 0.82 and gate.action == WakeAction.DROP_NOISE
            and not re.search(r"成功|正常|完成|已同步", env.observed_text)
        )
        low_conf_media = (
            (env.modality == Modality.AUDIO and (
                confidence < 0.50 or minimum < 0.35 or bool(env.metadata.get("asr_rechecked")) or marginal_audio
            ))
            or (env.modality == Modality.IMAGE and confidence < 0.25)
        ) and not is_low_value_ack(env.observed_text)
        rule = self._last_rule
        scoped = low_conf_media and any(
            m.scope == env.scope and not m.matter_key.startswith("thread:") for m in self.reducer.matters.values()
        )
        key, title, ambiguous = self.reducer.resolve_matter(env)
        tracked = self.reducer.matters.get(key)
        uncertain = (low_conf_media and not key.startswith("incident:")
                     and (tracked is not None or scoped or bool(rule.exceptions or rule.focus_keywords)))
        # Also retain marginal media when independent scope and user focus both support review.
        preserve = (uncertain and len(env.observed_text.strip()) >= 4
                    and (confidence < 0.50 or minimum < 0.35 or (scoped and bool(rule.focus_keywords)))
                    and (self.semantic_mode != "rule" or tracked is not None))
        if (self.enable_slot_entry_freshness and uncertain and env.modality == Modality.AUDIO
                and confidence >= 0.75 and tracked and not key.startswith("thread:") and not ambiguous):
            text = env.observed_text
            sched = select_effective_time(text) or ""
            loc = extract_location(text) or ""
            op = "revert" if any(c in text.lower() for c in _REVERT_CUES) else "upsert"
            corroborated = is_corroborated_audio_update(
                env, self.reducer.matters, key, op, sched, loc or _assigned_code(text),
            )
            echo = (
                (tracked.scheduled_time or tracked.location) and not tracked.pending_conflict
                and not _ALERT_RE.search(text)
                and not (tracked.status != "cancelled" and any(c in text.lower() for c in _CANCEL_CUES))
                and not _pending_evidence(tracked, text, "upsert", loc, sched, confidence < 0.50 or minimum < 0.25)
            )
            if corroborated or echo:
                uncertain = False
                preserve = True
        if gate.action == WakeAction.DROP_NOISE and not preserve:
            self.metrics.conformal_gated += 1
            # A short status can fall below the wake threshold. Retain it
            # deterministically without calling Stage B or claiming a skip.
            if (self.policy_mode == "matter" and not is_low_value_ack(env.observed_text)
                    and (_CODE_MOVE_RE.search(env.observed_text)
                         or has_policy_cue(self._last_rule, f"{env.subject} {env.observed_text}"))):
                self._route(self.reducer.apply(env))
                return
            if (is_low_value_ack(env.observed_text) or gate.features.ack_template_flag >= 0.5
                    or gate.features.lexical_novelty < 0.35 or len(env.observed_text.strip()) < 6):
                self.metrics.noise_folded += 1
                return
            self._route(self.reducer.apply(env), deferred=True)
            return
        if self.policy_mode == "matter" and is_low_value_ack(env.observed_text):
            self._route(self.reducer.apply(env))
            return

        # Spoken times immediately before a known title are attributes, not a new entity.
        if key not in self.reducer.matters and not ambiguous and "matter_key" not in env.metadata:
            candidates = [m for m in self.reducer.matters.values() if m.scope == env.scope
                          and m.title and title.endswith(m.title)
                          and select_effective_time(title.removesuffix(m.title))]
            if len(candidates) == 1:
                key = candidates[0].matter_key
                env.metadata["matter_key"] = key
        features = gate.features
        now = self.now_ms()
        rule = self.policy_engine.active_rule(now)
        strong = (env.urgent_hint or features.polarity_shift or features.alert_severity >= 0.45
                  or features.active_graph_overlap >= 0.25
                  or any(k.lower() in env.observed_text.lower() for k in rule.focus_keywords))
        # An identifier may survive OCR even when the state fields are unreadable.
        tracked = self.reducer.matters.get(key)
        unresolved_observation = uncertain or (
            env.modality == Modality.IMAGE and tracked is not None and (tracked.location or tracked.scheduled_time)
            and not (select_effective_time(env.observed_text) or extract_location(env.observed_text))
        )
        stage_b = self.semantic_mode == "llm" or (
            self.semantic_mode == "hybrid" and (unresolved_observation or (
                not is_promotion(env.observed_text) and (ambiguous or (strong and key.startswith("thread:")))
            ))
        )
        deferred = gate.action == WakeAction.DEFER_DIGEST and not (stage_b and unresolved_observation)
        if deferred:
            self.metrics.load_deferred_count += 1
        if (self.enable_policy_prerouting
                and self._prerouter.eligible(env, features, key, ambiguous, unresolved_observation, now)
                and not hinted and not self._signal_tokens(env).intersection(self._active_query_tokens)):
            delta = self.reducer.apply(env)
            self._route(delta)
            if delta.changed_fields:
                skipped = bool(stage_b and gate.action != WakeAction.DEFER_DIGEST)
                self.metrics.preroute_hits += 1
                self.metrics.preroute_stage_b_skipped += skipped
                self._prerouted_items.append(PreRoutedItem(env, delta, delta.matter_key, delta.rev, rule.policy_rev))
                self._record(env.event_id, "preroute", rule.default_action.value, policy_rev=rule.policy_rev,
                             matter_key=delta.matter_key, matter_rev=delta.rev, skipped_stage_b=skipped)
            return
        if deferred:
            delta = self.reducer.apply(env)
            self._route(delta, deferred=not delta.urgent)
            return
        if stage_b:
            if low_conf_media and tracked and not ambiguous and not key.startswith("thread:"):
                env.metadata["matter_key"] = key
            if env.frame_hash:
                self.reducer._last_frame_hash_by_source[env.source] = env.frame_hash
            # A short status may carry the user-selected topic only in its subject.
            if (self.policy_mode == "matter" and env.subject and has_policy_cue(rule, env.subject)
                    and env.subject.lower() not in env.observed_text.lower()):
                env = replace(env, observed_text=f"{env.subject}：{env.observed_text}")
            self._semantic_buffer.append(env)
            # Don't collapse a requested failure alert and its subsequent
            # all-clear into the same final-state-only publication.
            if len(self._semantic_buffer) >= 5 or (
                self.policy_mode == "matter"
                and (_ALERT_RE.search(env.observed_text) or re.search(r"断电|中断", env.observed_text))
                and has_policy_cue(rule, f"{env.subject} {env.observed_text}")
            ):
                self._flush_semantic()
            elif self._semantic_timer is None:
                delay = min(900, 480 * (1 + 0.5 * max(0, self.gateway.current_utilization() - 0.5)))
                self._semantic_timer = self._spawn(self._timer(delay, self._flush_semantic))
            return
        delta = self.reducer.apply(env)
        state = self.reducer.matters.get(delta.matter_key)
        # A schedule word can occur in prose or a log. Never replace its only
        # actionable evidence with a bare inferred title.
        if (state and delta.changed_fields and delta.new_summary == state.title
                and len(env.observed_text) > len(state.title)):
            delta.new_summary = state.summary = env.observed_text
        self._route(delta)

    async def _timer(self, delay_ms, flush):
        await asyncio.sleep(delay_ms / 1000 / self.speedup)
        flush()

    def _flush_window(self):
        self._window_flush_task = None
        batch, self._window_buffer = self._window_buffer, []
        self._window_last.clear()
        if batch:
            self._spawn(self._judge(batch))

    def _flush_semantic(self):
        if self._semantic_timer and self._semantic_timer is not asyncio.current_task():
            self._semantic_timer.cancel()
        self._semantic_timer = None
        batch, self._semantic_buffer = self._semantic_buffer, []
        if batch:
            tokens = [self._signal_tokens(env) for env in batch]
            self._spawn(self._run_semantic_microbatch(batch), tokens)

    async def _run_semantic_microbatch(self, batch):
        # A newer observation may have committed while uncertain media waited in the buffer.
        current = []
        for env in batch:
            key = env.metadata.get("matter_key")
            if not key:
                resolved, _, ambiguous = self.reducer.resolve_matter(env)
                if not ambiguous and not resolved.startswith("thread:"):
                    key = resolved
            state = self.reducer.matters.get(key)
            if state and env.event_time_ms < state.last_event_time_ms:
                self._route(self.reducer.apply(replace(env, frame_hash="")))
            else:
                current.append(env)
        batch = current
        if not batch:
            return
        self.metrics.semantic_graph_calls += 1
        stats = {}
        extracted = await extract_universal_matter_ops(
            self, self.store.run_id, self._next_req_id("sem"), batch, self.reducer.matters,
            self.policy_engine.active_rule(self.now_ms()), stats_out=stats,
        )
        covered = set()
        for delta, draft in extracted:
            covered.update(delta.source_event_ids)
            if delta.kind_tag == "topic.ast" and (
                {"scheduled_time", "location"} & delta.changed_fields.keys()
                or delta.change_kind in (ChangeKind.CANCELLED, ChangeKind.REOPENED)
            ):
                delta.kind_tag = "meeting." + delta.change_kind.value
                delta.urgent = True
            if delta.changed_fields and self.reducer.matters[delta.matter_key].rev != delta.rev:
                self.metrics.revoked_outbox_count += 1
                self._record(delta.event_id, "semantic", "superseded")
                continue
            self._route(delta, draft=draft)
        for env in batch:
            if env.event_id not in covered:
                reason = next((k for k, count in stats.items() if count), "uncovered")
                self._record(env.event_id, "semantic", reason)
                confidence, minimum = perception_confidence(env)
                key, _, ambiguous = self.reducer.resolve_matter(env)
                check_conflict = ((confidence < 0.50 or minimum < 0.35) and not ambiguous
                                  and key in self.reducer.matters and not key.startswith("thread:"))
                if reason != "explicit_noop" or check_conflict:
                    # This frame was registered on enqueue. Don't fold its own fallback.
                    self._route(self.reducer.apply(replace(env, frame_hash="")))

    def _route(self, delta: MatterDelta, draft: str = "", deferred: bool = False):
        key = delta.matter_key
        route, rule = self.policy_engine.decide_route(delta, self.now_ms())
        if deferred and route == ActionRoute.NOTIFY:
            route = ActionRoute.DIGEST
        self._record(delta.event_id, "route", route, reason=delta.change_kind,
                     matter_key=key, matter_rev=delta.rev, policy_rev=rule.policy_rev)
        if not delta.changed_fields:
            self.metrics.stale_ignored += delta.change_kind == ChangeKind.STALE_IGNORED
            self.metrics.duplicate_folded += delta.change_kind == ChangeKind.UNCHANGED
            self.metrics.noise_folded += delta.change_kind == ChangeKind.NOISE_FOLDED
            return
        state = self.reducer.matters[key]
        # Visibility follows the contributing observations, even for late commits.
        snapshot = deepcopy(state)
        snapshot.updated_at_ms = delta.ready_time_ms
        self._snapshots.setdefault(key, []).append(snapshot)
        if self.ablation.no_matter_versioning:
            # Keep the same extraction and watermark, but publish independent observations.
            key = f"{key}:{self._aliases['ev'][delta.event_id]}"
            state = replace(state, matter_key=key, rev=1)
            self._delivery_states[key] = state
            delta = replace(delta, matter_key=key, rev=1)
        self._latest[key] = delta
        pending = self._pending_matter_deltas.get(key)
        if pending:
            self.metrics.revoked_outbox_count += 1
        if route != ActionRoute.NOTIFY:
            self._pending_matter_deltas.pop(key, None)
            _, revoked = self.store.commit_matter_and_outbox(state, None)
            self.metrics.revoked_outbox_count += revoked
            if route == ActionRoute.DIGEST:
                if deferred:
                    self._load_deferred_events.add(delta.event_id)
                self._digest_buffer.append(delta)
            return
        if draft:
            self._pending_matter_deltas.pop(key, None)
            self._dispatched[key] = delta.rev
            self._publish(delta, draft, rule, state, request_id=delta.draft_request_id)
            return
        # A later revision may replace the pending notification during debounce.
        # Keep the earlier state queryable at its own observation time.
        _, revoked = self.store.commit_matter_and_outbox(state, None)
        self.metrics.revoked_outbox_count += revoked
        self._pending_matter_deltas[key] = delta
        if not pending:
            self._spawn(self._settle_and_dispatch_matter(key, delta.ready_time_ms))

    def _query_tokens(self, text: str) -> set[str]:
        tokens = _entities(text)
        match = match_tracked_matter(
            text, ((m.matter_key, m.title, m.scope) for m in self.reducer.matters.values()), "*",
        )
        if match and not match[2]:
            key, title, _ = match
            tokens.update((key.lower(), title.lower()))
        return tokens

    def _signal_tokens(self, env: SignalEnvelope) -> set[str]:
        key, title, _ = self.reducer.resolve_matter(env)
        return _entities(f"{env.subject} {env.observed_text} {title}") | {key.lower(), title.lower()}

    def _snapshot(self, asked_ms: int, tokens: set[str] | None = None,
                  revs: dict[str, int] | None = None, *, timed_out: bool = False, query_text: str = "") -> str:
        visible = {}
        owner = self._last_rule.owner
        for key, versions in self._snapshots.items():
            current = next((m for m in reversed(versions) if m.owner == owner and m.updated_at_ms <= asked_ms), None)
            if current:
                if timed_out and tokens and tokens & ({key.lower()} | _entities(current.title)):
                    current = replace(current, summary=f"新变动仍在核实中。{current.summary}")
                visible[key] = current
        if self.enable_query_memory_view:
            query = MemoryQuery(owner, as_of_ms=asked_ms, max_tokens=self.max_context_tokens,
                                query_text=query_text, query_tokens=frozenset(tokens or ()))
            snapshot = pack_working_memory(
                query, visible.values(), self.tokenizer, clean=self._clean,
                observations=((i.matter_key, i.matter_rev, i.env) for i in self._prerouted_items),
            )
            context = snapshot.text
            if revs is not None:
                revs.update((m.matter_key, m.rev) for m in snapshot.matters)
        else:
            # v2.2 evidence-first insertion order, still bounded at whole lines.
            lines = []
            for item in reversed(self._prerouted_items):
                env, key = item.env, item.matter_key
                if (env.owner != owner or env.ready_time_ms > asked_ms
                        or not tokens or not tokens & self._signal_tokens(env)):
                    continue
                if key not in visible or (not key.startswith("thread:") and visible[key].rev != item.matter_rev):
                    continue
                ref = env.metadata["opaque_evidence_ref"]
                lines.append(f"- [{key} rev={item.matter_rev} ref={ref}] {env.subject} {env.observed_text}")
            if visible:
                lines.extend(MatterReducer(list(visible.values())).active_working_set_summary().splitlines())
            context = ""
            for line in lines:
                candidate = "\n".join(filter(None, (context, self._clean(line))))
                if self.tokenizer.count(candidate) > self.max_context_tokens:
                    break
                context = candidate
        if not self.stateful:
            history = sorted(self._observed_history, key=lambda item: item[0])
            lines = []
            for ready, alias, text in reversed(history):
                if ready > asked_ms or not text:
                    continue
                candidate = self._clean(f"- [{alias}] {text}")
                if self.tokenizer.count("\n".join([context, candidate, *lines])) > self.max_context_tokens:
                    continue
                lines.insert(0, candidate)
            context = "\n".join(filter(None, [context, *lines]))
        if self.stateful and revs is not None:
            for key, version in re.findall(r"^- \[(.+?) rev=(\d+)", context, re.M):
                revs.setdefault(key, int(version))
        return context

    async def _wait_dependencies(self, tokens: set[str]) -> tuple[int | None, int | None, bool]:
        if any(tokens & self._signal_tokens(e) for e in self._semantic_buffer):
            self._flush_semantic()
        tasks = [task for task, batch in self._in_flight_batches.items()
                 if not task.done() and any(tokens & entities for entities in batch)]
        if not tasks:
            return None, None, False
        start = self.now_ms()
        boost = self.gateway.inherit_priority(tasks) if self._priority_gateway else nullcontext()
        with boost:
            try:
                # A timeout cancels only this wait, never the shared extraction.
                await asyncio.wait_for(asyncio.wait(tasks), timeout=min(5.0, self.max_wait_s))
            except TimeoutError:
                pass
        return start, self.now_ms(), any(not task.done() for task in tasks)

    async def handle_chat(self, turn: ChatTurn) -> ChatResponseRecord:
        if turn.owner != self._last_rule.owner:
            raise PermissionError("Chat owner does not match this personal runtime")
        asked = turn.at_ms
        self._check_policy_expiry()
        if looks_like_policy_instruction(turn.text):
            async with self._policy_lock:
                engine = self.policy_engine
                if self.use_llm_policy_compiler and not restores_notifications(turn.text):
                    rule = await compile_policy_ast_via_llm(
                        self, self.store.run_id, self._next_req_id("pol"), turn.text,
                        engine._next_rev, asked, turn.owner,
                    )
                    # The guided schema has one polarity. Preserve distinct per-topic predicates.
                    parsed = parse_policy_instruction(turn.text, rule.policy_rev, asked, turn.owner)
                    if len({exc.required_polarity for exc in parsed.exceptions}) > 1:
                        rule.exceptions = parsed.exceptions
                        rule.focus_keywords = parsed.focus_keywords
                    engine._next_rev += 1
                    engine._stack.append(rule)
                else:
                    rule = engine.apply_chat_customization(turn.text, asked, turn.owner)
                self.store.save_policy(rule)
                self._last_rule = rule
                for key, delta in list(self._pending_matter_deltas.items()):
                    route, _ = engine.decide_route(delta, self.now_ms())
                    if route != ActionRoute.NOTIFY:
                        self._pending_matter_deltas.pop(key)
                        self.metrics.revoked_outbox_count += 1
                        self.store.commit_matter_and_outbox(self._state(key), None)
                        if route == ActionRoute.DIGEST:
                            self._digest_buffer.append(delta)
                if self.enable_policy_prerouting:
                    self._recheck_prerouted()
                if self.enable_slot_entry_freshness:
                    self._recheck_deferred_digest()
            done = self.now_ms()
            rec = ChatResponseRecord(
                turn.chat_id, asked, done, done,
                f"已更新规则 v{rule.policy_rev}，默认路由={rule.default_action.value}，关注主题={rule.focus_keywords}。",
                True, rule.policy_rev, done, done, query_kind="policy",
            )
        else:
            tokens = self._query_tokens(turn.text)
            self._active_query_tokens.update(tokens)
            try:
                rec = await self._answer_chat(turn, tokens)
            finally:
                self._active_query_tokens -= Counter(tokens)
        self.metrics.chat_responses.append(rec)
        return rec

    def _check_policy_expiry(self) -> None:
        if not self.stateful:
            return
        now = self.now_ms()
        active = self.policy_engine.active_rule(now)
        if active.policy_rev == self._last_rule.policy_rev:
            return
        self._last_rule = active
        # A timer expiring schedules the promised digest. Only an explicit
        # preference change upgrades previously deferred items to interruptions.
        if self._digest_buffer:
            batch, self._digest_buffer = self._digest_buffer, []
            self._spawn(self._digest(batch))

    def _recheck_prerouted(self) -> None:
        now = self.now_ms()
        for item in self._prerouted_items:
            if item.promoted or item.delivered:
                continue
            delta = item.delta
            state = self._state(delta.matter_key)
            if not state or (state.rev != item.matter_rev and not delta.matter_key.startswith("thread:")):
                continue
            route, rule = self.policy_engine.decide_route(delta, now)
            # Restoring the default may promote dated announcements, but not casual chatter.
            if (self.enable_slot_entry_freshness and delta.matter_key.startswith("thread:")
                    and route == rule.default_action == ActionRoute.NOTIFY
                    and not (_DAY_RE.search(delta.new_summary) or select_effective_time(delta.new_summary)
                             or extract_location(delta.new_summary) or has_policy_cue(rule, delta.new_summary))):
                continue
            if route == ActionRoute.DIGEST:
                if delta not in self._digest_buffer:
                    self._digest_buffer.append(delta)
                continue
            if delta in self._digest_buffer:
                self._digest_buffer.remove(delta)
            if route != ActionRoute.NOTIFY:
                continue
            if state.rev != item.matter_rev:
                # Earlier, independent announcements in the same thread need
                # their own version check when a later post already exists.
                key = f"{item.matter_key}:{item.env.metadata['opaque_event_id']}"
                version = next(m for m in self._snapshots[item.matter_key] if m.rev == item.matter_rev)
                self._delivery_states[key] = replace(version, matter_key=key)
                delta = replace(delta, matter_key=key)
            item.promoted = True
            self.metrics.preroute_promoted_count += 1
            self._dispatched[delta.matter_key] = delta.rev
            self._spawn(self._promote(item, replace(delta)))

    async def _promote(self, item: PreRoutedItem, delta: MatterDelta) -> None:
        route, rule = self.policy_engine.decide_route(delta, self.now_ms())
        if route == ActionRoute.NOTIFY:
            item.delivered = await self._dispatch_matter(delta, rule, backfill=True)
        elif route == ActionRoute.DIGEST:
            self._digest_buffer.append(item.delta)
        if not item.delivered:
            item.promoted = False

    def _recheck_deferred_digest(self) -> None:
        now = self.now_ms()
        prerouted = {item.env.event_id for item in self._prerouted_items if not item.promoted}
        batch, self._digest_buffer = self._digest_buffer, []
        for delta in batch:
            key = delta.matter_key
            # A thread may contain several independent posts. Keep their original routing.
            if key.startswith("thread:"):
                self._digest_buffer.append(delta)
                continue
            state = self._state(key)
            if state is None or state.status == "cancelled" or state.rev != delta.rev:
                continue
            if (delta.event_id in prerouted or delta.event_id in self._load_deferred_events
                    or self.policy_engine.decide_route(delta, now)[0] != ActionRoute.NOTIFY):
                self._digest_buffer.append(delta)
                continue
            self._dispatched[key] = max(self._dispatched.get(key, 0), delta.rev)
            self._spawn(self._promote_deferred(replace(delta)))

    async def _promote_deferred(self, delta: MatterDelta) -> None:
        state = self._state(delta.matter_key)
        if state is None or state.status == "cancelled" or state.rev != delta.rev:
            return
        route, rule = self.policy_engine.decide_route(delta, self.now_ms())
        if route == ActionRoute.NOTIFY:
            await self._dispatch_matter(delta, rule, backfill=True)
        elif route == ActionRoute.DIGEST:
            self._buffer_rerouted(delta)

    def _buffer_rerouted(self, delta: MatterDelta) -> None:
        if not any(d.matter_key == delta.matter_key and d.rev == delta.rev and d.event_id == delta.event_id
                   for d in self._digest_buffer):
            self._digest_buffer.append(delta)

    async def _answer_chat(self, turn: ChatTurn, tokens: set[str]) -> ChatResponseRecord:
        start, end, timed_out = await self._wait_dependencies(tokens)
        revs = {}
        context = self._snapshot(turn.at_ms, tokens, revs, timed_out=timed_out, query_text=turn.text)
        dependent = start is not None or any(
            d.ready_time_ms <= turn.at_ms and tokens & ({key.lower()} | _entities(d.new_summary))
            for key, d in self._latest.items()
        ) or any(item.env.ready_time_ms <= turn.at_ms and tokens & self._signal_tokens(item.env)
                 for item in self._prerouted_items)
        warning = f"{_TIMEOUT_WARNING}\n" if timed_out else ""
        req = GenerationRequest(
            self._next_req_id("chat"), self.store.run_id, "chat_qa", "foreground",
            "你是常驻个人助理。依据当前事项快照用紧凑的一两句中文直接列出所有相关最新事实、具体时间地点、"
            "编号与原文错误码（如OOM/显存等），不输出多余客套或建议。"
            "快照记录各类日程、出行、预约、维修、寄养或告警事项的最新有效状态。询问取件、接送、候车、就诊或参与"
            "时间地点时，依据对应事项的最新时间地点正面作答，切勿因内部键名前缀误称为会议或自相矛盾地声称无记录。"
            "有待核实冲突时必须同时说明原记录和待核实新值，不得将任一未确认值断言为唯一确定事实。",
            f"{warning}当前事项快照:\n{context}\n\n用户提问: {turn.text}", max_tokens=220, preemptible=False,
        )
        res = await self.execute(req, priority_rank=0, deadline_ms=turn.deadline_ms, slack_ms=500)
        u = res.usage
        reply = f"注：后台仍有新信号正在核实中。当前已确认记录：{res.text}" if timed_out else res.text
        return ChatResponseRecord(
            turn.chat_id, turn.at_ms, u.first_token_ms, u.done_ms, reply,
            first_visible_token_ms=u.first_token_ms, first_meaningful_token_ms=u.first_meaningful_token_ms,
            first_correct_fact_ms=None if timed_out else u.done_ms,
            query_kind="dependent" if dependent else "independent",
            waited_dependency_ms=end - start if start is not None else 0, wait_started_ms=start, wait_ended_ms=end,
            inferred_dependent=dependent, dependency_timed_out=timed_out, snapshot_matter_revs=revs,
            request_id=u.request_id, submitted_ms=u.submitted_ms,
        )

    async def _judge(self, batch: list[SignalEnvelope]):
        window = self.policy_mode == "custom_window"
        rule = self.policy_engine.active_rule(self.now_ms())
        deltas, lines = [], []
        for e in batch:
            alias = e.metadata["opaque_event_id"]
            ref = e.metadata["opaque_evidence_ref"]
            key, _, _ = self.reducer.resolve_matter(e)
            if key.startswith("incident:"):
                tag = "incident.alert"
            elif e.urgent_hint or key.startswith("urgent:"):
                tag = "urgent.signal"
            elif key.startswith("meeting:") or (key in self.reducer.matters and not key.startswith("thread:")):
                tag = "meeting.created"
            else:
                tag = "chat.general"
            deltas.append(MatterDelta(
                e.event_id, alias, 1, ChangeKind.CREATED, {}, "", e.observed_text,
                e.evidence_ref or e.event_id, e.event_time_ms, e.ready_time_ms, e.scope, tag, urgent=e.urgent_hint,
            ))
            header = f"[{alias}|{e.modality}|t={e.event_time_ms}]"
            lines.append(f"- {header} {e.observed_text} (ref={ref})" if window else
                         f"{header}\n内容: {e.observed_text}\n证据: {ref}")
        purpose = "signal_batch" if window else "signal_direct"
        req = GenerationRequest(
            self._next_req_id("judge"), self.store.run_id, purpose, "background",
            "你是个人助理。按当前规则判断输入：凡涉及日程/会议/面试/出行/就诊/取件的时间或地点变更、"
            "系统故障告警、紧急事项或当前规则指定关注的主题，必须直接输出一句简明中文提醒"
            "（完整保留原文编号、错误码如OOM/显存及最新时间地点）；"
            '仅当输入为纯附和（如收到/+1）时输出 {"action":"ignore"}；'
            '仅当输入为与关注主题无关的普通闲聊或一般资讯时输出 {"action":"digest"}。',
            f"当前规则(v{rule.policy_rev}): {rule.raw_instruction}\n" + "\n".join(lines),
            max_tokens=160 if window else 110, preemptible=False,
        )
        urgent = any(e.urgent_hint or re.search(r"紧急|告警|失败|取消|urgent|failed", e.observed_text, re.I)
                     for e in batch)
        res = await self.execute(req, priority_rank=1 if urgent else 2, slack_ms=800 if urgent else 2000)
        if res.discarded_or_rerouted or res.incomplete:
            return
        action = _NON_INTERRUPT.search(res.text)
        immediate = []
        for delta in deltas:
            route, rule = self.policy_engine.decide_route(delta, self.now_ms())
            if is_low_value_ack(delta.new_summary):
                route = ActionRoute.IGNORE
            elif route == ActionRoute.NOTIFY and action:
                route = ActionRoute.DIGEST if action[1].lower() == "digest" else ActionRoute.IGNORE
            self._record(delta.event_id, "route", route, policy_rev=rule.policy_rev)
            if route == ActionRoute.DIGEST:
                self._digest_buffer.append(delta)
            elif route == ActionRoute.NOTIFY:
                immediate.append(delta)
        if immediate and res.text.strip():
            # A mixed batch cannot expose the part the active policy withheld.
            content = res.text if len(immediate) == len(batch) else "；".join(d.new_summary for d in immediate)
            delta = replace(immediate[-1], evidence_refs=[d.evidence_ref for d in immediate])
            self._publish(delta, content, rule, request_id=req.request_id)

    def _publish(self, delta, content, rule, state=None, route=ActionRoute.NOTIFY, request_id: str = ""):
        if state and state.owner != rule.owner:
            return False
        if state and route == ActionRoute.NOTIFY:
            # Cover semantic drafts, generated notices, and both template paths.
            content = self._ensure_readable_notice(content, state, delta)
        self._delivery_counter += 1
        correction = bool(state and self.store.has_delivered_earlier_rev(delta.matter_key, delta.rev))
        check = state is not None and not self.ablation.no_outbox_recheck
        now = self.now_ms()
        entry = OutboxEntry(
            delivery_id=f"out-{self._delivery_counter:04d}", owner=rule.owner,
            matter_key=delta.matter_key, matter_rev=delta.rev, policy_rev=rule.policy_rev,
            route=route, content=("[更正] " if correction else "") + content,
            evidence_refs=delta.evidence_refs, trigger_ready_ms=delta.ready_time_ms, created_ms=now,
            is_correction=correction, status="pending" if check else "delivered",
            delivered_ms=None if check else now, run_id=self.store.run_id, request_id=request_id,
        )
        inserted, revoked = self.store.commit_matter_and_outbox(state, entry, revoke_older_pending=True)
        self.metrics.revoked_outbox_count += revoked
        if not inserted:
            return False
        if check:
            latest_route, latest_rule = self.policy_engine.decide_route(delta, self.now_ms())
            ok, reason = self.store.verify_and_deliver(
                entry.delivery_id, state.rev, latest_rule.policy_rev, latest_route, self.now_ms(),
            )
            self._record(delta.event_id, "outbox", reason, matter_key=delta.matter_key,
                         matter_rev=delta.rev, policy_rev=latest_rule.policy_rev)
            if not ok:
                self.metrics.revoked_outbox_count += 1
                if latest_route == ActionRoute.DIGEST and state.rev == delta.rev:
                    self._digest_buffer.append(delta)
                return False
        self.metrics.correction_sent_count += correction
        identity = (rule.owner, delta.matter_key)
        if correction and self._short_delivered.get(identity, delta.rev) < delta.rev:
            self.metrics.short_urgent_superseded_corrections += 1
            del self._short_delivered[identity]
        return True

    @staticmethod
    def _ensure_readable_notice(content: str, state: MatterState | None, delta: MatterDelta) -> str:
        title = state.title.strip() if state else ""
        if not title or title == delta.matter_key:
            return content
        key = re.escape(delta.matter_key)
        content = re.sub(rf"(?:事项\s*)?\[{key}(?:\s+rev=\d+)?\]\s*", "", content).strip()
        cjk = "".join(re.findall(r"[\u4e00-\u9fff]+", title))
        if title in content or (len(cjk) >= 2 and cjk[-2:] in content):
            return content
        return f"【{title}】{content}"

    def _notify_prompt(self, delta, rule, correct=False):
        ref = self._alias("ref", delta.evidence_ref)
        summary = delta.new_summary
        state = self._state(delta.matter_key)
        title = state.title if state else delta.matter_key
        if state:
            summary = self._format_short_urgent_notice(state, delta)
        category = infer_matter_category(delta.matter_key, title, summary)
        return self._clean(
            f"规则v{rule.policy_rev}: {rule.raw_instruction}\n"
            f"{'[更正] ' if correct else ''}事项名称: {title}（类别: {category}, 内部标识: {delta.matter_key}, "
            f"rev={delta.rev}, 变更: {delta.change_kind}）\n"
            f"新状态: {summary} | 证据: {ref}"
        )

    def _order_digest_deltas(self, valid: list[MatterDelta], rule: PolicyRule) -> list[MatterDelta]:
        structured, priority, regular = [], [], []
        counts = Counter()
        for d in sorted(valid, key=lambda d: (d.event_time_ms, d.ready_time_ms)):
            if not d.matter_key.startswith("thread:"):
                structured.append(d)
                continue
            source, modality, _ = self._event_meta.get(d.event_id, ("", Modality.TEXT, 1.0))
            channel = (d.matter_key, d.scope, source)
            counts[channel] += 1
            if modality in (Modality.AUDIO, Modality.IMAGE) or has_policy_cue(rule, f"{d.matter_key} {d.new_summary}"):
                priority.append(d)
            else:
                regular.append((channel, d))

        ordered = structured + priority
        tails = {}
        for channel, d in regular:
            if counts[channel] <= 5:
                ordered.append(d)
            elif channel not in tails:
                tails[channel] = []
                ordered.append(d)
            else:
                tails[channel].append(d)
        for row in zip_longest(*tails.values()):
            ordered.extend(d for d in row if d is not None)
        return ordered

    def _digest_prompt(self, batch, rule):
        if self.enable_structured_digest:
            lines = [f"用户规则v{rule.policy_rev}: {rule.raw_instruction}"]
            for d in batch[:_DIGEST_LIMIT]:
                _, modality, confidence = self._event_meta.get(d.event_id, ("", Modality.TEXT, 1.0))
                note = " [语音转写，注意同音字]" if modality == Modality.AUDIO and confidence < 0.85 else ""
                lines.append(f"- {d.new_summary}{note} (ref={self._alias('ref', d.evidence_ref)})")
            if len(batch) > _DIGEST_LIMIT:
                lines.append(f"(另有同频道常规动态 {len(batch) - _DIGEST_LIMIT} 条因篇幅折叠)")
            return self._clean("\n".join(lines))
        lines = [f"- [{d.matter_key} rev={d.rev}] {d.new_summary} (ref={self._alias('ref', d.evidence_ref)})"
                 for d in batch]
        return self._clean(f"规则v{rule.policy_rev}到期汇总 ({len(batch)}条):\n" + "\n".join(lines))

    def _digest_disposition(self, d: MatterDelta, decision: str) -> None:
        self._record(d.event_id, "digest_disposition", decision, matter_key=d.matter_key, matter_rev=d.rev)
        self.metrics.digest_items_superseded += decision == "superseded"
        self.metrics.digest_items_covered += decision == "covered"
        self.metrics.digest_items_uncovered += decision == "uncovered"

    def _valid_digest(self, batch, now):
        excluded = {i.delta.event_id for i in self._prerouted_items if i.promoted or i.delivered}
        if self.enable_structured_digest:
            valid, seen = [], set()
            for d in batch:
                identity = (d.event_id, d.matter_key, d.rev)
                if identity in seen:
                    continue
                seen.add(identity)
                if d.event_id in excluded or self.store.has_delivered_notify(d.matter_key, d.rev):
                    self._digest_disposition(d, "already_promoted")
                    continue
                # Stateless baselines use independent event aliases, with no matter revision to validate.
                if self.stateful and not self.ablation.no_matter_versioning and not d.matter_key.startswith("thread:"):
                    state = self._state(d.matter_key)
                    if (not state or state.status == "cancelled" or d.change_kind == ChangeKind.CANCELLED
                            or state.rev != d.rev):
                        self._digest_disposition(d, "superseded")
                        continue
                if self.policy_engine.decide_route(d, now)[0] in (ActionRoute.IGNORE, ActionRoute.SILENT_RECORD):
                    self._digest_disposition(d, "policy_filtered")
                    continue
                valid.append(d)
            return valid
        if self.stateful and not self.ablation.no_matter_versioning:
            # Messages in one thread can be independent announcements, not revisions of one fact.
            valid = self.store.filter_valid_digest_deltas(batch, self.reducer.matters)
            latest = {d.matter_key: d for d in valid}
            batch = [d for d in batch if d.matter_key.startswith("thread:") or latest.get(d.matter_key) is d]
        return [d for d in batch if d.event_id not in excluded and self.policy_engine.decide_route(d, now)[0]
                not in (ActionRoute.IGNORE, ActionRoute.SILENT_RECORD)]

    def _state(self, key):
        return self._delivery_states.get(key) or self.reducer.matters.get(key)

    def _make_recovery_validator(self, delta: MatterDelta | None = None,
                                 batch: list[MatterDelta] | None = None):
        def revoke(action, reason):
            self.metrics.revoked_outbox_count += 1
            return RecoveryDecision(action, reason)

        def validate(req, partial, now_ms):
            if batch is not None:
                valid = self._valid_digest(batch, now_ms)
                if not valid:
                    if self.enable_structured_digest:
                        batch.clear()
                    return revoke(RecoveryAction.DISCARD, "empty digest")
                rule = self.policy_engine.active_rule(now_ms)
                if valid != batch or rule.policy_rev != req.bound_policy_rev:
                    batch[:] = self._order_digest_deltas(valid, rule) if self.enable_structured_digest else valid
                    return RecoveryDecision(RecoveryAction.RESTART, "digest membership changed",
                                            updated_user_prompt=self._digest_prompt(batch, rule),
                                            latest_policy_rev=rule.policy_rev)
                return RecoveryDecision(RecoveryAction.RESUME, "digest still valid")

            key = req.bound_matter_key
            state = self._state(key)
            if state is None:
                return revoke(RecoveryAction.DISCARD, "missing matter")
            newer = state.rev > req.bound_matter_rev and not self.ablation.no_matter_versioning
            claimed_rev, claimed_req = self._dispatched_owner.get(key, (0, ""))
            claimed_by_other = claimed_rev >= state.rev and claimed_req not in ("", req.request_id)
            if ((state.status == "cancelled" and delta.change_kind != ChangeKind.CANCELLED)
                    or (newer and self._dispatched.get(key, 0) >= state.rev)
                    or claimed_by_other
                    or self.store.has_delivered_notify(key, state.rev)):
                return revoke(RecoveryAction.DISCARD, "cancelled or superseded")
            latest = self._latest.get(key, delta) if newer else delta
            if newer and latest.rev != state.rev:
                latest = replace(delta, rev=state.rev, new_summary=state.summary, changed_fields={},
                                 evidence_refs=list(state.evidence_refs),
                                 evidence_ref=(state.evidence_refs or [delta.evidence_ref])[-1],
                                 ready_time_ms=state.updated_at_ms, event_time_ms=state.last_event_time_ms)
            route, rule = self.policy_engine.decide_route(latest, now_ms)
            if route != ActionRoute.NOTIFY:
                self.store.commit_matter_and_outbox(state, None)
                if route == ActionRoute.DIGEST:
                    self._buffer_rerouted(latest)
                    return revoke(RecoveryAction.REROUTE, "digest policy")
                return revoke(RecoveryAction.DISCARD, "notification disabled")
            self._dispatched[key] = state.rev
            self._dispatched_owner[key] = (state.rev, req.request_id)
            if newer:
                correct = self.store.has_delivered_earlier_rev(key, state.rev)
                self._pending_matter_deltas.pop(key, None)
                # The task owns this copy. Keep evidence and publication bound to the rebuilt prompt.
                for name in MatterDelta.__dataclass_fields__:
                    setattr(delta, name, getattr(latest, name))
                return RecoveryDecision(
                    RecoveryAction.CORRECT if correct else RecoveryAction.RESTART, "newer revision",
                    updated_user_prompt=self._notify_prompt(latest, rule, correct),
                    latest_matter_rev=state.rev, latest_policy_rev=rule.policy_rev,
                )
            return RecoveryDecision(RecoveryAction.RESUME, "unchanged")

        # Remote admission needs the same delta and digest membership as the
        # closure. Transient delivery keys exist only in the local view.
        if delta is not None and delta.matter_key not in self._delivery_states:
            validate.delta = delta
        validate.digest_items = batch
        return validate

    async def _settle_and_dispatch_matter(self, key, ready_ms):
        rho = self.gateway.current_utilization()
        settle = min(1000, min(650, self.window_ms) * (1 + 0.35 * max(0, rho - 0.6)))
        # Measure the coalescing window from the first ready signal, including reduction and archive time.
        remaining = max(0, settle - max(0, self.now_ms() - ready_ms))
        await asyncio.sleep(remaining / 1000 / self.speedup)
        # Do not announce an old value while a correction to this very matter is being read.
        if any(e.metadata.get("matter_key") == key for e in self._semantic_buffer):
            self._flush_semantic()
        resolving = [task for task, batch in self._in_flight_batches.items()
                     if any(key.lower() in tokens for tokens in batch)]
        if resolving:
            await asyncio.wait(resolving, timeout=min(2.5, self.max_wait_s) / self.speedup)
        async with self._policy_lock:
            pending = self._pending_matter_deltas.pop(key, None)
            if pending is None:
                return
            delta = replace(pending)
            route, rule = self.policy_engine.decide_route(delta, self.now_ms())
            if route != ActionRoute.NOTIFY:
                self.store.commit_matter_and_outbox(self._state(key), None)
                if route == ActionRoute.DIGEST:
                    self._digest_buffer.append(delta)
                return
            # With entry validation, a queued successor is still available for coalescing.
            if not self.enable_slot_entry_freshness:
                self._dispatched[key] = delta.rev
        await self._dispatch_matter(delta, rule)

    @staticmethod
    def _format_short_urgent_notice(state: MatterState, delta: MatterDelta) -> str:
        summary = delta.new_summary.strip()
        if state.status == "cancelled" or delta.change_kind == ChangeKind.CANCELLED:
            if state.title not in summary:
                summary = f"{state.title} · {summary}"
            details = " ".join(filter(None, (state.scheduled_time, state.location)))
            return f"{summary}（已取消的安排 {details}）" if details else summary
        summary = complete_summary(state, summary)
        if delta.changed_fields.keys() == {"scheduled_time"} and state.location:
            # Distinguish the new time from a venue carried over from the existing booking.
            summary = summary.replace(" · 时间 ", " ").replace(f" · 地点 {state.location}", f"，原定{state.location}不变")
        return summary

    def _can_send_short_notice(self, state: MatterState | None, delta: MatterDelta, rule: PolicyRule) -> bool:
        if (not delta.urgent or delta.needs_model_disambiguation or delta.change_kind == ChangeKind.CONFLICT
                or not state or state.pending_conflict or not state.title.strip()
                or state.owner != rule.owner or state.rev != delta.rev
                or not state.confidence >= 0.82 or not delta.source_event_ids
                or not all(self._trusted_sources.get(eid) for eid in delta.source_event_ids)):
            return False
        route, active = self.policy_engine.decide_route(delta, self.now_ms())
        if route != ActionRoute.NOTIFY or active.policy_rev != rule.policy_rev:
            return False
        if state.status == "cancelled" or delta.change_kind == ChangeKind.CANCELLED:
            return any(cue in delta.new_summary.lower() for cue in _CANCEL_CUES)
        if not delta.matter_key.startswith("thread:") and (state.scheduled_time or state.location):
            return True
        return delta.matter_key.startswith(("incident:", "urgent:")) and len(delta.new_summary.strip()) >= 8

    def queue_state(self) -> tuple[int, int]:
        if hasattr(self.gateway, "queue_state"):
            return self.gateway.queue_state()
        return len(self.gateway._waiters), self.gateway._active_total

    async def _dispatch_matter(self, delta: MatterDelta, rule: PolicyRule, *, backfill: bool = False) -> bool:
        key = delta.matter_key
        if self.enable_urgent_short_path and not backfill and not self.ablation.no_outbox_recheck:
            queued, active = self.queue_state()
            slot_contended = active >= self.gateway.concurrency or queued > 0
            state = self._state(key)
            if slot_contended and self._can_send_short_notice(state, delta, rule):
                content = self._format_short_urgent_notice(state, delta)
                self._record(delta.event_id, "short_urgent_fastpath", "slot_busy_structured_deliver",
                             matter_key=key, matter_rev=delta.rev, policy_rev=rule.policy_rev)
                self.metrics.short_urgent_triggered_count += 1
                self.metrics.short_urgent_saved_calls += 1
                delivered = self._publish(delta, content, rule, state)
                if delivered:
                    self._dispatched[key] = max(self._dispatched.get(key, 0), delta.rev)
                    self._short_delivered[rule.owner, key] = delta.rev
                return delivered
        req = GenerationRequest(
            self._next_req_id("matter"), self.store.run_id, "signal_matter", "background",
            "你是事件驱动个人助理。输出一句简明中文提醒，完整保留原文编号/错误码（如OOM/显存/百分比）及最新时间、地点或故障信息。"
            "必须写出用户可读的中文事项名称（如具体活动、门诊、车次或服务名），严禁仅输出内部英文键名。"
            "如有待核实冲突，区分原记录与未确认的新值。",
            self._notify_prompt(delta, rule), max_tokens=96,
            bound_matter_key=key, bound_matter_rev=delta.rev, bound_policy_rev=rule.policy_rev,
            recovery_validator=self._make_recovery_validator(delta),
        )
        res = await self.execute(req, backfill=backfill, priority_rank=1 if delta.urgent else 2,
                                 slack_ms=1200 if delta.urgent else 5000)
        if res.discarded_or_rerouted:
            self._record(delta.event_id, "recovery", res.recovery_action)
            return False
        state = self._state(key)
        if res.incomplete or not res.text.strip():
            route, rule = self.policy_engine.decide_route(delta, self.now_ms())
            if state.rev != delta.rev or route != ActionRoute.NOTIFY:
                if state.rev == delta.rev and route == ActionRoute.DIGEST:
                    self._digest_buffer.append(delta)
                return False
            self.metrics.fallback_template_count += 1
            content = f"[降级模板] {delta.new_summary}"
        else:
            content = res.text
        return self._publish(delta, content, rule, state, request_id=req.request_id)

    def _resolve_digest_covers(self, prompt_items: list[MatterDelta], full_valid: list[MatterDelta],
                               body: str) -> list[MatterDelta]:
        def facts(text):
            text = _DIGEST_BOILERPLATE.sub("", text.lower()).strip(" \t，,。:：")
            codes = set(re.findall(r"[a-z0-9]{2,}", text))
            pairs = set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", text))
            return text, codes, pairs

        refs, clauses = set(), []
        for line in re.split(r"[\n；;]", body.lower()):
            # A bare citation (including list numbering) provides no content or numeric facts.
            content = _DIGEST_REF.sub("", line.replace("ref=", ""))
            content = re.sub(r"^\s*\d+[.)、]\s*", "", content)
            if re.search(r"[a-z0-9\u4e00-\u9fff]", content):
                refs.update(_DIGEST_REF.findall(line))
                clauses.extend(facts(part) for part in content.split("。") if part.strip())

        summaries = [facts(d.new_summary) for d in prompt_items]
        # Shared wording alone cannot distinguish two posts in a serial feed.
        frequency = Counter(term for _, codes, pairs in summaries for term in codes | pairs)
        covered_ids = set()
        for d, (summary, codes, pairs) in zip(prompt_items, summaries):
            if self._alias("ref", d.evidence_ref) in refs:
                covered_ids.add(id(d))
                continue
            minimum = 1 if 2 <= len(re.findall(r"[\u4e00-\u9fff]", summary)) <= 3 else 2
            for text, body_codes, body_pairs in clauses:
                hits = pairs & body_pairs
                matched = codes & body_codes
                distinctive = any(frequency[t] == 1 for t in hits | matched)
                if (summary and summary in text) or (distinctive and hits and (matched or len(hits) >= minimum)):
                    covered_ids.add(id(d))
                    break
        return [d for d in full_valid if id(d) in covered_ids]

    async def _structured_digest(self, raw_batch: list[MatterDelta]) -> None:
        now = self.now_ms()
        rule = self.policy_engine.active_rule(now)
        full_valid = self._valid_digest(raw_batch, now)
        if not full_valid:
            return
        self.metrics.digest_items_total += len(full_valid)
        # The validator updates this list in place, including the order after a policy change.
        ordered = self._order_digest_deltas(full_valid, rule)
        req = GenerationRequest(
            self._next_req_id("digest"), self.store.run_id, "digest", "background",
            _DIGEST_SYSTEM, self._digest_prompt(ordered, rule), max_tokens=128, bound_matter_key="digest:batch",
            bound_matter_rev=max(d.rev for d in ordered), bound_policy_rev=rule.policy_rev,
            recovery_validator=self._make_recovery_validator(batch=ordered),
        )
        res = await self.execute(req, priority_rank=3, slack_ms=10000)
        now = self.now_ms()
        active = self.policy_engine.active_rule(now)
        publish = not (res.discarded_or_rerouted or res.incomplete)
        if publish and not self.ablation.no_outbox_recheck:
            valid = self._valid_digest(ordered, now)
            bound_rev = getattr(res, "bound_policy_rev", None)
            # Never publish stale text or spend a second generation on a changed flush.
            publish = valid == ordered and active.policy_rev == (rule.policy_rev if bound_rev is None else bound_rev)
            ordered = valid
        # Entries excluded on revalidation already have their final disposition.
        self.metrics.digest_items_total -= len(full_valid) - len(ordered)
        remaining = {id(d) for d in ordered}
        full_valid = sorted((d for d in full_valid if id(d) in remaining),
                            key=lambda d: (d.event_time_ms, d.ready_time_ms))
        covered_ids = set()
        if publish:
            covered = self._resolve_digest_covers(ordered[:_DIGEST_LIMIT], full_valid, res.text)
            covered_ids = {id(d) for d in covered}
            claimed_refs = list(dict.fromkeys(r for d in full_valid if id(d) in covered_ids for r in d.evidence_refs))
            # MatterDelta otherwise fills an empty list from the last input's singular ref.
            delta = replace(full_valid[-1], matter_key="digest:batch", rev=self._delivery_counter + 1,
                            evidence_ref="", evidence_refs=claimed_refs)
            if not self._publish(delta, res.text, active, route=ActionRoute.DIGEST, request_id=req.request_id):
                covered_ids.clear()
        delivered = {d.event_id for d in full_valid if id(d) in covered_ids}
        for d in full_valid:
            self._digest_disposition(d, "covered" if id(d) in covered_ids else "uncovered")
        for item in self._prerouted_items:
            if item.delta.event_id in delivered:
                item.delivered = True

    async def _digest(self, batch):
        if self.enable_structured_digest:
            return await self._structured_digest(batch)
        while batch:
            now = self.now_ms()
            rule = self.policy_engine.active_rule(now)
            if not self.ablation.no_outbox_recheck:
                batch = self._valid_digest(batch, now)
                if not batch:
                    return
            req = GenerationRequest(
                self._next_req_id("digest"), self.store.run_id, "digest", "background",
                "你是个人助理汇总器。逐条用一行最简中文列出各延后通知的主体与核心事实（时间/地点/编号/天气等），严禁输出Markdown标题、导语、总结或空行。",
                self._digest_prompt(batch, rule), max_tokens=128, bound_matter_key="digest:batch",
                bound_matter_rev=max(d.rev for d in batch), bound_policy_rev=rule.policy_rev,
                recovery_validator=self._make_recovery_validator(batch=batch),
            )
            res = await self.execute(req, priority_rank=3, slack_ms=10000)
            if res.discarded_or_rerouted or res.incomplete:
                return
            if not self.ablation.no_outbox_recheck:
                valid = self._valid_digest(batch, self.now_ms())
                # Admission may already have rebuilt this batch under a newer policy.
                bound_rev = getattr(res, "bound_policy_rev", None)
                if bound_rev is None:
                    bound_rev = rule.policy_rev
                if valid != batch or self.policy_engine.active_rule(self.now_ms()).policy_rev != bound_rev:
                    batch = valid
                    continue
            delta = replace(batch[-1], matter_key="digest:batch", rev=self._delivery_counter + 1,
                            evidence_refs=list(dict.fromkeys(r for d in batch for r in d.evidence_refs)))
            self._publish(delta, res.text, self.policy_engine.active_rule(self.now_ms()),
                          route=ActionRoute.DIGEST, request_id=req.request_id)
            delivered = {d.event_id for d in batch}
            for item in self._prerouted_items:
                if item.delta.event_id in delivered:
                    item.delivered = True
            return

    async def flush_and_drain(self) -> None:
        self._check_policy_expiry()
        while self._tasks or self._digest_buffer:
            if self._window_flush_task:
                self._window_flush_task.cancel()
                self._flush_window()
            if self._semantic_buffer:
                self._flush_semantic()
            if self._tasks:
                tasks, self._tasks = self._tasks, set()
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for result in results:
                    if isinstance(result, Exception):
                        raise result
            elif self._digest_buffer:
                batch, self._digest_buffer = self._digest_buffer, []
                await self._digest(batch)
