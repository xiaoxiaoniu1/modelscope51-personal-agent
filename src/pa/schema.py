"""Core typed contracts for multimodal signals, matter state revisions, policies, and token ledgers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class Modality(StrEnum):
    AUDIO = "audio"      # External hardware: phone recording / USB mic
    IMAGE = "image"      # Host device: authorized window screenshot
    SYSTEM = "system"    # Host device: CPU/GPU/memory or process telemetry
    TEXT = "text"        # Office/IM/email/calendar notifications


class ActionRoute(StrEnum):
    NOTIFY = "notify"                # Immediate proactive interruption
    DIGEST = "digest"                # Deferred batch summary
    SILENT_RECORD = "silent_record"  # Update state without user interruption
    IGNORE = "ignore"                # Filtered noise / duplicate / stale
    CHAT_REPLY = "chat_reply"        # Direct answer to foreground user chat


class ChangeKind(StrEnum):
    CREATED = "created"
    UPDATED = "updated"
    REVERTED = "reverted"            # e.g. 10:00 -> 09:30 -> 10:00 (must still bump rev!)
    CANCELLED = "cancelled"
    REOPENED = "reopened"
    UNCHANGED = "unchanged"          # Exact or semantic duplicate of current active rev
    STALE_IGNORED = "stale_ignored"  # Out-of-order delayed evidence older than current rev
    NOISE_FOLDED = "noise_folded"    # High-frequency low-value ack ("收到", "+1", etc.)
    CONFLICT = "conflict"            # Ambiguous cross-source contradiction


class RecoveryAction(StrEnum):
    NONE = "none"
    RESUME = "resume"
    RESTART = "restart"
    DISCARD = "discard"
    REROUTE = "reroute"
    CORRECT = "correct"


@dataclass(slots=True)
class RecoveryDecision:
    action: RecoveryAction
    reason: str
    updated_system_prompt: str = ""
    updated_user_prompt: str = ""
    latest_matter_rev: int | None = None
    latest_policy_rev: int | None = None


@dataclass(slots=True)
class BackendCapabilities:
    supports_stream_abort: bool = True
    supports_continue_final_message: bool = False
    supports_prefix_cache_stats: bool = False
    supports_guided_json: bool = False
    supports_chat_template_kwargs: bool = False


@dataclass(slots=True)
class RunMetadata:
    run_id: str
    trace_id: str
    policy_mode: str
    concurrency: int
    model_id: str
    backend_kind: str
    git_commit: str = ""
    dataset_hash: str = ""
    config_json: str = "{}"
    started_at_iso: str = ""


@dataclass(slots=True)
class SignalEnvelope:
    """Unified event envelope preserving three monotonic timestamps and evidence provenance."""

    event_id: str
    source: str
    modality: Modality
    observed_text: str
    event_time_ms: int
    ingest_time_ms: int
    ready_time_ms: int
    owner: str = "demo-user"
    scope: str = "group-chat"
    subject: str = ""
    evidence_ref: str = ""
    frame_hash: str = ""
    urgent_hint: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def dedup_key(self) -> str:
        return f"{self.owner}:{self.source}:{self.event_id}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SignalEnvelope:
        ingest = int(raw.get("ingest_time_ms", raw["event_time_ms"]))
        ready = int(raw.get("ready_time_ms", ingest))
        return cls(
            event_id=str(raw["event_id"]),
            source=str(raw["source"]),
            modality=Modality(raw["modality"]),
            observed_text=str(raw.get("observed_text", "")),
            event_time_ms=int(raw["event_time_ms"]),
            ingest_time_ms=ingest,
            ready_time_ms=ready,
            owner=str(raw.get("owner", "demo-user")),
            scope=str(raw.get("scope", "group-chat")),
            subject=str(raw.get("subject", "")),
            evidence_ref=str(raw.get("evidence_ref", "")),
            frame_hash=str(raw.get("frame_hash", "")),
            urgent_hint=bool(raw.get("urgent_hint", False)),
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass(slots=True)
class ChatTurn:
    """Foreground user chat message (either Q&A or live natural-language policy customization)."""

    chat_id: str
    at_ms: int
    text: str
    owner: str = "demo-user"
    deadline_ms: int | None = None
    related_matters: list[str] = field(default_factory=list)
    query_kind: str = "general"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChatTurn:
        return cls(
            chat_id=str(raw["chat_id"]),
            at_ms=int(raw["at_ms"]),
            text=str(raw["text"]),
            owner=str(raw.get("owner", "demo-user")),
            deadline_ms=int(raw["deadline_ms"]) if raw.get("deadline_ms") is not None else None,
            related_matters=list(raw.get("related_matters") or []),
            query_kind=str(raw.get("query_kind", "general")),
        )


@dataclass(slots=True)
class MatterState:
    """Versioned representation of an ongoing user matter (e.g. a group meeting or task)."""

    matter_key: str
    owner: str
    scope: str
    title: str
    rev: int = 1
    scheduled_time: str = ""
    location: str = ""
    status: str = "active"  # active | cancelled
    summary: str = ""
    last_event_time_ms: int = 0
    updated_at_ms: int = 0
    evidence_refs: list[str] = field(default_factory=list)
    history_times: list[str] = field(default_factory=list)
    ack_count: int = 0
    history_locations: list[str] = field(default_factory=list)
    entity_tags: list[str] = field(default_factory=list)
    confidence: float = 1.0
    pending_conflict: str = ""

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "matter_key": self.matter_key,
            "title": self.title,
            "rev": self.rev,
            "scheduled_time": self.scheduled_time,
            "location": self.location,
            "status": self.status,
            "summary": self.summary,
            "pending_conflict": self.pending_conflict,
            "evidence_refs": list(self.evidence_refs[-3:]),
            "ack_count": self.ack_count,
        }


@dataclass(slots=True)
class MatterDelta:
    """Compact LLM-friendly incremental delta produced by MatterReducer."""

    event_id: str
    matter_key: str
    rev: int
    change_kind: ChangeKind
    changed_fields: dict[str, tuple[str, str]]
    previous_summary: str
    new_summary: str
    evidence_ref: str
    event_time_ms: int
    ready_time_ms: int
    scope: str
    kind_tag: str  # e.g. "meeting.time_changed", "meeting.cancelled", "chat.general"
    urgent: bool = False
    needs_model_disambiguation: bool = False
    source_event_ids: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    draft_request_id: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_refs and self.evidence_ref:
            self.evidence_refs = [self.evidence_ref]


@dataclass(slots=True)
class PolicyException:
    kind_prefix: str
    action: ActionRoute
    keywords: list[str] = field(default_factory=list)
    required_polarity: str | None = None
    required_status_cues: list[str] = field(default_factory=list)
    excluded_status_cues: list[str] = field(default_factory=list)
    exclude_keywords: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PolicyRule:
    """Versioned user preference compiled from natural-language Chat customization."""

    policy_rev: int
    owner: str = "demo-user"
    scope: str = "*"
    default_action: ActionRoute = ActionRoute.DIGEST
    exceptions: list[PolicyException] = field(default_factory=list)
    focus_keywords: list[str] = field(default_factory=list)
    created_at_ms: int = 0
    expires_at_ms: int | None = None
    raw_instruction: str = "default"
    excluded_keywords: list[str] = field(default_factory=list)

    def is_active_at(self, now_ms: int) -> bool:
        return self.expires_at_ms is None or now_ms <= self.expires_at_ms


@dataclass(slots=True)
class OutboxEntry:
    """Pending or delivered user-visible output guarded by (matter_rev, policy_rev) checks."""

    delivery_id: str
    owner: str
    matter_key: str
    matter_rev: int
    policy_rev: int
    route: ActionRoute
    content: str
    evidence_refs: list[str]
    trigger_ready_ms: int
    created_ms: int
    delivered_ms: int | None = None
    status: str = "pending"  # pending | delivered | revoked | corrected
    superseded_by_rev: int | None = None
    is_correction: bool = False
    run_id: str = "default"
    idempotency_key: str = ""
    request_id: str = ""

    def __post_init__(self) -> None:
        if not self.idempotency_key:
            self.idempotency_key = self.default_key(self.run_id)

    def default_key(self, run_id: str) -> str:
        return f"{run_id}:{self.owner}:{self.matter_key}:{self.matter_rev}:{self.route.value}"


@dataclass(slots=True)
class UsageRecord:
    """Immutable per-request LLM token and latency accounting record."""

    trace_id: str
    request_id: str
    attempt: int
    purpose: str  # signal_direct | signal_batch | signal_matter | digest | chat_qa | policy_parse
    lane: str     # foreground | background
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    submitted_ms: int
    first_token_ms: int
    done_ms: int
    status: str = "ok"
    run_id: str = "default"
    server_request_id: str = ""
    usage_source: str = "server_reported"
    abort_requested_ms: int | None = None
    stream_closed_ms: int | None = None
    slot_released_ms: int | None = None
    exec_started_ms: int | None = None
    first_meaningful_token_ms: int | None = None
    recovery_action: str = "none"

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def ttft_ms(self) -> int:
        return max(0, self.first_token_ms - self.submitted_ms)
