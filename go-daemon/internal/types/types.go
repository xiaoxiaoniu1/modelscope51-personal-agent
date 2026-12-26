// Package types defines the JSON contracts shared with the Python runtime.
package types

import "fmt"

type Modality string

const (
	ModalityAudio  Modality = "audio"
	ModalityImage  Modality = "image"
	ModalitySystem Modality = "system"
	ModalityText   Modality = "text"
)

type ActionRoute string

const (
	RouteNotify       ActionRoute = "notify"
	RouteDigest       ActionRoute = "digest"
	RouteSilentRecord ActionRoute = "silent_record"
	RouteIgnore       ActionRoute = "ignore"
	RouteChatReply    ActionRoute = "chat_reply"
)

type ChangeKind string

const (
	ChangeCreated      ChangeKind = "created"
	ChangeUpdated      ChangeKind = "updated"
	ChangeReverted     ChangeKind = "reverted"
	ChangeCancelled    ChangeKind = "cancelled"
	ChangeReopened     ChangeKind = "reopened"
	ChangeUnchanged    ChangeKind = "unchanged"
	ChangeStaleIgnored ChangeKind = "stale_ignored"
	ChangeNoiseFolded  ChangeKind = "noise_folded"
	ChangeConflict     ChangeKind = "conflict"
)

type RecoveryAction string

const (
	RecoveryNone    RecoveryAction = "none"
	RecoveryResume  RecoveryAction = "resume"
	RecoveryRestart RecoveryAction = "restart"
	RecoveryDiscard RecoveryAction = "discard"
	RecoveryReroute RecoveryAction = "reroute"
	RecoveryCorrect RecoveryAction = "correct"
)

type RecoveryDecision struct {
	Action              RecoveryAction `json:"action"`
	Reason              string         `json:"reason"`
	UpdatedSystemPrompt string         `json:"updated_system_prompt"`
	UpdatedUserPrompt   string         `json:"updated_user_prompt"`
	LatestMatterRev     *int           `json:"latest_matter_rev"`
	LatestPolicyRev     *int           `json:"latest_policy_rev"`
}

type BackendCapabilities struct {
	SupportsStreamAbort          bool `json:"supports_stream_abort"`
	SupportsContinueFinalMessage bool `json:"supports_continue_final_message"`
	SupportsPrefixCacheStats     bool `json:"supports_prefix_cache_stats"`
	SupportsGuidedJSON           bool `json:"supports_guided_json"`
	SupportsChatTemplateKwargs   bool `json:"supports_chat_template_kwargs"`
}

type RunMetadata struct {
	RunID        string `json:"run_id"`
	TraceID      string `json:"trace_id"`
	PolicyMode   string `json:"policy_mode"`
	Concurrency  int    `json:"concurrency"`
	ModelID      string `json:"model_id"`
	BackendKind  string `json:"backend_kind"`
	GitCommit    string `json:"git_commit"`
	DatasetHash  string `json:"dataset_hash"`
	ConfigJSON   string `json:"config_json"`
	StartedAtISO string `json:"started_at_iso"`
}

type SignalEnvelope struct {
	EventID      string         `json:"event_id"`
	Source       string         `json:"source"`
	Modality     Modality       `json:"modality"`
	ObservedText string         `json:"observed_text"`
	EventTimeMs  int64          `json:"event_time_ms"`
	IngestTimeMs int64          `json:"ingest_time_ms"`
	ReadyTimeMs  int64          `json:"ready_time_ms"`
	Owner        string         `json:"owner"`
	Scope        string         `json:"scope"`
	Subject      string         `json:"subject"`
	EvidenceRef  string         `json:"evidence_ref"`
	FrameHash    string         `json:"frame_hash"`
	UrgentHint   bool           `json:"urgent_hint"`
	Metadata     map[string]any `json:"metadata"`
}

func (s SignalEnvelope) DedupKey() string { return s.Owner + ":" + s.Source + ":" + s.EventID }

type MatterState struct {
	MatterKey        string   `json:"matter_key"`
	Owner            string   `json:"owner"`
	Scope            string   `json:"scope"`
	Title            string   `json:"title"`
	Rev              int      `json:"rev"`
	ScheduledTime    string   `json:"scheduled_time"`
	Location         string   `json:"location"`
	Status           string   `json:"status"`
	Summary          string   `json:"summary"`
	LastEventTimeMs  int64    `json:"last_event_time_ms"`
	UpdatedAtMs      int64    `json:"updated_at_ms"`
	EvidenceRefs     []string `json:"evidence_refs"`
	HistoryTimes     []string `json:"history_times"`
	AckCount         int      `json:"ack_count"`
	HistoryLocations []string `json:"history_locations"`
	EntityTags       []string `json:"entity_tags"`
	Confidence       float64  `json:"confidence"`
	PendingConflict  string   `json:"pending_conflict"`
}

type MatterDelta struct {
	EventID                  string               `json:"event_id"`
	MatterKey                string               `json:"matter_key"`
	Rev                      int                  `json:"rev"`
	ChangeKind               ChangeKind           `json:"change_kind"`
	ChangedFields            map[string][2]string `json:"changed_fields"`
	PreviousSummary          string               `json:"previous_summary"`
	NewSummary               string               `json:"new_summary"`
	EvidenceRef              string               `json:"evidence_ref"`
	EventTimeMs              int64                `json:"event_time_ms"`
	ReadyTimeMs              int64                `json:"ready_time_ms"`
	Scope                    string               `json:"scope"`
	KindTag                  string               `json:"kind_tag"`
	Urgent                   bool                 `json:"urgent"`
	NeedsModelDisambiguation bool                 `json:"needs_model_disambiguation"`
	SourceEventIDs           []string             `json:"source_event_ids"`
	EvidenceRefs             []string             `json:"evidence_refs"`
	DraftRequestID           string               `json:"draft_request_id"`
}

type PolicyException struct {
	KindPrefix         string      `json:"kind_prefix"`
	Action             ActionRoute `json:"action"`
	Keywords           []string    `json:"keywords"`
	RequiredPolarity   string      `json:"required_polarity"`
	RequiredStatusCues []string    `json:"required_status_cues"`
	ExcludedStatusCues []string    `json:"excluded_status_cues"`
	ExcludeKeywords    []string    `json:"exclude_keywords"`
}

type PolicyRule struct {
	PolicyRev        int               `json:"policy_rev"`
	Owner            string            `json:"owner"`
	Scope            string            `json:"scope"`
	DefaultAction    ActionRoute       `json:"default_action"`
	Exceptions       []PolicyException `json:"exceptions"`
	FocusKeywords    []string          `json:"focus_keywords"`
	CreatedAtMs      int64             `json:"created_at_ms"`
	ExpiresAtMs      *int64            `json:"expires_at_ms"`
	RawInstruction   string            `json:"raw_instruction"`
	ExcludedKeywords []string          `json:"excluded_keywords"`
}

func (p PolicyRule) IsActiveAt(nowMs int64) bool {
	return p.ExpiresAtMs == nil || nowMs <= *p.ExpiresAtMs
}

type OutboxEntry struct {
	DeliveryID      string      `json:"delivery_id"`
	Owner           string      `json:"owner"`
	MatterKey       string      `json:"matter_key"`
	MatterRev       int         `json:"matter_rev"`
	PolicyRev       int         `json:"policy_rev"`
	Route           ActionRoute `json:"route"`
	Content         string      `json:"content"`
	EvidenceRefs    []string    `json:"evidence_refs"`
	TriggerReadyMs  int64       `json:"trigger_ready_ms"`
	CreatedMs       int64       `json:"created_ms"`
	DeliveredMs     *int64      `json:"delivered_ms"`
	Status          string      `json:"status"`
	SupersededByRev *int        `json:"superseded_by_rev"`
	IsCorrection    bool        `json:"is_correction"`
	RunID           string      `json:"run_id"`
	IdempotencyKey  string      `json:"idempotency_key"`
	RequestID       string      `json:"request_id"`
}

func (e OutboxEntry) DefaultKey(runID string) string {
	return fmt.Sprintf("%s:%s:%s:%d:%s", runID, e.Owner, e.MatterKey, e.MatterRev, e.Route)
}

type UsageRecord struct {
	TraceID                string         `json:"trace_id"`
	RequestID              string         `json:"request_id"`
	Attempt                int            `json:"attempt"`
	Purpose                string         `json:"purpose"`
	Lane                   string         `json:"lane"`
	ModelID                string         `json:"model_id"`
	PromptTokens           int            `json:"prompt_tokens"`
	CompletionTokens       int            `json:"completion_tokens"`
	CachedTokens           int            `json:"cached_tokens"`
	SubmittedMs            int64          `json:"submitted_ms"`
	FirstTokenMs           int64          `json:"first_token_ms"`
	DoneMs                 int64          `json:"done_ms"`
	Status                 string         `json:"status"`
	RunID                  string         `json:"run_id"`
	ServerRequestID        string         `json:"server_request_id"`
	UsageSource            string         `json:"usage_source"`
	AbortRequestedMs       *int64         `json:"abort_requested_ms"`
	StreamClosedMs         *int64         `json:"stream_closed_ms"`
	SlotReleasedMs         *int64         `json:"slot_released_ms"`
	ExecStartedMs          *int64         `json:"exec_started_ms"`
	FirstMeaningfulTokenMs *int64         `json:"first_meaningful_token_ms"`
	RecoveryAction         RecoveryAction `json:"recovery_action"`
}

func (r UsageRecord) UncachedPromptTokens() int { return max(0, r.PromptTokens-r.CachedTokens) }
func (r UsageRecord) TotalTokens() int          { return r.PromptTokens + r.CompletionTokens }
func (r UsageRecord) TTFTMs() int64             { return max(0, r.FirstTokenMs-r.SubmittedMs) }

type DecisionRecord struct {
	RunID         string   `json:"run_id"`
	Seq           int      `json:"seq"`
	EventID       string   `json:"event_id"`
	OpaqueEventID string   `json:"opaque_event_id"`
	Stage         string   `json:"stage"`
	Decision      string   `json:"decision"`
	Reason        string   `json:"reason"`
	Score         *float64 `json:"score"`
	TauDrop       *float64 `json:"tau_drop"`
	TauDefer      *float64 `json:"tau_defer"`
	MatterKey     string   `json:"matter_key"`
	MatterRev     *int     `json:"matter_rev"`
	PolicyRev     *int     `json:"policy_rev"`
	AtMs          int64    `json:"at_ms"`
}

type GatewayPreemptionStats struct {
	PreemptionsTriggered int `json:"preemptions_triggered"`
	ResumesCompleted     int `json:"resumes_completed"`
	RestartsCompleted    int `json:"restarts_completed"`
	DiscardsCompleted    int `json:"discards_completed"`
	ReroutesCompleted    int `json:"reroutes_completed"`
	CorrectionsTriggered int `json:"corrections_triggered"`
	CacheMissFallbacks   int `json:"cache_miss_fallbacks"`
	IncompleteAborts     int `json:"incomplete_aborts"`
	CachedTokensOnResume int `json:"cached_tokens_on_resume"`
	TotalCachedTokens    int `json:"total_cached_tokens"`
	SlotEntryDiscards    int `json:"slot_entry_discards"`
	SlotEntryReroutes    int `json:"slot_entry_reroutes"`
	SlotEntryRebuilds    int `json:"slot_entry_rebuilds"`
}
