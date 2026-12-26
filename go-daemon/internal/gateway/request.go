// Package gateway schedules inference attempts and accounts for work per run.
package gateway

import (
	"errors"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

var ErrInvalidRequest = errors.New("invalid generation request")

type GenerationRequest struct {
	RequestID         string         `json:"request_id"`
	TraceID           string         `json:"trace_id"`
	Purpose           string         `json:"purpose"`
	Lane              string         `json:"lane"`
	SystemPrompt      string         `json:"system_prompt"`
	UserPrompt        string         `json:"user_prompt"`
	MaxTokens         int            `json:"max_tokens"`
	Temperature       float64        `json:"temperature"`
	JSONSchema        map[string]any `json:"json_schema"`
	Preemptible       bool           `json:"preemptible"`
	BoundMatterKey    string         `json:"bound_matter_key"`
	BoundMatterRev    *int           `json:"bound_matter_rev"`
	BoundPolicyRev    *int           `json:"bound_policy_rev"`
	DeadlineMs        *int64         `json:"deadline_ms"`
	AllowPrefixResume bool           `json:"allow_prefix_resume"`
	HardExpiresAtMs   *int64         `json:"hard_expires_at_ms"`

	BatchID               string                                                        `json:"batch_id"`
	PriorityRank          int                                                           `json:"priority_rank"`
	SlackMs               int64                                                         `json:"slack_ms"`
	RespectPriority       bool                                                          `json:"respect_priority"`
	ValidateAgainstStore  bool                                                          `json:"validate_against_store"`
	Delta                 *types.MatterDelta                                            `json:"delta,omitempty"`
	DigestItems           []types.MatterDelta                                           `json:"digest_items,omitempty"`
	InteractiveValidation bool                                                          `json:"interactive_validation,omitempty"`
	Validator             func(GenerationRequest, string, int64) types.RecoveryDecision `json:"-"`
}

// DefaultRequest is the starting value for JSON decoding. In particular,
// an explicitly false preemptible or allow_prefix_resume must survive decoding.
func DefaultRequest() GenerationRequest {
	return GenerationRequest{MaxTokens: 128, Preemptible: true, AllowPrefixResume: true,
		RespectPriority: true, PriorityRank: -1, Lane: "background"}
}

type GenerationResult struct {
	Text                   string               `json:"text"`
	Usage                  types.UsageRecord    `json:"usage"`
	Attempts               []types.UsageRecord  `json:"attempts,omitempty"`
	WasPreemptedAndResumed bool                 `json:"was_preempted_and_resumed"`
	PreemptCount           int                  `json:"preempt_count"`
	RecoveryAction         types.RecoveryAction `json:"recovery_action"`
	Incomplete             bool                 `json:"incomplete"`
	DiscardedOrRerouted    bool                 `json:"discarded_or_rerouted"`
	BoundPolicyRev         *int                 `json:"bound_policy_rev"`
	BoundMatterRev         *int                 `json:"bound_matter_rev,omitempty"`
	Delta                  *types.MatterDelta   `json:"delta,omitempty"`
	DigestItems            []types.MatterDelta  `json:"digest_items,omitempty"`
}
