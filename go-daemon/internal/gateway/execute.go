package gateway

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

// Execute preserves the original wait age across retries. Only actual calls to
// Generate create ledger rows, even when a validator ends a preempted request.
func (g *PriorityModelGateway) Execute(ctx context.Context, req GenerationRequest) (res GenerationResult, err error) {
	if req.RequestID == "" || req.MaxTokens < 1 || (req.Lane != "background" && req.Lane != "foreground") {
		return res, fmt.Errorf("%w: require request_id, positive max_tokens and foreground or background lane", ErrInvalidRequest)
	}
	if err = ctx.Err(); err != nil {
		return res, err
	}
	since := g.cfg.NowMs()
	g.mu.Lock()
	if g.inFlight[req.RequestID] {
		g.mu.Unlock()
		return res, fmt.Errorf("%w: request_id already active", ErrInvalidRequest)
	}
	g.inFlight[req.RequestID] = true
	g.mu.Unlock()
	defer func() {
		if req.ValidateAgainstStore && (err != nil || res.Incomplete || res.DiscardedOrRerouted) {
			g.stateMu.Lock()
			if g.dispatchedOwner[req.BoundMatterKey].requestID == req.RequestID {
				delete(g.dispatchedOwner, req.BoundMatterKey)
			}
			g.stateMu.Unlock()
		}
		g.mu.Lock()
		delete(g.inFlight, req.RequestID)
		g.mu.Unlock()
	}()
	firstAttempt, err := g.store.NextAttempt(g.cfg.RunID, req.RequestID)
	if err != nil {
		return res, err
	}
	if g.cfg.PolicyMode == "direct" {
		req.RespectPriority = false
	}
	if !g.caps.SupportsStreamAbort && req.Lane == "background" {
		req.MaxTokens = min(req.MaxTokens, 96)
	}
	slack := req.SlackMs
	if req.DeadlineMs != nil {
		slack = *req.DeadlineMs - since
	}
	slack -= g.estimator.PredictMs(EstimateTokens(req.SystemPrompt)+EstimateTokens(req.UserPrompt), min(req.MaxTokens, 64))
	var last *PreemptedStreamError
	var attempts []types.UsageRecord
	submitted := since
	for count := 0; ; count++ {
		w, err := g.acquire(ctx, req, since, slack)
		if err != nil {
			return res, err
		}
		res, last, err = g.runSlot(ctx, w, &req, submitted, firstAttempt+count, count, last)
		// A rejected retry returns the last partial usage again. Only report
		// attempts that ran, including the one that yielded the slot.
		if !res.DiscardedOrRerouted && (count > 0 || last != nil) {
			attempts = append(attempts, res.Usage)
		}
		if err != nil || last == nil {
			res.Attempts = attempts
			return res, err
		}
		submitted = g.cfg.NowMs()
	}
}

func (g *PriorityModelGateway) decide(req *GenerationRequest, last *PreemptedStreamError, now int64) (types.RecoveryDecision, error) {
	g.mu.Lock()
	mode, check := g.cfg.PreemptMode, g.cfg.EnableSlotEntryFreshness
	g.mu.Unlock()
	initial := last == nil
	d := types.RecoveryDecision{Action: types.RecoveryNone}
	if initial && !check {
		return d, nil
	}
	partial := ""
	if !initial {
		partial = last.PartialText
		if mode == "none" || mode == "abort_restart" {
			d.Action = types.RecoveryRestart
			return d, nil
		}
	}
	d.Action = types.RecoveryResume
	if initial || mode == "version_aware_resume" {
		switch {
		case req.HardExpiresAtMs != nil && now > *req.HardExpiresAtMs:
			d.Action = types.RecoveryDiscard
		case req.ValidateAgainstStore && req.BoundMatterKey != "":
			var err error
			d, err = g.validateStore(req, now)
			if err != nil {
				return d, err
			}
			// Let the runtime update its mutable evidence and digest buffers at
			// admission. A callback cannot revive a store-rejected generation.
			if req.Validator != nil {
				live := req.Validator(*req, partial, now)
				if d.Action != types.RecoveryDiscard && d.Action != types.RecoveryReroute && live.Action != types.RecoveryResume {
					d = live
				}
			}
		case req.Validator != nil:
			d = req.Validator(*req, partial, now)
		case !initial && req.DeadlineMs != nil && now > *req.DeadlineMs:
			d.Action = types.RecoveryDiscard
		}
	}
	if d.Action == types.RecoveryResume {
		if initial {
			d.Action = types.RecoveryNone
		} else if req.JSONSchema != nil || !g.caps.SupportsContinueFinalMessage || !req.AllowPrefixResume || strings.TrimSpace(partial) == "" {
			d.Action = types.RecoveryRestart
		}
	}
	return d, nil
}

func (g *PriorityModelGateway) runSlot(ctx context.Context, w *waiter, req *GenerationRequest, submitted int64,
	attempt, count int, last *PreemptedStreamError) (res GenerationResult, retry *PreemptedStreamError, err error) {
	var ran bool
	prefix := ""
	defer func() {
		g.mu.Lock()
		g.releaseLocked(w)
		if ran {
			released := g.cfg.NowMs()
			res.Usage.SlotReleasedMs = &released
			g.stats.TotalCachedTokens += res.Usage.CachedTokens
			if prefix != "" {
				g.stats.CachedTokensOnResume += res.Usage.CachedTokens
			}
		}
		g.mu.Unlock()
		if ran {
			if retry != nil {
				retry.PartialUsage = res.Usage
			}
			if saveErr := g.store.RecordUsage(g.cfg.RunID, res.Usage); saveErr != nil {
				err = errors.Join(err, saveErr)
			}
		}
	}()
	if err = ctx.Err(); err != nil {
		return res, nil, err
	}
	d, err := g.decide(req, last, g.cfg.NowMs())
	if err != nil {
		return res, nil, err
	}
	if err = ctx.Err(); err != nil {
		return res, nil, err
	}
	switch d.Action {
	case types.RecoveryDiscard, types.RecoveryReroute:
		g.recordSkip(d.Action, last == nil)
		res.DiscardedOrRerouted = true
		if last != nil {
			res.Usage = last.PartialUsage
		} else {
			t := g.cfg.NowMs()
			res.Usage = types.UsageRecord{RequestID: req.RequestID, TraceID: req.TraceID, RunID: g.cfg.RunID, ModelID: ModelName(g.backend),
				Purpose: req.Purpose, Lane: req.Lane, Status: "skipped_before_exec", RecoveryAction: d.Action,
				SubmittedMs: submitted, FirstTokenMs: t, DoneMs: t, ExecStartedMs: &t, SlotReleasedMs: &t}
		}
	case types.RecoveryResume:
		prefix = last.PartialText
	case types.RecoveryRestart, types.RecoveryCorrect:
		g.mu.Lock()
		if last == nil {
			g.stats.SlotEntryRebuilds++
		}
		if d.Action == types.RecoveryCorrect {
			g.stats.CorrectionsTriggered++
		}
		g.mu.Unlock()
		if d.UpdatedSystemPrompt != "" {
			req.SystemPrompt = d.UpdatedSystemPrompt
		}
		if d.UpdatedUserPrompt != "" {
			req.UserPrompt = d.UpdatedUserPrompt
		}
		if d.LatestMatterRev != nil {
			req.BoundMatterRev = d.LatestMatterRev
		}
		if d.LatestPolicyRev != nil {
			req.BoundPolicyRev = d.LatestPolicyRev
		}
	case types.RecoveryNone:
	default:
		return res, nil, fmt.Errorf("%w: unknown recovery action %q", ErrInvalidRequest, d.Action)
	}
	res.BoundMatterRev, res.BoundPolicyRev = req.BoundMatterRev, req.BoundPolicyRev
	res.Delta, res.DigestItems = req.Delta, req.DigestItems
	res.PreemptCount, res.RecoveryAction = count, d.Action
	if res.DiscardedOrRerouted {
		return res, nil, nil
	}

	// A custom validator can commit new aliases while it rebuilds a prompt.
	aliases, err := g.promptAliases(req)
	if err != nil {
		return res, nil, err
	}
	req.SystemPrompt = redact(req.SystemPrompt, aliases)
	req.UserPrompt = redact(req.UserPrompt, aliases)
	prefix = redact(prefix, aliases)
	started := g.cfg.NowMs()
	ran = true
	out, err := g.backend.Generate(ctx, *req, submitted, g.cfg.NowMs, w.abort, prefix, attempt)
	if errors.As(err, &retry) {
		res.Usage = retry.PartialUsage
		res.PreemptCount++
		err = nil
	} else {
		res.Text, res.Usage, res.Incomplete = out.Text, out.Usage, out.Incomplete
	}
	u := &res.Usage
	u.RunID, u.RequestID, u.Attempt = g.cfg.RunID, req.RequestID, attempt
	u.ExecStartedMs, u.RecoveryAction = &started, d.Action
	if ctx.Err() != nil {
		u.Status = "cancelled"
		return res, nil, ctx.Err()
	}
	if err != nil {
		u.Status = "error"
		return res, nil, err
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if retry != nil {
		if res.PreemptCount > g.cfg.MaxPreemptAttempts {
			g.stats.IncompleteAborts++
			u.Status = "incomplete_aborted"
			res.Incomplete = true
			return res, nil, nil
		}
		return res, retry, nil
	}
	g.estimator.Observe(*u, started)
	if prefix != "" {
		res.WasPreemptedAndResumed = true
		g.stats.ResumesCompleted++
		if u.CachedTokens == 0 {
			g.stats.CacheMissFallbacks++
		}
	} else if count > 0 {
		g.stats.RestartsCompleted++
	}
	return res, nil, nil
}

func (g *PriorityModelGateway) recordSkip(action types.RecoveryAction, initial bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	switch {
	case initial && action == types.RecoveryDiscard:
		g.stats.SlotEntryDiscards++
	case initial:
		g.stats.SlotEntryReroutes++
	case action == types.RecoveryDiscard:
		g.stats.DiscardsCompleted++
	default:
		g.stats.ReroutesCompleted++
	}
}
