package store

import (
	"database/sql"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

const usageColumns = `run_id, request_id, attempt, trace_id, purpose, lane, model_id,
	prompt_tokens, completion_tokens, cached_tokens, submitted_ms, first_token_ms, done_ms,
	status, server_request_id, usage_source, abort_requested_ms, stream_closed_ms,
	slot_released_ms, exec_started_ms, first_meaningful_token_ms, recovery_action`

// An attempt, including a preempted attempt, is its own ledger entry.
func (s *Store) RecordUsage(runID string, rec types.UsageRecord) error {
	r := rec.WithDefaults()
	_, err := s.exec(`INSERT OR REPLACE INTO usage_ledger (`+usageColumns+`)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		runID, r.RequestID, r.Attempt, r.TraceID, r.Purpose, r.Lane, r.ModelID, r.PromptTokens,
		r.CompletionTokens, r.CachedTokens, r.SubmittedMs, r.FirstTokenMs, r.DoneMs, r.Status,
		r.ServerRequestID, r.UsageSource, r.AbortRequestedMs, r.StreamClosedMs, r.SlotReleasedMs,
		r.ExecStartedMs, r.FirstMeaningfulTokenMs, r.RecoveryAction)
	return err
}

func (s *Store) ListUsage(runID string) ([]types.UsageRecord, error) {
	return queryList(s.db, `SELECT `+usageColumns+` FROM usage_ledger WHERE run_id=?
		ORDER BY submitted_ms, request_id, attempt`, func(rows *sql.Rows, r *types.UsageRecord) error {
		return rows.Scan(&r.RunID, &r.RequestID, &r.Attempt, &r.TraceID, &r.Purpose, &r.Lane, &r.ModelID,
			&r.PromptTokens, &r.CompletionTokens, &r.CachedTokens, &r.SubmittedMs, &r.FirstTokenMs,
			&r.DoneMs, &r.Status, &r.ServerRequestID, &r.UsageSource, &r.AbortRequestedMs,
			&r.StreamClosedMs, &r.SlotReleasedMs, &r.ExecStartedMs, &r.FirstMeaningfulTokenMs, &r.RecoveryAction)
	}, runID)
}

type DecisionOpts struct {
	Reason        string
	AtMs          int64
	OpaqueEventID string
	Score         *float64
	TauDrop       *float64
	TauDefer      *float64
	MatterKey     string
	MatterRev     *int
	PolicyRev     *int
}

func (s *Store) RecordDecision(runID, eventID, stage, decision string, opts DecisionOpts) error {
	_, err := s.exec(`INSERT INTO event_decisions (run_id, seq, event_id, opaque_event_id, stage,
		decision, reason, score, tau_drop, tau_defer, matter_key, matter_rev, policy_rev, at_ms)
		SELECT ?, COALESCE(MAX(seq), 0) + 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
		FROM event_decisions WHERE run_id=?`, runID, eventID, opts.OpaqueEventID, stage, decision,
		opts.Reason, opts.Score, opts.TauDrop, opts.TauDefer, opts.MatterKey, opts.MatterRev,
		opts.PolicyRev, opts.AtMs, runID)
	return err
}

func (s *Store) ListDecisions(runID string) ([]types.DecisionRecord, error) {
	return queryList(s.db, `SELECT run_id, seq, COALESCE(event_id,''), COALESCE(opaque_event_id,''),
		COALESCE(stage,''), COALESCE(decision,''), COALESCE(reason,''), score, tau_drop, tau_defer,
		COALESCE(matter_key,''), matter_rev, policy_rev, COALESCE(at_ms,0)
		FROM event_decisions WHERE run_id=? ORDER BY seq`, func(rows *sql.Rows, d *types.DecisionRecord) error {
		return rows.Scan(&d.RunID, &d.Seq, &d.EventID, &d.OpaqueEventID, &d.Stage, &d.Decision,
			&d.Reason, &d.Score, &d.TauDrop, &d.TauDefer, &d.MatterKey, &d.MatterRev, &d.PolicyRev, &d.AtMs)
	}, runID)
}

func (s *Store) RecordOpaqueMapping(runID, alias, kind, rawValue string) error {
	_, err := s.exec("INSERT INTO opaque_mappings (run_id, opaque_id, kind, raw_value) VALUES (?, ?, ?, ?)",
		runID, alias, kind, rawValue)
	return err
}

func (s *Store) ResolveOpaqueMapping(runID, alias string) (string, bool, error) {
	var value string
	err := s.db.QueryRow("SELECT raw_value FROM opaque_mappings WHERE run_id=? AND opaque_id=?",
		runID, alias).Scan(&value)
	if err == sql.ErrNoRows {
		return "", false, nil
	}
	return value, err == nil, err
}
