package store

import (
	"cmp"
	"database/sql"
	"encoding/json"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

func jsonStrings(values []string) string {
	if len(values) == 0 {
		return "[]"
	}
	b, _ := json.Marshal(values) // []string has no unsupported JSON values.
	return string(b)
}

func (s *Store) SaveMatterRevision(runID string, state types.MatterState) error {
	_, _, err := s.CommitMatterAndOutbox(runID, &state, nil, false)
	return err
}

func saveRevision(tx *sql.Tx, runID string, m *types.MatterState) error {
	_, err := tx.Exec(`INSERT OR REPLACE INTO matter_revisions (run_id, matter_key, rev, owner,
		scope, title, scheduled_time, location, status, summary, last_event_time_ms,
		updated_at_ms, evidence_json, history_times, history_locations, entity_tags,
		ack_count, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		runID, m.MatterKey, m.Rev, m.Owner, m.Scope, m.Title, m.ScheduledTime, m.Location,
		cmp.Or(m.Status, "active"), m.Summary, m.LastEventTimeMs, m.UpdatedAtMs, jsonStrings(m.EvidenceRefs),
		jsonStrings(m.HistoryTimes), jsonStrings(m.HistoryLocations), jsonStrings(m.EntityTags),
		m.AckCount, m.Confidence)
	return err
}

const revokePending = `UPDATE outbox SET status='revoked', superseded_by_rev=?
	WHERE run_id=? AND matter_key=? AND status='pending' AND matter_rev < ?`

func (s *Store) RevokeStalePending(runID, matterKey string, latestRev int) (int, error) {
	return s.exec(revokePending, latestRev, runID, matterKey, latestRev)
}

const outboxColumns = `run_id, delivery_id, owner, matter_key, matter_rev, policy_rev, route, content,
	evidence_json, trigger_ready_ms, created_ms, delivered_ms, status, superseded_by_rev,
	is_correction, idempotency_key, request_id`

const deliveredLogical = `SELECT 1 FROM outbox WHERE run_id=? AND owner=? AND matter_key=?
	AND matter_rev=? AND route=? AND status='delivered'`

func enqueue(tx *sql.Tx, runID string, e types.OutboxEntry) (bool, error) {
	// Rebind generated keys to the target run, preserving explicit caller keys.
	if e.IdempotencyKey == "" || e.IdempotencyKey == e.DefaultKey(e.RunID) {
		e.IdempotencyKey = e.DefaultKey(runID)
	}
	n, err := affected(tx.Exec(`INSERT INTO outbox (`+outboxColumns+`)
		SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
		WHERE NOT EXISTS (`+deliveredLogical+`) ON CONFLICT DO NOTHING`,
		runID, e.DeliveryID, e.Owner, e.MatterKey, e.MatterRev, e.PolicyRev, e.Route,
		e.Content, jsonStrings(e.EvidenceRefs), e.TriggerReadyMs, e.CreatedMs, e.DeliveredMs,
		cmp.Or(e.Status, "pending"), e.SupersededByRev, e.IsCorrection, e.IdempotencyKey, e.RequestID,
		runID, e.Owner, e.MatterKey, e.MatterRev, e.Route))
	return n != 0, err
}

func (s *Store) CommitMatterAndOutbox(runID string, state *types.MatterState, entry *types.OutboxEntry,
	revokeOlderPending bool) (inserted bool, revoked int, err error) {
	err = s.writeTx(func(tx *sql.Tx) error {
		if state != nil {
			if err := saveRevision(tx, runID, state); err != nil {
				return err
			}
			if revokeOlderPending {
				revoked, err = affected(tx.Exec(revokePending, state.Rev, runID, state.MatterKey, state.Rev))
				if err != nil {
					return err
				}
			}
		}
		if entry != nil {
			inserted, err = enqueue(tx, runID, *entry)
		}
		return err
	})
	if err != nil {
		return false, 0, err
	}
	return inserted, revoked, nil
}

func (s *Store) HasDeliveredEarlierRev(runID, matterKey string, latestRev int) (bool, error) {
	var found bool
	err := s.db.QueryRow(`SELECT EXISTS(SELECT 1 FROM outbox WHERE run_id=? AND matter_key=?
		AND status='delivered' AND route='notify' AND matter_rev < ?)`, runID, matterKey, latestRev).Scan(&found)
	return found, err
}

func (s *Store) HasDeliveredNotify(runID, matterKey string, rev int) (bool, error) {
	var found bool
	err := s.db.QueryRow(`SELECT EXISTS(SELECT 1 FROM outbox WHERE run_id=? AND matter_key=?
		AND status='delivered' AND route='notify' AND matter_rev=?)`, runID, matterKey, rev).Scan(&found)
	return found, err
}

// VerifyAndDeliver holds the write reservation from the first read through
// publication, even when multiple daemon processes share a WAL database.
func (s *Store) VerifyAndDeliver(runID, deliveryID string, latestMatterRev, activePolicyRev int,
	allowedRoute types.ActionRoute, nowMs int64) (ok bool, reason string, err error) {
	err = s.writeTx(func(tx *sql.Tx) error {
		var e types.OutboxEntry
		err := tx.QueryRow(`SELECT status, owner, matter_key, matter_rev, route
			FROM outbox WHERE run_id=? AND delivery_id=?`, runID, deliveryID).
			Scan(&e.Status, &e.Owner, &e.MatterKey, &e.MatterRev, &e.Route)
		if err == sql.ErrNoRows {
			reason = "missing"
			return nil
		}
		if err != nil {
			return err
		}
		if e.Status != "pending" {
			reason = e.Status
			return nil
		}

		var rev int
		var scope *string
		err = tx.QueryRow(`SELECT rev, scope FROM matter_revisions
			WHERE run_id=? AND matter_key=? ORDER BY rev DESC LIMIT 1`, runID, e.MatterKey).Scan(&rev, &scope)
		if err == nil {
			latestMatterRev = max(latestMatterRev, rev)
		} else if err != sql.ErrNoRows {
			return err
		}
		var superseded *int
		switch {
		case e.MatterRev < latestMatterRev:
			reason = "stale_matter_rev"
			superseded = &latestMatterRev
		case e.Route != allowedRoute || allowedRoute == types.RouteIgnore || allowedRoute == types.RouteSilentRecord:
			reason = "policy_downgraded"
		default:
			reason, err = checkPolicyAndDuplicate(tx, runID, e, scope, activePolicyRev, nowMs)
			if err != nil {
				return err
			}
		}
		if reason != "" {
			_, err = tx.Exec(`UPDATE outbox SET status='revoked', superseded_by_rev=?, policy_rev=?
				WHERE run_id=? AND delivery_id=? AND status='pending'`,
				superseded, activePolicyRev, runID, deliveryID)
			return err
		}
		_, err = tx.Exec(`UPDATE outbox SET status='delivered', policy_rev=?, delivered_ms=?
			WHERE run_id=? AND delivery_id=? AND status='pending'`, activePolicyRev, nowMs, runID, deliveryID)
		ok, reason = true, "delivered"
		return err
	})
	if err != nil {
		return false, "", err
	}
	return ok, reason, nil
}

func checkPolicyAndDuplicate(tx *sql.Tx, runID string, e types.OutboxEntry, scope *string,
	activeRev int, nowMs int64) (string, error) {
	var p types.PolicyRule
	err := tx.QueryRow(`SELECT owner, scope, created_at_ms, expires_at_ms FROM policy_revisions
		WHERE run_id=? AND policy_rev=?`, runID, activeRev).Scan(&p.Owner, &p.Scope, &p.CreatedAtMs, &p.ExpiresAtMs)
	if err == sql.ErrNoRows {
		var known bool
		if err := tx.QueryRow("SELECT EXISTS(SELECT 1 FROM policy_revisions WHERE run_id=?)", runID).Scan(&known); err != nil {
			return "", err
		}
		if known {
			return "unknown_policy", nil
		}
	} else if err != nil {
		return "", err
	} else if p.CreatedAtMs > nowMs || !p.IsActiveAt(nowMs) {
		return "policy_expired", nil
	} else if p.Owner != e.Owner || (p.Scope != "*" && (scope == nil || p.Scope != *scope)) {
		return "policy_denied", nil
	}

	var newer, duplicate bool
	err = tx.QueryRow(`SELECT EXISTS(SELECT 1 FROM policy_revisions WHERE run_id=? AND owner=?
		AND scope IN ('*', ?) AND policy_rev > ? AND created_at_ms <= ?
		AND (expires_at_ms IS NULL OR expires_at_ms >= ?)), EXISTS(`+deliveredLogical+`)`,
		runID, e.Owner, scope, activeRev, nowMs, nowMs, runID, e.Owner, e.MatterKey, e.MatterRev, e.Route).
		Scan(&newer, &duplicate)
	if err != nil {
		return "", err
	}
	if newer {
		return "stale_policy_rev", nil
	}
	if duplicate {
		return "duplicate", nil
	}
	return "", nil
}

func (s *Store) ListOutbox(runID string) ([]types.OutboxEntry, error) {
	return queryList(s.db, "SELECT "+outboxColumns+" FROM outbox WHERE run_id=? ORDER BY created_ms, delivery_id",
		func(rows *sql.Rows, e *types.OutboxEntry) error {
			var evidence []byte
			if err := rows.Scan(&e.RunID, &e.DeliveryID, &e.Owner, &e.MatterKey, &e.MatterRev, &e.PolicyRev,
				&e.Route, &e.Content, &evidence, &e.TriggerReadyMs, &e.CreatedMs, &e.DeliveredMs, &e.Status,
				&e.SupersededByRev, &e.IsCorrection, &e.IdempotencyKey, &e.RequestID); err != nil {
				return err
			}
			return json.Unmarshal(evidence, &e.EvidenceRefs)
		}, runID)
}
