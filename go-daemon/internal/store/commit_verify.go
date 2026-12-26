package store

import (
	"database/sql"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

// CommitAndVerify publishes only the new entry. Compute its final status under
// the same SQLite write reservation as the revision, revocation and enqueue.
// A retry must not publish (or modify) an existing pending delivery.
func (s *Store) CommitAndVerify(runID string, state *types.MatterState, entry types.OutboxEntry,
	revokeOlderPending bool, latestMatterRev, activePolicyRev int, allowedRoute types.ActionRoute,
	nowMs int64) (inserted bool, revoked int, delivered bool, reason string, err error) {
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

		var scope *string
		var rev int
		err := tx.QueryRow(`SELECT rev, scope FROM matter_revisions
			WHERE run_id=? AND matter_key=? ORDER BY rev DESC LIMIT 1`, runID, entry.MatterKey).Scan(&rev, &scope)
		if err != nil && err != sql.ErrNoRows {
			return err
		}
		latestMatterRev = max(latestMatterRev, rev)
		entry.PolicyRev = activePolicyRev
		entry.Status, entry.DeliveredMs, entry.SupersededByRev = "revoked", nil, nil
		switch {
		case entry.MatterRev < latestMatterRev:
			reason, entry.SupersededByRev = "stale_matter_rev", &latestMatterRev
		case entry.Route != allowedRoute || allowedRoute == types.RouteIgnore || allowedRoute == types.RouteSilentRecord:
			reason = "policy_downgraded"
		default:
			reason, err = checkPolicyAndDuplicate(tx, runID, entry, scope, activePolicyRev, nowMs)
			if err != nil {
				return err
			}
			if reason == "" {
				entry.Status, entry.DeliveredMs = "delivered", &nowMs
				reason = "delivered"
			}
		}
		inserted, err = enqueue(tx, runID, entry)
		if !inserted {
			reason = "duplicate"
		}
		return err
	})
	if err != nil {
		return false, 0, false, "", err
	}
	return inserted, revoked, reason == "delivered", reason, nil
}
