package store

import (
	"database/sql"
	"fmt"
	"strconv"
	"strings"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

// LatestMatter returns the committed revision, including its local provenance.
// As-of Q&A continues to use QueryMattersAsOf and its evidence visibility checks.
func (s *Store) LatestMatter(runID, key string) (*types.MatterState, error) {
	items, err := queryList(s.db, `SELECT matter_key, owner, scope, title, rev, scheduled_time, location,
		status, summary, last_event_time_ms, updated_at_ms, ack_count, confidence, history_times,
		history_locations, entity_tags, evidence_json FROM matter_revisions
		WHERE run_id=? AND matter_key=? ORDER BY rev DESC LIMIT 1`, scanMatter, runID, key)
	if err != nil || len(items) == 0 {
		return nil, err
	}
	return &items[0], nil
}

// Continue numbering after an explicit resume instead of replacing old ledger rows.
func (s *Store) NextAttempt(runID, requestID string) (int, error) {
	var n int
	err := s.db.QueryRow(`SELECT COALESCE(MAX(attempt),0)+1 FROM usage_ledger
		WHERE run_id=? AND request_id=?`, runID, requestID).Scan(&n)
	return n, err
}

// PromptAliases reuses client-supplied aliases. Allocate missing aliases in the
// same transaction so two slots cannot assign a name to different observations.
func (s *Store) PromptAliases(runID string, events, refs []string) (map[string]string, error) {
	aliases := make(map[string]string)
	err := s.writeTx(func(tx *sql.Tx) error {
		rows, err := tx.Query(`SELECT kind,raw_value,opaque_id FROM opaque_mappings WHERE run_id=?
			UNION ALL SELECT 'ev',event_id,'' FROM seen_events WHERE run_id=?
			UNION ALL SELECT 'ref',json_extract(payload_json,'$.evidence_ref'),'' FROM seen_events WHERE run_id=?
			UNION ALL SELECT 'ref',j.value,'' FROM matter_revisions m,json_each(m.evidence_json) j WHERE m.run_id=?`,
			runID, runID, runID, runID)
		if err != nil {
			return err
		}
		defer rows.Close()
		seq := map[string]int{}
		for rows.Next() {
			var kind, alias string
			var raw sql.NullString
			if err := rows.Scan(&kind, &raw, &alias); err != nil {
				return err
			}
			if alias != "" {
				prefix, num, ok := strings.Cut(alias, "#")
				n, err := strconv.Atoi(num)
				if (prefix == "ev" || prefix == "ref") && ok && err == nil && n > 0 {
					seq[prefix] = max(seq[prefix], n)
					if aliases[raw.String] == "" || prefix == "ref" {
						aliases[raw.String] = alias
					}
					continue
				}
			}
			if kind == "ev" || kind == "event" {
				events = append(events, raw.String)
			} else {
				refs = append(refs, raw.String)
			}
		}
		if err := rows.Err(); err != nil {
			return err
		}
		for _, group := range []struct {
			kind   string
			values []string
		}{{"ev", events}, {"ref", refs}} {
			for _, raw := range group.values {
				// A signal without separate evidence can use the event ID
				// as its reference. Keep both mappings in local provenance.
				if raw == "" || aliases[raw] != "" && (group.kind == "ev" || strings.HasPrefix(aliases[raw], "ref#")) {
					continue
				}
				seq[group.kind]++
				alias := fmt.Sprintf("%s#%03d", group.kind, seq[group.kind])
				if _, err := tx.Exec(`INSERT INTO opaque_mappings(run_id,opaque_id,kind,raw_value)
					VALUES(?,?,?,?)`, runID, alias, group.kind, raw); err != nil {
					return err
				}
				aliases[raw] = alias
			}
		}
		return nil
	})
	return aliases, err
}
