package store

import (
	"database/sql"
	"encoding/json"
	"regexp"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

// FilterValidDigestDeltas uses the caller's run-local snapshot. Preserve the
// first position of each key while taking its last valid delta, as in Python.
func (s *Store) FilterValidDigestDeltas(runID string, deltas []types.MatterDelta,
	latestMatters map[string]types.MatterState) []types.MatterDelta {
	valid := []types.MatterDelta{}
	positions := make(map[string]int)
	for _, d := range deltas {
		m, ok := latestMatters[d.MatterKey]
		if !ok || m.Rev != d.Rev || m.Status == "cancelled" || d.ChangeKind == types.ChangeCancelled {
			continue
		}
		if pos, exists := positions[d.MatterKey]; exists {
			valid[pos] = d
		} else {
			positions[d.MatterKey] = len(valid)
			valid = append(valid, d)
		}
	}
	return valid
}

// The Python schema stores a pending conflict as a suffix of the summary.
var pendingConflict = regexp.MustCompile(` \| (低置信新证据提及 .+ 待核实)$`)

// QueryMattersAsOf ranks only visible revisions and checks evidence against
// signals ready for the same owner and scope in the same SQLite snapshot.
func (s *Store) QueryMattersAsOf(runID, owner, scope string, asOfMs int64) ([]types.MatterState, error) {
	return queryList(s.db, `
		WITH visible AS (
			SELECT *, row_number() OVER (PARTITION BY matter_key ORDER BY rev DESC) AS position
			FROM matter_revisions WHERE run_id=? AND owner=? AND scope IN ('*', ?) AND updated_at_ms <= ?
		), refs AS (
			SELECT COALESCE(NULLIF(json_extract(payload_json, '$.evidence_ref'), ''), event_id)
			FROM seen_events WHERE run_id=? AND json_extract(payload_json, '$.owner')=?
				AND json_extract(payload_json, '$.scope') IN ('*', ?) AND ready_time_ms <= ?
		)
		SELECT matter_key, owner, scope, title, rev, scheduled_time, location, status, summary,
			last_event_time_ms, updated_at_ms, ack_count, confidence, history_times, history_locations, entity_tags,
			(SELECT json_group_array(value) FROM json_each(visible.evidence_json) WHERE value IN (SELECT * FROM refs))
		FROM visible WHERE position=1 ORDER BY updated_at_ms DESC, rev DESC, matter_key`,
		scanMatter, runID, owner, scope, asOfMs, runID, owner, scope, asOfMs)
}

func scanMatter(rows *sql.Rows, m *types.MatterState) error {
	var times, locations, tags, evidence []byte
	err := rows.Scan(&m.MatterKey, &m.Owner, &m.Scope, &m.Title, &m.Rev, &m.ScheduledTime,
		&m.Location, &m.Status, &m.Summary, &m.LastEventTimeMs, &m.UpdatedAtMs,
		&m.AckCount, &m.Confidence, &times, &locations, &tags, &evidence)
	if err != nil {
		return err
	}
	if match := pendingConflict.FindStringSubmatch(m.Summary); match != nil {
		m.PendingConflict = match[1]
	}
	for _, field := range []struct {
		data []byte
		dest *[]string
	}{
		{times, &m.HistoryTimes}, {locations, &m.HistoryLocations},
		{tags, &m.EntityTags}, {evidence, &m.EvidenceRefs},
	} {
		if err := json.Unmarshal(field.data, field.dest); err != nil {
			return err
		}
	}
	return nil
}
