package store

import (
	"database/sql"
	"fmt"
	"slices"
	"strings"
)

// Keep the column definitions in sync with pa.store._TABLES. Create runs
// first so each legacy table can register its audit rows under one run.
var tables = []struct{ name, columns string }{
	{"runs", `
		run_id TEXT NOT NULL PRIMARY KEY, trace_id TEXT NOT NULL DEFAULT '',
		policy_mode TEXT NOT NULL DEFAULT '', concurrency INTEGER, model_id TEXT NOT NULL DEFAULT '',
		backend_kind TEXT NOT NULL DEFAULT '', session_mode TEXT NOT NULL,
		git_commit TEXT NOT NULL DEFAULT '', dataset_hash TEXT NOT NULL DEFAULT '',
		config_json TEXT NOT NULL DEFAULT '{}', created_at_ms INTEGER NOT NULL,
		started_at_iso TEXT NOT NULL DEFAULT ''`},
	{"seen_events", `
		run_id TEXT NOT NULL, dedup_key TEXT NOT NULL, event_id TEXT NOT NULL,
		source TEXT NOT NULL, modality TEXT NOT NULL, event_time_ms INTEGER NOT NULL,
		ingest_time_ms INTEGER NOT NULL, ready_time_ms INTEGER NOT NULL, payload_json TEXT NOT NULL,
		PRIMARY KEY (run_id, dedup_key)`},
	{"matter_revisions", `
		run_id TEXT NOT NULL, matter_key TEXT NOT NULL, rev INTEGER NOT NULL,
		owner TEXT NOT NULL, scope TEXT NOT NULL, title TEXT NOT NULL,
		scheduled_time TEXT NOT NULL, location TEXT NOT NULL, status TEXT NOT NULL,
		summary TEXT NOT NULL, last_event_time_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL,
		evidence_json TEXT NOT NULL, history_times TEXT NOT NULL DEFAULT '[]',
		history_locations TEXT NOT NULL DEFAULT '[]', entity_tags TEXT NOT NULL DEFAULT '[]',
		ack_count INTEGER NOT NULL DEFAULT 0, confidence REAL NOT NULL DEFAULT 1,
		PRIMARY KEY (run_id, matter_key, rev)`},
	{"policy_revisions", `
		run_id TEXT NOT NULL, policy_rev INTEGER NOT NULL, owner TEXT NOT NULL,
		scope TEXT NOT NULL, default_action TEXT NOT NULL, created_at_ms INTEGER NOT NULL,
		expires_at_ms INTEGER, raw_instruction TEXT NOT NULL, rule_json TEXT NOT NULL,
		PRIMARY KEY (run_id, policy_rev)`},
	{"outbox", `
		run_id TEXT NOT NULL, delivery_id TEXT NOT NULL, owner TEXT NOT NULL,
		matter_key TEXT NOT NULL, matter_rev INTEGER NOT NULL, policy_rev INTEGER NOT NULL,
		route TEXT NOT NULL, content TEXT NOT NULL, evidence_json TEXT NOT NULL,
		trigger_ready_ms INTEGER NOT NULL, created_ms INTEGER NOT NULL, delivered_ms INTEGER,
		status TEXT NOT NULL, superseded_by_rev INTEGER, is_correction INTEGER NOT NULL DEFAULT 0,
		idempotency_key TEXT NOT NULL DEFAULT '', request_id TEXT NOT NULL DEFAULT '',
		PRIMARY KEY (run_id, delivery_id)`},
	{"usage_ledger", `
		run_id TEXT NOT NULL, request_id TEXT NOT NULL, attempt INTEGER NOT NULL,
		trace_id TEXT NOT NULL, purpose TEXT NOT NULL, lane TEXT NOT NULL, model_id TEXT NOT NULL,
		prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL, cached_tokens INTEGER NOT NULL,
		submitted_ms INTEGER NOT NULL, first_token_ms INTEGER NOT NULL, done_ms INTEGER NOT NULL,
		status TEXT NOT NULL, server_request_id TEXT NOT NULL DEFAULT '',
		usage_source TEXT NOT NULL DEFAULT 'server_reported', abort_requested_ms INTEGER,
		stream_closed_ms INTEGER, slot_released_ms INTEGER, exec_started_ms INTEGER,
		first_meaningful_token_ms INTEGER, recovery_action TEXT NOT NULL DEFAULT 'none',
		PRIMARY KEY (run_id, request_id, attempt)`},
	{"event_decisions", `
		run_id TEXT NOT NULL, seq INTEGER NOT NULL, event_id TEXT, opaque_event_id TEXT,
		stage TEXT, decision TEXT, reason TEXT, score REAL, tau_drop REAL, tau_defer REAL,
		matter_key TEXT, matter_rev INTEGER, policy_rev INTEGER, at_ms INTEGER,
		PRIMARY KEY (run_id, seq)`},
	{"opaque_mappings", `
		run_id TEXT NOT NULL, opaque_id TEXT NOT NULL, kind TEXT NOT NULL, raw_value TEXT NOT NULL,
		PRIMARY KEY (run_id, opaque_id)`},
}

func initSchema(tx *sql.Tx) error {
	for _, t := range tables {
		if err := migrateTable(tx, t.name, t.columns); err != nil {
			return fmt.Errorf("migrate %s: %w", t.name, err)
		}
	}
	_, err := tx.Exec(`
		CREATE INDEX IF NOT EXISTS idx_outbox_run_matter
			ON outbox (run_id, matter_key, matter_rev, route, status);
		CREATE UNIQUE INDEX IF NOT EXISTS idx_outbox_idemp
			ON outbox (run_id, idempotency_key) WHERE idempotency_key != '';
		CREATE INDEX IF NOT EXISTS idx_decisions_run_event
			ON event_decisions (run_id, event_id);`)
	return err
}

func migrateTable(tx *sql.Tx, name, definition string) error {
	rows, err := tx.Query("SELECT name FROM pragma_table_info(?)", name)
	if err != nil {
		return err
	}
	defer rows.Close()
	var cols []string
	for rows.Next() {
		var col string
		if err := rows.Scan(&col); err != nil {
			return err
		}
		cols = append(cols, col)
	}
	if err := rows.Err(); err != nil {
		return err
	}
	if slices.Contains(cols, "run_id") {
		if name == "outbox" && !slices.Contains(cols, "request_id") {
			_, err = tx.Exec("ALTER TABLE outbox ADD COLUMN request_id TEXT NOT NULL DEFAULT ''")
		}
		return err
	}
	if len(cols) > 0 {
		if _, err := tx.Exec("ALTER TABLE " + name + " RENAME TO v1_" + name); err != nil {
			return err
		}
	}
	if _, err := tx.Exec("CREATE TABLE IF NOT EXISTS " + name + " (" + definition + ")"); err != nil {
		return err
	}
	if len(cols) == 0 {
		return nil
	}

	// Only the table name comes from our fixed schema. Quote identifiers
	// from the old database and roll the whole migration back on failure.
	for i, col := range cols {
		cols[i] = `"` + strings.ReplaceAll(col, `"`, `""`) + `"`
	}
	names := strings.Join(cols, ", ")
	_, err = tx.Exec(fmt.Sprintf(`
		INSERT INTO %[1]s (run_id, %[2]s) SELECT 'legacy', %[2]s FROM v1_%[1]s;
		INSERT OR IGNORE INTO runs (run_id, session_mode, created_at_ms) VALUES ('legacy', 'legacy', 0);
		DROP TABLE v1_%[1]s;`, name, names))
	return err
}
