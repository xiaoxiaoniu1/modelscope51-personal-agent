// Package store persists run-scoped state, deliveries and audit records.
package store

import (
	"cmp"
	"crypto/rand"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"sync"
	"time"

	_ "github.com/mattn/go-sqlite3"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

type Store struct {
	db           *sql.DB
	writeMu      sync.Mutex
	defaultRunID string
}

func Open(path string) (*Store, error) {
	// DSN options apply to every connection, including new pool members.
	dsn := path
	if path != ":memory:" {
		abs, err := filepath.Abs(path)
		if err != nil {
			return nil, err
		}
		if err := os.MkdirAll(filepath.Dir(abs), 0755); err != nil {
			return nil, err
		}
		dsn = (&url.URL{Scheme: "file", Path: abs}).String()
	}
	dsn += "?_synchronous=NORMAL&_foreign_keys=on&_busy_timeout=5000&_txlock=immediate"
	if path != ":memory:" {
		dsn += "&_journal_mode=WAL"
	}
	db, err := sql.Open("sqlite3", dsn)
	if err != nil {
		return nil, err
	}
	if path == ":memory:" {
		db.SetMaxOpenConns(1)
	}
	s := &Store{db: db}
	if err := s.writeTx(initSchema); err != nil {
		db.Close()
		return nil, err
	}
	return s, nil
}

func (s *Store) Close() error { return s.db.Close() }

// BEGIN IMMEDIATE also serializes read/check/write with other SQLite writers.
func (s *Store) writeTx(fn func(*sql.Tx) error) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err := fn(tx); err != nil {
		return err
	}
	return tx.Commit()
}

func (s *Store) exec(query string, args ...any) (int, error) {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	return affected(s.db.Exec(query, args...))
}

func affected(res sql.Result, err error) (int, error) {
	if err != nil {
		return 0, err
	}
	n, err := res.RowsAffected()
	return int(n), err
}

func queryList[T any](db *sql.DB, query string, scan func(*sql.Rows, *T) error, args ...any) ([]T, error) {
	rows, err := db.Query(query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []T{}
	for rows.Next() {
		var item T
		if err := scan(rows, &item); err != nil {
			return nil, err
		}
		out = append(out, item)
	}
	return out, rows.Err()
}

// DefaultRunID reports the most recently initialized run. Operations always
// use their explicit run ID, even while another goroutine initializes a run.
func (s *Store) DefaultRunID() string {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	return s.defaultRunID
}

func (s *Store) InitRun(runID, sessionMode string) (string, error) {
	switch sessionMode {
	case "", "fresh":
		sessionMode = "fresh"
		var id [6]byte
		if _, err := rand.Read(id[:]); err != nil {
			return "", err
		}
		runID = fmt.Sprintf("run-%x", id)
	case "resume":
		if runID == "" {
			return "", errors.New("resume requires an explicit run_id")
		}
	case "persistent":
		runID = cmp.Or(runID, "persistent-default")
	default:
		return "", fmt.Errorf("unknown session mode %q", sessionMode)
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	n, err := affected(s.db.Exec(`INSERT INTO runs (run_id, session_mode, created_at_ms)
		VALUES (?, ?, ?) ON CONFLICT(run_id) DO NOTHING`, runID, sessionMode, time.Now().UnixMilli()))
	if err != nil {
		return "", err
	}
	if n == 0 && sessionMode == "fresh" {
		return "", errors.New("fresh run_id already exists")
	}
	s.defaultRunID = runID
	return runID, nil
}

func (s *Store) SaveRunMetadata(m types.RunMetadata) error {
	n, err := s.exec(`UPDATE runs SET trace_id=?, policy_mode=?, concurrency=?, model_id=?,
		backend_kind=?, git_commit=?, dataset_hash=?, config_json=?, started_at_iso=? WHERE run_id=?`,
		m.TraceID, m.PolicyMode, m.Concurrency, m.ModelID, m.BackendKind, m.GitCommit,
		m.DatasetHash, cmp.Or(m.ConfigJSON, "{}"), m.StartedAtISO, m.RunID)
	if err == nil && n == 0 {
		return sql.ErrNoRows
	}
	return err
}

const selectRuns = `SELECT run_id, trace_id, policy_mode, COALESCE(concurrency, 0), model_id,
	backend_kind, git_commit, dataset_hash, config_json, started_at_iso FROM runs`

func scanRun(rows *sql.Rows, m *types.RunMetadata) error {
	return rows.Scan(&m.RunID, &m.TraceID, &m.PolicyMode, &m.Concurrency, &m.ModelID,
		&m.BackendKind, &m.GitCommit, &m.DatasetHash, &m.ConfigJSON, &m.StartedAtISO)
}

func (s *Store) GetRunMetadata(runID string) (*types.RunMetadata, error) {
	runs, err := queryList(s.db, selectRuns+" WHERE run_id=?", scanRun, runID)
	if err != nil || len(runs) == 0 {
		return nil, err
	}
	return &runs[0], nil
}

func (s *Store) ListAllRuns() ([]types.RunMetadata, error) {
	return queryList(s.db, selectRuns+" ORDER BY created_at_ms, rowid", scanRun)
}

func (s *Store) RecordEventIfNew(runID string, env types.SignalEnvelope) (bool, error) {
	env = env.WithDefaults()
	payload, err := json.Marshal(env)
	if err != nil {
		return false, err
	}
	n, err := s.exec(`INSERT INTO seen_events (run_id, dedup_key, event_id, source, modality,
		event_time_ms, ingest_time_ms, ready_time_ms, payload_json)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, dedup_key) DO NOTHING`,
		runID, env.DedupKey(), env.EventID, env.Source, env.Modality, env.EventTimeMs,
		env.IngestTimeMs, env.ReadyTimeMs, string(payload))
	return n != 0, err
}

func (s *Store) SavePolicy(runID string, rule types.PolicyRule) error {
	rule = rule.WithDefaults()
	payload, err := json.Marshal(rule)
	if err != nil {
		return err
	}
	_, err = s.exec(`INSERT OR REPLACE INTO policy_revisions (run_id, policy_rev, owner, scope,
		default_action, created_at_ms, expires_at_ms, raw_instruction, rule_json)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`, runID, rule.PolicyRev, rule.Owner, rule.Scope,
		rule.DefaultAction, rule.CreatedAtMs, rule.ExpiresAtMs, rule.RawInstruction, string(payload))
	return err
}

func (s *Store) ListPolicies(runID string) ([]types.PolicyRule, error) {
	return queryList(s.db, "SELECT rule_json FROM policy_revisions WHERE run_id=? ORDER BY policy_rev",
		func(rows *sql.Rows, p *types.PolicyRule) error {
			var data []byte
			if err := rows.Scan(&data); err != nil {
				return err
			}
			return json.Unmarshal(data, p)
		}, runID)
}
