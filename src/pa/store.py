"""Run-scoped SQLite (WAL) persistence for replay, delivery and audit."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from pa.schema import (
    ActionRoute, ChangeKind, MatterDelta, MatterState, OutboxEntry, PolicyRule,
    RunMetadata, SignalEnvelope, UsageRecord,
)


_TABLES = {
    "runs": """
        run_id TEXT NOT NULL PRIMARY KEY, trace_id TEXT NOT NULL DEFAULT '',
        policy_mode TEXT NOT NULL DEFAULT '', concurrency INTEGER, model_id TEXT NOT NULL DEFAULT '',
        backend_kind TEXT NOT NULL DEFAULT '', session_mode TEXT NOT NULL,
        git_commit TEXT NOT NULL DEFAULT '', dataset_hash TEXT NOT NULL DEFAULT '',
        config_json TEXT NOT NULL DEFAULT '{}', created_at_ms INTEGER NOT NULL,
        started_at_iso TEXT NOT NULL DEFAULT ''
    """,
    "seen_events": """
        run_id TEXT NOT NULL, dedup_key TEXT NOT NULL, event_id TEXT NOT NULL,
        source TEXT NOT NULL, modality TEXT NOT NULL, event_time_ms INTEGER NOT NULL,
        ingest_time_ms INTEGER NOT NULL, ready_time_ms INTEGER NOT NULL, payload_json TEXT NOT NULL,
        PRIMARY KEY (run_id, dedup_key)
    """,
    "matter_revisions": """
        run_id TEXT NOT NULL, matter_key TEXT NOT NULL, rev INTEGER NOT NULL,
        owner TEXT NOT NULL, scope TEXT NOT NULL, title TEXT NOT NULL,
        scheduled_time TEXT NOT NULL, location TEXT NOT NULL, status TEXT NOT NULL,
        summary TEXT NOT NULL, last_event_time_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL,
        evidence_json TEXT NOT NULL, history_times TEXT NOT NULL DEFAULT '[]',
        history_locations TEXT NOT NULL DEFAULT '[]', entity_tags TEXT NOT NULL DEFAULT '[]',
        ack_count INTEGER NOT NULL DEFAULT 0, confidence REAL NOT NULL DEFAULT 1,
        PRIMARY KEY (run_id, matter_key, rev)
    """,
    "policy_revisions": """
        run_id TEXT NOT NULL, policy_rev INTEGER NOT NULL, owner TEXT NOT NULL,
        scope TEXT NOT NULL, default_action TEXT NOT NULL, created_at_ms INTEGER NOT NULL,
        expires_at_ms INTEGER, raw_instruction TEXT NOT NULL, rule_json TEXT NOT NULL,
        PRIMARY KEY (run_id, policy_rev)
    """,
    "outbox": """
        run_id TEXT NOT NULL, delivery_id TEXT NOT NULL, owner TEXT NOT NULL,
        matter_key TEXT NOT NULL, matter_rev INTEGER NOT NULL, policy_rev INTEGER NOT NULL,
        route TEXT NOT NULL, content TEXT NOT NULL, evidence_json TEXT NOT NULL,
        trigger_ready_ms INTEGER NOT NULL, created_ms INTEGER NOT NULL, delivered_ms INTEGER,
        status TEXT NOT NULL, superseded_by_rev INTEGER, is_correction INTEGER NOT NULL DEFAULT 0,
        idempotency_key TEXT NOT NULL DEFAULT '', request_id TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (run_id, delivery_id)
    """,
    "usage_ledger": """
        run_id TEXT NOT NULL, request_id TEXT NOT NULL, attempt INTEGER NOT NULL,
        trace_id TEXT NOT NULL, purpose TEXT NOT NULL, lane TEXT NOT NULL, model_id TEXT NOT NULL,
        prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL, cached_tokens INTEGER NOT NULL,
        submitted_ms INTEGER NOT NULL, first_token_ms INTEGER NOT NULL, done_ms INTEGER NOT NULL,
        status TEXT NOT NULL, server_request_id TEXT NOT NULL DEFAULT '',
        usage_source TEXT NOT NULL DEFAULT 'server_reported', abort_requested_ms INTEGER,
        stream_closed_ms INTEGER, slot_released_ms INTEGER, exec_started_ms INTEGER,
        first_meaningful_token_ms INTEGER, recovery_action TEXT NOT NULL DEFAULT 'none',
        PRIMARY KEY (run_id, request_id, attempt)
    """,
    "event_decisions": """
        run_id TEXT NOT NULL, seq INTEGER NOT NULL, event_id TEXT, opaque_event_id TEXT,
        stage TEXT, decision TEXT, reason TEXT, score REAL, tau_drop REAL, tau_defer REAL,
        matter_key TEXT, matter_rev INTEGER, policy_rev INTEGER, at_ms INTEGER,
        PRIMARY KEY (run_id, seq)
    """,
    "opaque_mappings": """
        run_id TEXT NOT NULL, opaque_id TEXT NOT NULL, kind TEXT NOT NULL, raw_value TEXT NOT NULL,
        PRIMARY KEY (run_id, opaque_id)
    """,
}


class SQLiteStore:
    def __init__(
        self, db_path: str | Path = ":memory:", run_id: str | None = None, session_mode: str = "fresh"
    ) -> None:
        if session_mode not in ("fresh", "resume", "persistent"):
            raise ValueError(f"Unknown session_mode: {session_mode}")
        if session_mode == "resume" and not run_id:
            raise ValueError("resume requires an explicit run_id")
        self.run_id = run_id or ("persistent-default" if session_mode == "persistent" else f"run-{uuid4().hex[:12]}")
        self.session_mode = session_mode
        self.db_path = str(Path(db_path).expanduser())
        if self.db_path != ":memory:":
            Path(self.db_path).resolve().parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        try:
            if self.db_path != ":memory:":
                self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self._init_schema()
        except Exception:
            self.conn.close()
            raise

    def _init_schema(self) -> None:
        # Explicit BEGIN keeps v1 rename, copy, and removal atomic even across DDL.
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            for name, definition in _TABLES.items():
                columns = [row["name"] for row in self.conn.execute(f"PRAGMA table_info({name})")]
                if "run_id" in columns:
                    if name == "outbox" and "request_id" not in columns:
                        self.conn.execute("ALTER TABLE outbox ADD COLUMN request_id TEXT NOT NULL DEFAULT ''")
                    continue
                if columns:
                    self.conn.execute(f"ALTER TABLE {name} RENAME TO v1_{name}")
                self.conn.execute(f"CREATE TABLE {name} ({definition})")
                if columns:
                    self.conn.execute(
                        "INSERT OR IGNORE INTO runs (run_id, session_mode, created_at_ms) VALUES ('legacy', 'legacy', 0)"
                    )
                    names = ", ".join('"' + col.replace('"', '""') + '"' for col in columns)
                    self.conn.execute(
                        f"INSERT INTO {name} (run_id, {names}) SELECT 'legacy', {names} FROM v1_{name}"
                    )
                    self.conn.execute(f"DROP TABLE v1_{name}")

            self.conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS outbox_idempotency
                ON outbox (run_id, idempotency_key) WHERE idempotency_key != ''
            """)
            cur = self.conn.execute(
                """INSERT INTO runs (run_id, session_mode, created_at_ms)
                   VALUES (?, ?, ?) ON CONFLICT(run_id) DO NOTHING""",
                (self.run_id, self.session_mode, time.time_ns() // 1_000_000),
            )
            if self.session_mode == "fresh" and not cur.rowcount:
                raise ValueError("run_id already exists; use resume to reopen it")

    def save_run_metadata(self, metadata: RunMetadata) -> None:
        if metadata.run_id != self.run_id:
            raise ValueError("metadata run_id does not match the current run")
        with self.conn:
            self.conn.execute(
                """UPDATE runs SET trace_id=:trace_id, policy_mode=:policy_mode, concurrency=:concurrency,
                   model_id=:model_id, backend_kind=:backend_kind, git_commit=:git_commit,
                   dataset_hash=:dataset_hash, config_json=:config_json, started_at_iso=:started_at_iso
                   WHERE run_id=:run_id""",
                asdict(metadata),
            )

    def list_all_runs(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM runs ORDER BY created_at_ms, rowid")]

    def record_event_if_new(self, env: SignalEnvelope) -> bool:
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO seen_events (run_id, dedup_key, event_id, source, modality,
                   event_time_ms, ingest_time_ms, ready_time_ms, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, dedup_key) DO NOTHING""",
                (self.run_id, env.dedup_key, env.event_id, env.source, env.modality,
                 env.event_time_ms, env.ingest_time_ms, env.ready_time_ms,
                 json.dumps(env.to_dict(), ensure_ascii=False)),
            )
            return bool(cur.rowcount)

    def save_matter_revision(self, state: MatterState) -> None:
        self.commit_matter_and_outbox(state, None, revoke_older_pending=False)

    def save_policy(self, rule: PolicyRule) -> None:
        with self.conn:
            self.conn.execute(
                """INSERT OR REPLACE INTO policy_revisions (run_id, policy_rev, owner, scope,
                   default_action, created_at_ms, expires_at_ms, raw_instruction, rule_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (self.run_id, rule.policy_rev, rule.owner, rule.scope, rule.default_action,
                 rule.created_at_ms, rule.expires_at_ms, rule.raw_instruction,
                 json.dumps(asdict(rule), ensure_ascii=False)),
            )

    def enqueue_outbox(self, entry: OutboxEntry) -> None:
        self.commit_matter_and_outbox(None, entry)

    def commit_matter_and_outbox(
        self, state: MatterState | None, entry: OutboxEntry | None, revoke_older_pending: bool = True
    ) -> tuple[bool, int]:
        """Return (inserted, revoked). A retry must never replace an existing delivery."""
        revoked = 0
        with self.conn:
            if state is not None:
                self.conn.execute(
                    """INSERT OR REPLACE INTO matter_revisions (run_id, matter_key, rev, owner,
                       scope, title, scheduled_time, location, status, summary, last_event_time_ms,
                       updated_at_ms, evidence_json, history_times, history_locations, entity_tags,
                       ack_count, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (self.run_id, state.matter_key, state.rev, state.owner, state.scope, state.title,
                     state.scheduled_time, state.location, state.status, state.summary,
                     state.last_event_time_ms, state.updated_at_ms, json.dumps(state.evidence_refs, ensure_ascii=False),
                     json.dumps(state.history_times), json.dumps(state.history_locations, ensure_ascii=False),
                     json.dumps(state.entity_tags, ensure_ascii=False), state.ack_count, state.confidence),
                )
                if revoke_older_pending:
                    revoked = self._revoke_pending(state.matter_key, state.rev)
            if entry is None:
                return False, revoked

            key = entry.idempotency_key
            if not key or key == entry.default_key(entry.run_id):
                key = entry.default_key(self.run_id)
            cur = self.conn.execute(
                """INSERT INTO outbox (run_id, delivery_id, owner, matter_key, matter_rev, policy_rev,
                   route, content, evidence_json, trigger_ready_ms, created_ms, delivered_ms, status,
                   superseded_by_rev, is_correction, idempotency_key, request_id)
                   SELECT :run_id, :delivery_id, :owner, :matter_key, :matter_rev, :policy_rev,
                   :route, :content, :evidence_json, :trigger_ready_ms, :created_ms, :delivered_ms,
                   :status, :superseded_by_rev, :is_correction, :idempotency_key, :request_id
                   WHERE NOT EXISTS (SELECT 1 FROM outbox WHERE run_id=:run_id AND owner=:owner
                       AND matter_key=:matter_key AND matter_rev=:matter_rev AND route=:route
                       AND status='delivered')
                   ON CONFLICT DO NOTHING""",
                {**asdict(entry), "run_id": self.run_id, "idempotency_key": key,
                 "evidence_json": json.dumps(entry.evidence_refs, ensure_ascii=False)},
            )
            return bool(cur.rowcount), revoked

    def _revoke_pending(self, matter_key: str, latest_rev: int) -> int:
        return self.conn.execute(
            """UPDATE outbox SET status='revoked', superseded_by_rev=?
               WHERE run_id=? AND matter_key=? AND status='pending' AND matter_rev < ?""",
            (latest_rev, self.run_id, matter_key, latest_rev),
        ).rowcount

    def revoke_stale_pending(self, matter_key: str, latest_rev: int) -> int:
        with self.conn:
            return self._revoke_pending(matter_key, latest_rev)

    def has_delivered_earlier_rev(self, matter_key: str, latest_rev: int) -> bool:
        return self.conn.execute(
            """SELECT 1 FROM outbox WHERE run_id=? AND matter_key=? AND status='delivered'
               AND route='notify' AND matter_rev < ? LIMIT 1""",
            (self.run_id, matter_key, latest_rev),
        ).fetchone() is not None

    def has_delivered_notify(self, matter_key: str, rev: int) -> bool:
        return self.conn.execute(
            """SELECT 1 FROM outbox WHERE run_id=? AND matter_key=? AND matter_rev=?
               AND status='delivered' AND route='notify' LIMIT 1""",
            (self.run_id, matter_key, rev),
        ).fetchone() is not None

    def verify_and_deliver(
        self,
        delivery_id: str,
        latest_matter_rev: int,
        active_policy_rev: int,
        allowed_route: ActionRoute,
        now_ms: int,
    ) -> tuple[bool, str]:
        """Serialize final version, route, TTL and logical identity checks with publication."""
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            identity = (self.run_id, delivery_id)
            row = self.conn.execute(
                "SELECT * FROM outbox WHERE run_id=? AND delivery_id=?", identity
            ).fetchone()
            if row is None:
                return False, "missing"
            if row["status"] != "pending":
                return False, row["status"]

            latest = self.conn.execute(
                """SELECT rev, scope FROM matter_revisions WHERE run_id=? AND matter_key=?
                   ORDER BY rev DESC LIMIT 1""", (self.run_id, row["matter_key"]),
            ).fetchone()
            if latest:
                latest_matter_rev = max(latest_matter_rev, latest["rev"])
            policy = self.conn.execute(
                "SELECT * FROM policy_revisions WHERE run_id=? AND policy_rev=?",
                (self.run_id, active_policy_rev),
            ).fetchone()
            scope = latest["scope"] if latest else None
            reason = ""
            if row["matter_rev"] < latest_matter_rev:
                reason = "stale_matter_rev"
            elif row["route"] != allowed_route or allowed_route in (ActionRoute.IGNORE, ActionRoute.SILENT_RECORD):
                reason = "policy_downgraded"
            elif policy and (policy["created_at_ms"] > now_ms or
                             (policy["expires_at_ms"] is not None and now_ms > policy["expires_at_ms"])):
                reason = "policy_expired"
            elif policy and (policy["owner"] != row["owner"] or policy["scope"] not in ("*", scope)):
                reason = "policy_denied"
            elif not policy and self.conn.execute(
                "SELECT 1 FROM policy_revisions WHERE run_id=? LIMIT 1", (self.run_id,)
            ).fetchone():
                reason = "unknown_policy"
            elif self.conn.execute(
                """SELECT 1 FROM policy_revisions WHERE run_id=? AND owner=? AND scope IN ('*', ?)
                   AND policy_rev > ? AND created_at_ms <= ? AND (expires_at_ms IS NULL OR expires_at_ms >= ?)
                   LIMIT 1""", (self.run_id, row["owner"], scope, active_policy_rev, now_ms, now_ms),
            ).fetchone():
                reason = "stale_policy_rev"
            elif self.conn.execute(
                """SELECT 1 FROM outbox WHERE run_id=:run_id AND owner=:owner AND matter_key=:matter_key
                   AND matter_rev=:matter_rev AND route=:route AND status='delivered' LIMIT 1""", dict(row),
            ).fetchone():
                reason = "duplicate"

            if reason:
                superseded = latest_matter_rev if reason == "stale_matter_rev" else None
                self.conn.execute(
                    """UPDATE outbox SET status='revoked', superseded_by_rev=?, policy_rev=?
                       WHERE run_id=? AND delivery_id=?""",
                    (superseded, active_policy_rev, *identity),
                )
                return False, reason
            self.conn.execute(
                """UPDATE outbox SET status='delivered', policy_rev=?, delivered_ms=?
                   WHERE run_id=? AND delivery_id=?""", (active_policy_rev, now_ms, *identity),
            )
            return True, "delivered"

    def filter_valid_digest_deltas(
        self, deltas: list[MatterDelta], latest_matters: dict[str, MatterState]
    ) -> list[MatterDelta]:
        valid = {}
        for delta in deltas:
            state = latest_matters.get(delta.matter_key)
            if state and state.rev == delta.rev and state.status != "cancelled" and delta.change_kind != ChangeKind.CANCELLED:
                valid[delta.matter_key] = delta
        return list(valid.values())

    def record_usage(self, rec: UsageRecord) -> None:
        values = asdict(rec)
        values["run_id"] = self.run_id
        with self.conn:
            self.conn.execute(
                f"INSERT OR REPLACE INTO usage_ledger ({', '.join(values)}) VALUES ({', '.join('?' for _ in values)})",
                tuple(values.values()),
            )

    def list_outbox(self, run_id: str | None = None) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM outbox WHERE run_id=? ORDER BY created_ms, delivery_id", (run_id or self.run_id,)
        )
        out = []
        for row in rows:
            item = dict(row)
            item["evidence_refs"] = json.loads(item.pop("evidence_json"))
            out.append(item)
        return out

    def list_usage(self, run_id: str | None = None) -> list[UsageRecord]:
        rows = self.conn.execute(
            "SELECT * FROM usage_ledger WHERE run_id=? ORDER BY submitted_ms, request_id, attempt",
            (run_id or self.run_id,),
        )
        return [UsageRecord(**dict(row)) for row in rows]

    def record_decision(
        self, event_id: str, stage: str, decision: str, reason: str = "", at_ms: int = 0,
        opaque_event_id: str = "", score: float | None = None, tau_drop: float | None = None,
        tau_defer: float | None = None, matter_key: str = "", matter_rev: int | None = None,
        policy_rev: int | None = None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """INSERT INTO event_decisions (run_id, seq, event_id, opaque_event_id, stage,
                   decision, reason, score, tau_drop, tau_defer, matter_key, matter_rev, policy_rev, at_ms)
                   SELECT ?, COALESCE(MAX(seq), 0) + 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                   FROM event_decisions WHERE run_id=?""",
                (self.run_id, event_id, opaque_event_id, stage, decision, reason, score, tau_drop,
                 tau_defer, matter_key, matter_rev, policy_rev, at_ms, self.run_id),
            )

    def list_decisions(self, run_id: str | None = None) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM event_decisions WHERE run_id=? ORDER BY seq", (run_id or self.run_id,)
        )
        return [dict(row) for row in rows]

    def record_opaque_mapping(self, opaque_id: str, kind: str, raw_value: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO opaque_mappings (run_id, opaque_id, kind, raw_value) VALUES (?, ?, ?, ?)",
                (self.run_id, opaque_id, kind, raw_value),
            )

    def close(self) -> None:
        self.conn.close()
