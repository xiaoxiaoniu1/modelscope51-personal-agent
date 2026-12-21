"""Single-writer SQLite (WAL) persistence for events, matter revisions, outbox verification, and token ledger."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from pa.schema import ActionRoute, MatterState, OutboxEntry, PolicyRule, SignalEnvelope, UsageRecord


class SQLiteStore:
    """Local transactional store supporting NFS-safe local SSD paths (e.g. /tmp/pa-runtime/state.sqlite3)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS seen_events (
                    dedup_key TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    event_time_ms INTEGER NOT NULL,
                    ingest_time_ms INTEGER NOT NULL,
                    ready_time_ms INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS matter_revisions (
                    matter_key TEXT NOT NULL,
                    rev INTEGER NOT NULL,
                    owner TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    title TEXT NOT NULL,
                    scheduled_time TEXT NOT NULL,
                    location TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    last_event_time_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    evidence_json TEXT NOT NULL,
                    PRIMARY KEY (matter_key, rev)
                );

                CREATE TABLE IF NOT EXISTS policy_revisions (
                    policy_rev INTEGER PRIMARY KEY,
                    owner TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    default_action TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    expires_at_ms INTEGER,
                    raw_instruction TEXT NOT NULL,
                    rule_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS outbox (
                    delivery_id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    matter_key TEXT NOT NULL,
                    matter_rev INTEGER NOT NULL,
                    policy_rev INTEGER NOT NULL,
                    route TEXT NOT NULL,
                    content TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    trigger_ready_ms INTEGER NOT NULL,
                    created_ms INTEGER NOT NULL,
                    delivered_ms INTEGER,
                    status TEXT NOT NULL,
                    superseded_by_rev INTEGER,
                    is_correction INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS usage_ledger (
                    request_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    trace_id TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    lane TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cached_tokens INTEGER NOT NULL,
                    submitted_ms INTEGER NOT NULL,
                    first_token_ms INTEGER NOT NULL,
                    done_ms INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    PRIMARY KEY (request_id, attempt)
                );
                """
            )

    def record_event_if_new(self, env: SignalEnvelope) -> bool:
        """Returns True on first delivery, False on exact duplicate redelivery."""
        try:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO seen_events (
                        dedup_key, event_id, source, modality,
                        event_time_ms, ingest_time_ms, ready_time_ms, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        env.dedup_key,
                        env.event_id,
                        env.source,
                        env.modality.value,
                        env.event_time_ms,
                        env.ingest_time_ms,
                        env.ready_time_ms,
                        json.dumps(env.to_dict(), ensure_ascii=False),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def save_matter_revision(self, state: MatterState) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO matter_revisions (
                    matter_key, rev, owner, scope, title,
                    scheduled_time, location, status, summary,
                    last_event_time_ms, updated_at_ms, evidence_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    state.matter_key,
                    state.rev,
                    state.owner,
                    state.scope,
                    state.title,
                    state.scheduled_time,
                    state.location,
                    state.status,
                    state.summary,
                    state.last_event_time_ms,
                    state.updated_at_ms,
                    json.dumps(state.evidence_refs, ensure_ascii=False),
                ),
            )

    def save_policy(self, rule: PolicyRule) -> None:
        payload = {
            "policy_rev": rule.policy_rev,
            "owner": rule.owner,
            "scope": rule.scope,
            "default_action": rule.default_action.value,
            "focus_keywords": rule.focus_keywords,
            "exceptions": [
                {"kind_prefix": e.kind_prefix, "action": e.action.value, "keywords": e.keywords}
                for e in rule.exceptions
            ],
            "created_at_ms": rule.created_at_ms,
            "expires_at_ms": rule.expires_at_ms,
            "raw_instruction": rule.raw_instruction,
        }
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO policy_revisions (
                    policy_rev, owner, scope, default_action,
                    created_at_ms, expires_at_ms, raw_instruction, rule_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rule.policy_rev,
                    rule.owner,
                    rule.scope,
                    rule.default_action.value,
                    rule.created_at_ms,
                    rule.expires_at_ms,
                    rule.raw_instruction,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )

    def enqueue_outbox(self, entry: OutboxEntry) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO outbox (
                    delivery_id, owner, matter_key, matter_rev, policy_rev,
                    route, content, evidence_json, trigger_ready_ms, created_ms,
                    delivered_ms, status, superseded_by_rev, is_correction
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.delivery_id,
                    entry.owner,
                    entry.matter_key,
                    entry.matter_rev,
                    entry.policy_rev,
                    entry.route.value,
                    entry.content,
                    json.dumps(entry.evidence_refs, ensure_ascii=False),
                    entry.trigger_ready_ms,
                    entry.created_ms,
                    entry.delivered_ms,
                    entry.status,
                    entry.superseded_by_rev,
                    1 if entry.is_correction else 0,
                ),
            )

    def revoke_stale_pending(self, matter_key: str, latest_rev: int) -> int:
        """Revoke any undelivered pending reminders superseded by a newer matter revision."""
        with self.conn:
            cur = self.conn.execute(
                """
                UPDATE outbox
                SET status = 'revoked', superseded_by_rev = ?
                WHERE matter_key = ? AND status = 'pending' AND matter_rev < ?
                """,
                (latest_rev, matter_key, latest_rev),
            )
            return cur.rowcount

    def has_delivered_earlier_rev(self, matter_key: str, latest_rev: int) -> bool:
        row = self.conn.execute(
            """
            SELECT 1 FROM outbox
            WHERE matter_key = ? AND status = 'delivered'
              AND route = ? AND matter_rev < ?
            LIMIT 1
            """,
            (matter_key, ActionRoute.NOTIFY.value, latest_rev),
        ).fetchone()
        return row is not None

    def verify_and_deliver(
        self,
        delivery_id: str,
        latest_matter_rev: int,
        active_policy_rev: int,
        allowed_route: ActionRoute,
        now_ms: int,
    ) -> tuple[bool, str]:
        """Atomically verify (matter_rev, policy_rev) right before user-visible publication."""
        with self.conn:
            row = self.conn.execute(
                "SELECT matter_rev, policy_rev, route, status FROM outbox WHERE delivery_id = ?",
                (delivery_id,),
            ).fetchone()
            if row is None:
                return False, "missing"
            if row["status"] != "pending":
                return False, str(row["status"])
            if int(row["matter_rev"]) < latest_matter_rev:
                self.conn.execute(
                    "UPDATE outbox SET status = 'revoked', superseded_by_rev = ? WHERE delivery_id = ?",
                    (latest_matter_rev, delivery_id),
                )
                return False, "stale_matter_rev"
            if allowed_route != ActionRoute.NOTIFY and row["route"] == ActionRoute.NOTIFY.value:
                self.conn.execute(
                    "UPDATE outbox SET status = 'revoked', policy_rev = ? WHERE delivery_id = ?",
                    (active_policy_rev, delivery_id),
                )
                return False, "policy_downgraded"
            self.conn.execute(
                """
                UPDATE outbox
                SET status = 'delivered', policy_rev = ?, delivered_ms = ?
                WHERE delivery_id = ?
                """,
                (active_policy_rev, now_ms, delivery_id),
            )
            return True, "delivered"

    def record_usage(self, rec: UsageRecord) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO usage_ledger (
                    request_id, attempt, trace_id, purpose, lane, model_id,
                    prompt_tokens, completion_tokens, cached_tokens,
                    submitted_ms, first_token_ms, done_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.request_id,
                    rec.attempt,
                    rec.trace_id,
                    rec.purpose,
                    rec.lane,
                    rec.model_id,
                    rec.prompt_tokens,
                    rec.completion_tokens,
                    rec.cached_tokens,
                    rec.submitted_ms,
                    rec.first_token_ms,
                    rec.done_ms,
                    rec.status,
                ),
            )

    def list_outbox(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM outbox ORDER BY created_ms ASC, delivery_id ASC"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["evidence_refs"] = json.loads(d.pop("evidence_json"))
            out.append(d)
        return out

    def list_usage(self) -> list[UsageRecord]:
        rows = self.conn.execute(
            "SELECT * FROM usage_ledger ORDER BY submitted_ms ASC, request_id ASC"
        ).fetchall()
        return [
            UsageRecord(
                trace_id=r["trace_id"],
                request_id=r["request_id"],
                attempt=int(r["attempt"]),
                purpose=r["purpose"],
                lane=r["lane"],
                model_id=r["model_id"],
                prompt_tokens=int(r["prompt_tokens"]),
                completion_tokens=int(r["completion_tokens"]),
                cached_tokens=int(r["cached_tokens"]),
                submitted_ms=int(r["submitted_ms"]),
                first_token_ms=int(r["first_token_ms"]),
                done_ms=int(r["done_ms"]),
                status=r["status"],
            )
            for r in rows
        ]

    def close(self) -> None:
        self.conn.close()
