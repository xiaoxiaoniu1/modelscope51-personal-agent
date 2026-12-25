"""Run-local, read-only access to personal context. No model requests or delivery."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from pa.model import TokenizerAdapter
from pa.reducer import complete_summary
from pa.schema import MatterState
from pa.store import SQLiteStore


@dataclass(frozen=True, slots=True)
class MemoryQuery:
    owner: str
    scope: str = "*"
    as_of_ms: int | None = None
    max_tokens: int = 400


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    text: str
    token_count: int
    policy_rev: int | None
    matters: tuple[MatterState, ...]
    evidence_refs: tuple[str, ...]


class ReadOnlyMemoryView:
    def __init__(self, store: SQLiteStore) -> None:
        self.store = store
        self.tokenizer = TokenizerAdapter()

    def query(self, q: MemoryQuery) -> MemorySnapshot:
        if q.max_tokens < 0:
            raise ValueError("Memory token budget must be nonnegative")
        at = q.as_of_ms if q.as_of_ms is not None else time.time_ns() // 1_000_000
        args = (self.store.run_id, q.owner, q.scope, at)
        conn = self.store.conn
        policy = conn.execute("""
            SELECT policy_rev, default_action, raw_instruction FROM policy_revisions
            WHERE run_id=? AND owner=? AND scope IN ('*', ?) AND created_at_ms <= ?
              AND (expires_at_ms IS NULL OR expires_at_ms >= ?)
            ORDER BY policy_rev DESC LIMIT 1
        """, (*args, at)).fetchone()
        # Never attach another user's evidence, even if a revision contains a stray reference.
        refs = {row[0] for row in conn.execute("""
            SELECT COALESCE(NULLIF(json_extract(payload_json, '$.evidence_ref'), ''), event_id)
            FROM seen_events WHERE run_id=? AND json_extract(payload_json, '$.owner')=?
              AND json_extract(payload_json, '$.scope') IN ('*', ?) AND ready_time_ms <= ?
        """, args)}
        rows = conn.execute("""
            SELECT matter_key, owner, scope, title, rev, scheduled_time, location, status, summary,
                   updated_at_ms, last_event_time_ms, confidence, evidence_json
            FROM (
                SELECT *, row_number() OVER (PARTITION BY matter_key ORDER BY rev DESC) AS position
                FROM matter_revisions WHERE run_id=? AND owner=? AND scope IN ('*', ?) AND updated_at_ms <= ?
            ) WHERE position=1
            ORDER BY updated_at_ms DESC, rev DESC, matter_key
        """, args)

        text = ""
        policy_rev = policy["policy_rev"] if policy else None
        if policy:
            line = f"[policy_rev={policy_rev}] {policy['default_action']} {policy['raw_instruction']}"
            if self.tokenizer.count(line) <= q.max_tokens:
                text = line
        matters = []
        for row in rows:
            fields = dict(row)
            evidence = [r for r in json.loads(fields.pop("evidence_json")) if r in refs]
            state = MatterState(**fields, evidence_refs=evidence)
            summary = complete_summary(state, state.summary)
            line = (f"[matter_key={state.matter_key} rev={state.rev} status={state.status} "
                    f"evidence_refs={json.dumps(evidence, ensure_ascii=False)}] {summary}")
            candidate = "\n".join(filter(None, (text, line)))
            if self.tokenizer.count(candidate) <= q.max_tokens:
                matters.append(state)
                text = candidate
        included = tuple(dict.fromkeys(ref for state in matters for ref in state.evidence_refs))
        return MemorySnapshot(text, self.tokenizer.count(text), policy_rev, tuple(matters), included)
