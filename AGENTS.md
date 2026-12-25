# AGENTS.md — Engineering Contract for `modelscope51-personal-agent` (v2 Hardening)

## 1. Mission & Non-Negotiable Scientific Integrity Rules
This repository implements an installable, model-agnostic, low-concurrency (`concurrency = 1..2`) event-driven Personal Agent runtime and multimodal open-loop evaluation suite for **ModelScope AI Hackathon Tour 2027 · Topic 5.1**.

1. **Zero Test-Set Leakage**:
   - Production prompts (`src/pa/semantic.py`, `src/pa/scheduler.py`, `src/pa/perception.py`, `src/pa/policy.py`, `src/pa/reducer.py`, `src/pa/wake_gate.py`) MUST NOT contain benchmark-specific entities (`CA1502`, `B12`, `C05`, `PR #412`, `ci:pr-412`, `302会议室`, `顺丰冷链`, `OmniDesk`, `3090`, etc.).
   - Raw `event_id`s and `evidence_ref` filenames MUST NEVER be interpolated into LLM prompts; assign opaque per-run aliases (`ev#001`, `ref#001`) and map them back only for local storage/Outbox provenance.
   - `gold.json` MUST NEVER be read inside `PersonalAgentRuntime` or `load_trace_signals`; only `src/pa/evaluator.py` may load `gold.json` after runtime execution finishes.
   - `ChatTurn.related_matters` and `ChatTurn.query_kind` are offline benchmark metadata ONLY; `PersonalAgentRuntime` MUST NEVER read `turn.related_matters` or branch on `turn.query_kind` (infer policy turns and matter dependencies solely from `turn.text` and live runtime state).
   - `MockLowConcurrencyBackend` lives in `src/pa/mock_backend.py` and is strictly isolated from `OpenAICompatibleBackend`.
   - No `if trace_id == ...` or scenario-detecting branches anywhere in production runtime modules.

2. **Run Isolation (`run_id`)**:
   - Every SQLite table (`runs`, `seen_events`, `matter_revisions`, `policy_revisions`, `outbox`, `usage_ledger`, `event_decisions`, `opaque_mappings`) is partitioned by `run_id`.
   - Re-running `run_replay` against an existing `--db-path` in default `session_mode="fresh"` MUST allocate a new `run_id` so `seen_events`, `outbox`, and `usage_ledger` from prior runs never pollute the new run.

3. **Symmetric Baseline Fairness (`B0 / B1 / B2 / B3 / C0 / A`)**:
   - Every baseline receives the same `initial_matters`, active `PolicyRule`, preprocessed perceptions, and bounded chronological Q&A context budget (`max_context_tokens`) up to `asked_ms`.
   - Every baseline fulfills identical obligations: immediate notifications, deferred digest generation, foreground Q&A, and live Chat policy updates.
   - `B2` is always labeled `custom_window` ("自建固定窗口基线"), never native `Linger`.

4. **Symmetric & Complete Token Accounting**:
   - Primary metric: `All Logical Tokens = sum(prompt_tokens + completion_tokens)` across ALL requests and attempts (signal judgement, state extraction, policy compile, user Chat, digest, preempted attempts, restarts, prefix resumes, and drain).
   - Explicitly track `usage_source` (`"server_reported"` vs `"tokenizer_estimated"` vs `"mock_simulated"`), `cached_tokens`, `uncached_prompt_tokens`, `completion_tokens`, and perception latency/calls separately. Never deduct `cached_tokens` asymmetrically from only `A`.

5. **GitHub Iteration & Metric Changelog Discipline (`CHANGELOG.md` + GitHub Releases)**:
   - Every time code changes or new experiment runs are pushed to GitHub, you MUST prepend a plain-spoken Chinese entry in `CHANGELOG.md` (and update the summary bullet in `README.md` if milestone metrics change) recording: (a) what code/config changed and why, (b) exact model/hardware/dataset scope, and (c) before-vs-after core metric deltas (`All Logical Tokens` saving, eventual/on-time critical recall, QA accuracy, TTFT P50, 5-min stress drain/starvation, test count).
   - For every tagged milestone (`vX.Y-*`), publish or update a corresponding GitHub Release summarizing the modifications and metric deltas so history stays human-readable on GitHub.

## 2. Module Boundaries
- `src/pa/schema.py`: Typed data contracts (`SignalEnvelope`, `ChatTurn`, `MatterState`, `MatterDelta`, `PolicyException`, `PolicyRule`, `OutboxEntry`, `UsageRecord`, `BackendCapabilities`, `RecoveryAction`, `RecoveryDecision`, `RunMetadata`).
- `src/pa/store.py`: `run_id`-isolated SQLite (WAL) persistence and single-transaction `commit_matter_and_outbox` + idempotency keys.
- `src/pa/perception.py`: Coarse-to-Fine OCR (Tier-1 SHA-256, Tier-2 OCR text diff, Tier-3 2.2x Lanczos ROI recheck) and RMS VAD + Whisper ASR (zero test-entity prompt by default; optional `--use-source-priors`).
- `src/pa/wake_gate.py`: CRC-calibrated lightweight structural/graph wake gate (`tau_drop` calibrated solely from independent human labels with conservative `tau_drop = 0.0` pass-all fallback when `floor(alpha * (m + 1) - 1) < 0`; fixed `tau_drop` decoupled from load-modulated `tau_defer(rho_t)`).
- `src/pa/policy.py`: Conversational policy compiler & evaluator supporting topic + status/polarity conditions (e.g., `failure` vs `success`), scope, and TTL expiration.
- `src/pa/reducer.py` & `src/pa/semantic.py`: Versioned Matter State Management (per-operation `source_event_ids` provenance & per-matter `event_time_ms`, chronological intra-batch evolution supporting `cancel -> reopen`, same-name entity disambiguation, batch slicing when batch > schema cap).
- `src/pa/model.py` & `src/pa/mock_backend.py`: Explicit `BackendCapabilities`, async socket abort even during prefill, four-stage preemption timestamps, and `VersionAwareRecoveryController` (`RESUME | RESTART | DISCARD | REROUTE | CORRECT`).
- `src/pa/scheduler.py`: Event-driven runtime supporting `direct (B0)`, `direct_priority (B1)`, `custom_window (B2)`, `deterministic_no_crc (B3)`, `chat_only (C0)`, and `matter (A)`, plus dependency-aware non-blocking foreground Chat.
- `src/pa/evaluator.py`: Standalone post-run scorer supporting multi-fact merged notifications, clause-level negation/polarity disambiguation, `delivered_ms` deadline verification, Q&A accuracy, and digest coverage.
- `src/pa/replay.py` & `src/pa/cli.py`: Open-loop trace replay, 5-minute multi-intensity stress runner, preemption micro-benchmark, ablation runner, paired bootstrap statistics, and CLI commands.

## 3. Build & Test Commands
- Run all unit and regression tests: `uv run pytest -v`
- Run GPT's 10-counterexample verification gate: `uv run python scripts/verify_counterexamples.py`
- Run CLI offline suite: `uv run pa suite --concurrency 1`
