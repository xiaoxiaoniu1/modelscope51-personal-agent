"""Open-loop signal replay, independent calibration and measured preemption experiments."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import resource
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from pa import evaluator, perception
from pa.model import (
    GenerationRequest, MockLowConcurrencyBackend, ModelBackend, OpenAICompatibleBackend,
    PriorityModelGateway, TokenizerAdapter,
)
from pa.perception import MultimodalPerceptionPipeline, PerceptionResult
from pa.reducer import MatterReducer
from pa.scheduler import AblationConfig, PersonalAgentRuntime
from pa.schema import (
    ActionRoute, ChatTurn, MatterState, Modality, PolicyException, PolicyRule,
    RecoveryAction, RecoveryDecision, RunMetadata, SignalEnvelope,
)
from pa.store import SQLiteStore
from pa.wake_gate import ConformalCalibrationResult, ConformalWakeGate, save_calibration_artifact

PREEMPT_MODES = ("none", "abort_restart", "prefix_resume", "version_aware_resume")
STAGES = ("prefill", "early", "mid", "late", "multi")
SCENARIOS = ("valid_state", "invalidated_state")


@dataclass(slots=True)
class ReplayReport(evaluator.EvaluationResult):
    trace_id: str
    run_id: str
    policy_mode: str
    concurrency: int
    model_id: str
    total_signals: int
    llm_calls_total: int
    llm_calls_signal: int
    total_tokens: int
    signal_tokens: int
    cached_tokens: int
    uncached_prompt_tokens: int
    completion_tokens: int
    preempted_tokens: int
    restart_tokens: int
    resume_tokens: int
    server_reported_tokens: int
    estimated_tokens: int
    mock_simulated_tokens: int
    preemptions_triggered: int
    recovery_stats: dict[str, int]
    chat_ttft_max_ms: int | None
    critical_notify_p50_ms: int | None
    revoked_outbox_count: int
    perception_calls: int
    perception_total_ms: int
    outbox_items: list[dict]
    chat_replies: list[dict]
    perception_stats: list[PerceptionResult]
    usage_ledger: list[dict]
    event_decisions: list[dict]
    metadata: dict = field(default_factory=dict)
    stress: dict = field(default_factory=dict)
    preroute_hits: int = 0
    preroute_stage_b_skipped: int = 0
    preroute_promoted_count: int = 0
    preroute_backfill_tokens: int = 0
    preroute_false_route_count: int = 0
    stage_b_calls: int = 0
    stage_b_tokens: int = 0
    stage_b_wait_p50_ms: int | None = None
    stage_b_wait_max_ms: int | None = None
    short_urgent_triggered_count: int = 0
    short_urgent_saved_calls: int = 0
    short_urgent_superseded_corrections: int = 0
    fallback_template_count: int = 0
    slot_entry_skipped_calls: int = 0
    slot_entry_discards: int = 0
    slot_entry_reroutes: int = 0
    slot_entry_rebuilds: int = 0
    digest_items_total: int = 0
    digest_items_covered: int = 0
    digest_items_superseded: int = 0
    digest_items_uncovered: int = 0


def _cpu_perception(pipeline, env, base):
    """Retry failed native GPU initialization using installed CPU engines."""
    path = base / env.evidence_ref
    start = time.monotonic()
    same_text = False
    digest = perception.compute_file_sha256(path, full=True)
    meta = dict(env.metadata, media_sha256=digest)
    rechecked = False
    raw_text = ""
    if env.modality == Modality.AUDIO:
        text, engine, mean_conf, min_conf, rechecked, raw_text = pipeline._transcribe(path, digest, cpu=True)
        min_conf = round(min_conf, 3)
        meta.update(confidence=round(mean_conf, 3), asr_min_confidence=min_conf, asr_rechecked=rechecked,
                    asr_raw_text=raw_text)
    else:
        result = subprocess.run(["tesseract", str(path), "stdout", "-l", "chi_sim+eng", "tsv"],
                                check=True, capture_output=True, text=True)
        text, min_conf = perception._tesseract_result(result.stdout)
        engine = "tesseract-cpu"
        meta.update(confidence=min_conf, ocr_min_confidence=min_conf)
        norm = perception._normalize_for_text_diff(text)
        env.frame_hash = "ocrsha:" + hashlib.sha256(norm.encode()).hexdigest()[:16]
        src = env.source
        if env.event_time_ms >= int(pipeline._prev_pixel_sha_by_source.get(f"{src}:ts", 0)):
            same_text = pipeline._prev_norm_ocr_by_source.get(src) == norm
            pipeline._prev_norm_ocr_by_source[src] = norm
            pipeline._prev_pixel_sha_by_source[src] = digest
            pipeline._prev_pixel_sha_by_source[f"{src}:ts"] = str(env.event_time_ms)
            pipeline._prev_semantic_hash_by_source[src] = env.frame_hash
            pipeline._prev_ocr_confidence[src] = min_conf
    elapsed = int((time.monotonic() - start) * 1000)
    return replace(env, observed_text=text, metadata=meta), PerceptionResult(
        env.event_id, env.modality, env.evidence_ref, False, same_text, text, env.frame_hash, elapsed, engine,
        min_confidence=min_conf, asr_rechecked=rechecked, media_sha256=digest, raw_text=raw_text,
    )


def _read_lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def _default_owner(manifest):
    # Legacy inputs may declare the owner only on the initial working set.
    owners = {m["owner"] for m in manifest.get("initial_matters", []) if "owner" in m}
    return (manifest.get("initial_policy") or {}).get("owner") or (
        next(iter(owners)) if len(owners) == 1 else "demo-user"
    )


_MEDIA = (Modality.IMAGE, Modality.AUDIO)


def _validate_perception_mode(mode: str | None) -> None:
    if mode not in (None, "auto", "live", "cached", "oracle"):
        raise ValueError(f"Unknown perception_mode: {mode!r}")


def _require_live_records(events, stats) -> None:
    if any(e.modality in _MEDIA and e.evidence_ref for e in events) and (
        not stats or any(not r or not r.engine or r.engine.strip().lower() in ("", "cached") for r in stats)
    ):
        raise RuntimeError("perception_mode='live' produced zero live perception records on a media trace")


def load_trace_signals(trace_dir: str | Path, live_perception: bool | None = None, *,
                       ablation: dict[str, bool] | None = None, use_source_priors: bool = False,
                       perception_mode: str | None = None, audio_cache: perception.AudioCache | None = None):
    _validate_perception_mode(perception_mode)
    base = Path(trace_dir).expanduser().resolve()
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    owner = _default_owner(manifest)
    events = [SignalEnvelope.from_dict({"owner": owner, **row}) for row in _read_lines(base / "events.jsonl")]
    chat_file = base / "chat.jsonl"
    chats = [ChatTurn.from_dict({"owner": owner, **row}) for row in _read_lines(chat_file)] if chat_file.exists() else []
    mode = perception_mode
    if mode in (None, "auto"):
        if live_perception is None:
            live_perception = bool(manifest.get("requires_live_perception") or any(
                e.modality in _MEDIA and not e.observed_text.strip() for e in events
            ))
        mode = "live" if live_perception else "cached"
    a = AblationConfig(**(ablation or {}))
    priors = use_source_priors or a.with_source_priors
    stats = []
    pipeline = MultimodalPerceptionPipeline(
        confidence_threshold=0 if a.no_roi_recheck else 0.82,
        whisper_prompt=manifest.get("whisper_prompt", "") if priors else "",
        audio_cache=audio_cache,
    )
    events.sort(key=lambda e: e.ingest_time_ms)
    for i, env in enumerate(events):
        if env.modality not in _MEDIA:
            continue
        if not env.evidence_ref:
            if mode != "live":
                env.metadata["perception_mode"] = mode
            continue
        if not (base / env.evidence_ref).is_file():
            raise FileNotFoundError(base / env.evidence_ref)
        env.metadata["perception_mode"] = mode
        if mode == "cached" or (mode == "oracle" and env.observed_text.strip()):
            continue
        if a.no_frame_diff:
            pipeline._prev_pixel_sha_by_source.clear()
            pipeline._prev_norm_ocr_by_source.clear()
        start = time.monotonic()
        try:
            events[i], result = pipeline.process_envelope(env, base, update_ready_time=False)
        except subprocess.CalledProcessError as exc:
            if sys.platform != "darwin" or Path(exc.cmd[0]).name not in (
                "macos_vision_ocr", "whisper-cli", "whisper-cpp"
            ):
                raise
            events[i], result = _cpu_perception(pipeline, env, base)
            result.latency_ms = int((time.monotonic() - start) * 1000)
        stats.append(result)
    if perception_mode == "live":
        _require_live_records(events, stats)
    events.sort(key=lambda e: e.ready_time_ms)
    chats.sort(key=lambda c: c.at_ms)
    return manifest, events, chats, stats


def load_trace_bundle(trace_dir, live_perception=None, *, perception_mode: str | None = None, **kwargs):
    """Keep the legacy five-tuple interface, with no answer key in the input."""
    manifest, events, chats, stats = load_trace_signals(
        trace_dir, live_perception, perception_mode=perception_mode, **kwargs,
    )
    return manifest, events, chats, None, stats


def build_backend(backend_kind: str, model_id: str | None = None,
                  base_url: str = "http://127.0.0.1:8000/v1", api_key: str = "EMPTY",
                  speedup: float = 10.0, backend_profile: str = "vllm") -> ModelBackend:
    if backend_kind == "mock":
        return MockLowConcurrencyBackend(model_id=model_id or "mock-qwen3-4b-q4", speedup=speedup)
    if backend_kind == "openai":
        return OpenAICompatibleBackend(base_url=base_url, model_id=model_id or "qwen3-4b",
                                       api_key=api_key, backend_profile=backend_profile)
    raise ValueError(f"Unknown backend_kind: {backend_kind}")


def _initial(manifest):
    owner = _default_owner(manifest)
    return [MatterState(**{"owner": owner, "scope": "group-chat", **row})
            for row in manifest.get("initial_matters", [])]


def _policy(manifest):
    raw = manifest.get("initial_policy")
    if not raw:
        return None
    exceptions = [PolicyException(**{**e, "action": ActionRoute(e["action"])}) for e in raw.get("exceptions", [])]
    return PolicyRule(**{"policy_rev": 1, "owner": _default_owner(manifest), **raw, "exceptions": exceptions,
                         "default_action": ActionRoute(raw.get("default_action", "notify"))})


@dataclass(frozen=True, slots=True)
class ReplayVariant:
    """Carry an explicit flag combination through runners that accept only a policy argument."""

    policy_mode: str
    enable_policy_prerouting: bool
    enable_urgent_short_path: bool
    enable_query_memory_view: bool
    enable_slot_entry_freshness: bool = False
    enable_structured_digest: bool = False
    runtime_engine: str = "python"
    go_daemon_url: str | None = None


async def run_replay(
    trace_dir: str | Path, policy_mode: str | ReplayVariant, concurrency: int = 1, backend_kind: str = "mock",
    model_id: str | None = None, base_url: str = "http://127.0.0.1:8000/v1", api_key: str = "EMPTY",
    db_path: str = ":memory:", speedup: float = 10.0, window_ms: int = 800,
    live_perception: bool | None = None, preempt_mode: str = "version_aware_resume",
    semantic_mode: str = "hybrid", use_llm_policy_compiler: bool = False, conformal_alpha: float = 0.03,
    preloaded_bundle=None, ablation: dict[str, bool] | None = None, max_context_tokens: int = 600,
    use_source_priors: bool = False, max_wait_s: float = 5.0, backend_profile: str = "vllm",
    git_commit: str = "", dataset_hash: str = "", sample_interval_ms: int = 0,
    enable_policy_prerouting: bool = False, enable_urgent_short_path: bool = False,
    *, perception_mode: str | None = None, enable_query_memory_view: bool = True,
    enable_slot_entry_freshness: bool = True,
    enable_structured_digest: bool = True,
    runtime_engine: str = "python", go_daemon_url: str | None = None,
) -> ReplayReport:
    if isinstance(policy_mode, ReplayVariant):
        if runtime_engine == "python":
            runtime_engine = policy_mode.runtime_engine
        go_daemon_url = go_daemon_url or policy_mode.go_daemon_url
        enable_policy_prerouting = policy_mode.enable_policy_prerouting
        enable_urgent_short_path = policy_mode.enable_urgent_short_path
        enable_query_memory_view = policy_mode.enable_query_memory_view
        enable_slot_entry_freshness = policy_mode.enable_slot_entry_freshness
        enable_structured_digest = policy_mode.enable_structured_digest
        policy_mode = policy_mode.policy_mode
    if runtime_engine not in ("python", "go"):
        raise ValueError(f"Unknown runtime_engine: {runtime_engine}")
    _validate_perception_mode(perception_mode)
    bundle = preloaded_bundle or load_trace_bundle(
        trace_dir, live_perception, ablation=ablation, use_source_priors=use_source_priors,
        perception_mode=perception_mode,
    )
    manifest, events, chats, supplied_gold, perception_results = bundle
    if perception_mode == "live":
        _require_live_records(events, perception_results)
    trace_id = str(manifest.get("trace_id", Path(trace_dir).name))
    speed = 1.0 if backend_kind == "openai" and speedup == 10.0 else max(0.1, speedup)
    resources = ExitStack()
    started = time.monotonic()
    samples = []
    tasks = []
    runtime = None

    def clock():
        return int((time.monotonic() - started) * 1000 * speed)

    async def sample():
        while True:
            usage = resource.getrusage(resource.RUSAGE_SELF)
            queued, active = runtime.queue_state()
            samples.append({"at_ms": clock(), "queue_depth": queued,
                            "active": active, "cpu_seconds": time.process_time() - cpu_start,
                            "peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)})
            await asyncio.sleep(sample_interval_ms / 1000 / speed)

    try:
        initial, policy = _initial(manifest), _policy(manifest)
        if runtime_engine == "go":
            from pa.go_bridge import GoDaemonProcess, GoPriorityGatewayProxy, GoSQLiteStoreProxy

            daemon = resources.enter_context(GoDaemonProcess(
                db_path, backend=backend_kind, model=model_id, upstream_url=base_url, api_key=api_key,
                speedup=speed, backend_profile=backend_profile, concurrency=concurrency, daemon_url=go_daemon_url,
            ))
            if daemon.health["backend_kind"] != backend_kind:
                raise ValueError("Go daemon backend does not match the requested backend_kind")
            if model_id and model_id != daemon.health["model_id"]:
                raise ValueError("Go daemon model does not match the requested model_id")
            model_id = daemon.health["model_id"]
            run = daemon.client.request("POST", "/v1/runs", {
                "session_mode": "fresh", "concurrency": concurrency, "policy_mode": policy_mode,
                "speedup": speed, "reserve_foreground_slot": policy_mode != "direct",
                "initial_policy": asdict(policy) if policy else None,
            })
            store = resources.enter_context(closing(GoSQLiteStoreProxy(daemon.client, run["run_id"])))
            gateway = GoPriorityGatewayProxy(daemon.client, store.run_id, concurrency, policy_mode != "direct",
                                             preempt_mode, enable_slot_entry_freshness=enable_slot_entry_freshness)
        else:
            store = resources.enter_context(closing(SQLiteStore(db_path)))
            backend = build_backend(backend_kind, model_id, base_url, api_key, speed, backend_profile)
            model_id = backend.model_id
            gateway = PriorityModelGateway(backend, store, concurrency, policy_mode != "direct", preempt_mode, clock)
        runtime = PersonalAgentRuntime(
            policy_mode, gateway, store, clock, store.run_id, initial, policy,
            window_ms, speed, semantic_mode, use_llm_policy_compiler, conformal_alpha,
            max_context_tokens, max_wait_s, ablation, use_source_priors, preempt_mode,
            enable_policy_prerouting=enable_policy_prerouting,
            enable_urgent_short_path=enable_urgent_short_path,
            enable_query_memory_view=enable_query_memory_view,
            enable_slot_entry_freshness=enable_slot_entry_freshness,
            enable_structured_digest=enable_structured_digest,
        )
        config = dict(runtime_engine=runtime_engine, speedup=speed, window_ms=window_ms, semantic_mode=runtime.semantic_mode,
                      perception_mode=perception_mode or "auto",
                      preempt_mode=gateway.preempt_mode, conformal_alpha=conformal_alpha,
                      calibration_source=runtime.wake_gate.calibration_source, tau_drop=runtime.wake_gate.tau_drop,
                      max_context_tokens=max_context_tokens, max_wait_s=max_wait_s, ablation=ablation or {},
                      enable_policy_prerouting=runtime.enable_policy_prerouting,
                      enable_urgent_short_path=runtime.enable_urgent_short_path,
                      enable_query_memory_view=runtime.enable_query_memory_view,
                      enable_slot_entry_freshness=runtime.enable_slot_entry_freshness,
                      enable_structured_digest=runtime.enable_structured_digest,
                      use_source_priors=runtime.use_source_priors, use_llm_policy_compiler=use_llm_policy_compiler,
                      backend_profile=backend_profile if backend_kind == "openai" else "mock",
                      capabilities=asdict(gateway.capabilities))
        metadata = RunMetadata(store.run_id, trace_id, runtime.policy_mode, concurrency, model_id,
                               backend_kind, git_commit, dataset_hash or manifest.get("sha256", ""),
                               json.dumps(config, sort_keys=True), datetime.now(timezone.utc).isoformat())
        store.save_run_metadata(metadata)
        # Stable order for equal timestamps: all ready observations, then foreground arrivals.
        arrivals = [(e.ready_time_ms, e) for e in events] + [(q.at_ms, q) for q in chats]
        arrivals.sort(key=lambda pair: pair[0])
        if runtime_engine == "go":
            gateway.current_utilization()  # Start the daemon's run clock after seeding.
        started = time.monotonic()
        cpu_start = time.process_time()
        sampler = asyncio.create_task(sample()) if sample_interval_ms else None
        if sampler:
            tasks.append(sampler)
        for at, item in arrivals:
            if at > clock():
                await asyncio.sleep((at - clock()) / 1000 / speed)
            if isinstance(item, ChatTurn):
                tasks.append(asyncio.create_task(runtime.handle_chat(item)))
                await asyncio.sleep(0)
            else:
                await runtime.ingest_signal(replace(item, metadata=dict(item.metadata)))
        stream_end = arrivals[-1][0] if arrivals else 0
        if sampler:
            stream_end = max(stream_end, manifest.get("duration_ms", 0))
            await asyncio.sleep(max(0, stream_end - clock()) / 1000 / speed)
        await asyncio.gather(*(t for t in tasks if t is not sampler))
        await runtime.flush_and_drain()
        drain = max(0, clock() - stream_end)
        cpu = time.process_time() - cpu_start
        if sampler:
            sampler.cancel()
            await asyncio.gather(sampler, return_exceptions=True)
        usages = store.list_usage()
        outbox = store.list_outbox()
        # The only file reader of evaluation labels is the post-run scorer.
        gold = supplied_gold if supplied_gold is not None else evaluator.load_gold(trace_dir)
        report = _evaluate_run(trace_id, runtime.policy_mode, concurrency, model_id,
                               runtime, gateway, usages, outbox, gold, perception_results)
        report.metadata = {**asdict(metadata), "config": config}
        if sampler:
            latencies = [q["ttft_ms"] for q in report.chat_replies if not q["is_policy_update"]]
            percentiles = statistics.quantiles(latencies, n=100, method="inclusive") if len(latencies) >= 20 else []
            report.stress = dict(
                samples=samples, duration_ms=stream_end, drain_ms=drain, cpu_seconds=cpu,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                background_starvation_count=sum(u.lane == "background" and u.exec_started_ms is not None
                                                and u.exec_started_ms - u.submitted_ms >= gateway.max_bg_wait_ms
                                                for u in usages),
                chat_ttft_ms=latencies if not percentiles else [],
                chat_ttft_p50_ms=report.chat_ttft_p50_ms,
                chat_ttft_p95_ms=percentiles[94] if percentiles else None,
                chat_ttft_p99_ms=percentiles[98] if percentiles else None,
            )
        return report
    finally:
        if runtime is not None:
            tasks.extend(runtime._tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        resources.close()


async def run_stress_test(intensity="smoke_60s", policy_mode="matter", stress_root="benchmarks/stress",
                          sample_interval_ms=250, enable_policy_prerouting: bool = False,
                          enable_urgent_short_path: bool = False, runtime_engine: str = "python",
                          go_daemon_url: str | None = None, **kwargs):
    if sample_interval_ms <= 0:
        raise ValueError("Sampling interval must be positive")
    path = Path(stress_root) / ("stress_" + intensity.removeprefix("stress_"))
    return await run_replay(path, policy_mode, sample_interval_ms=sample_interval_ms,
                            runtime_engine=runtime_engine, go_daemon_url=go_daemon_url,
                            enable_policy_prerouting=enable_policy_prerouting,
                            enable_urgent_short_path=enable_urgent_short_path, **kwargs)


def _missed_preroutes(gold, outbox, evidence):
    matters = [m for m in gold.get("expected_matters", []) if m.get("expected_action", "notify") == "notify"]
    candidates = {m["matter_id"] for m in matters if evidence.intersection(
        [*m.get("evidence_requirements", []), *m.get("expected_evidence_any", [])]
    )}
    if not candidates:
        return 0
    # Preserve the scorer's full merge, contradiction and forbidden-interruption
    # checks before attributing any individual fact, including late deliveries.
    for entry in outbox:
        if entry["status"] != "delivered" or entry["route"] != ActionRoute.NOTIFY:
            continue
        if evaluator.evaluate_run(gold, [entry]).false_interruptions:
            continue
        clauses = evaluator.analyze_clauses(entry["content"])
        contexts = evaluator._contexts(clauses, matters)
        for matter in matters:
            mid = matter["matter_id"]
            if (mid in candidates and evaluator._actual_ms(entry) >= matter.get("earliest_valid_time_ms", 0)
                    and set(matter.get("evidence_requirements", [])).issubset(entry.get("evidence_refs", []))
                    and evaluator._verify(matter, clauses, contexts[mid] if len(matters) > 1 else None)[0]):
                candidates.remove(mid)
    return len(candidates)


def _evaluate_run(trace_id, policy_mode, concurrency, model_id, runtime, gateway, usages, outbox,
                  gold, perception_results) -> ReplayReport:
    replies = [{**asdict(c), "ttft_ms": c.ttft_ms} for c in runtime.metrics.chat_responses]
    score = evaluator.evaluate_run(gold, outbox, replies)
    signal = [u for u in usages if u.purpose not in ("chat_qa", "policy_compile", "policy_parse")]
    stats = gateway.stats
    store = getattr(runtime, "store", None)
    decisions = store.list_decisions() if store else []
    evidence = set()
    for row in decisions:
        if row["stage"] == "preroute":
            row["skipped_stage_b"] = row["reason"] == "skipped_stage_b=1"
            evidence.add(row["event_id"])
    metrics = runtime.metrics
    if evidence and score.missed_critical_count:
        evidence.update(i.env.evidence_ref for i in runtime._prerouted_items if i.env.evidence_ref)
        metrics.preroute_false_route_count = _missed_preroutes(gold, outbox, evidence)
    return ReplayReport(
        **asdict(score), trace_id=trace_id, run_id=store.run_id if store else "", policy_mode=policy_mode,
        concurrency=concurrency, model_id=model_id, total_signals=runtime.metrics.total_signals,
        llm_calls_total=len(usages), llm_calls_signal=len(signal),
        total_tokens=sum(u.total_tokens for u in usages), signal_tokens=sum(u.total_tokens for u in signal),
        cached_tokens=sum(u.cached_tokens for u in usages),
        uncached_prompt_tokens=sum(u.uncached_prompt_tokens for u in usages),
        completion_tokens=sum(u.completion_tokens for u in usages),
        preempted_tokens=sum(u.total_tokens for u in usages if u.status in ("preempted", "incomplete_aborted")),
        restart_tokens=sum(u.total_tokens for u in usages if u.recovery_action in ("restart", "correct")),
        resume_tokens=sum(u.total_tokens for u in usages if u.recovery_action == "resume"),
        server_reported_tokens=sum(u.total_tokens for u in usages if u.usage_source == "server_reported"),
        estimated_tokens=sum(u.total_tokens for u in usages if u.usage_source == "tokenizer_estimated"),
        mock_simulated_tokens=sum(u.total_tokens for u in usages if u.usage_source == "mock_simulated"),
        preemptions_triggered=stats.preemptions_triggered,
        recovery_stats=asdict(stats) if hasattr(stats, "__dataclass_fields__") else vars(stats),
        chat_ttft_max_ms=max((r["ttft_ms"] for r in replies if not r["is_policy_update"]), default=None),
        critical_notify_p50_ms=int(statistics.median(score.critical_notify_latency_ms))
        if score.critical_notify_latency_ms else None,
        revoked_outbox_count=runtime.metrics.revoked_outbox_count,
        perception_calls=sum(1 + int(p.asr_rechecked) for p in perception_results
                             if not p.skipped_by_tier1 and p.engine != "vad-silence-gate"),
        perception_total_ms=sum(p.latency_ms for p in perception_results),
        outbox_items=outbox, chat_replies=replies, perception_stats=perception_results,
        usage_ledger=[asdict(u) for u in usages], event_decisions=decisions,
        preroute_hits=metrics.preroute_hits, preroute_stage_b_skipped=metrics.preroute_stage_b_skipped,
        preroute_promoted_count=metrics.preroute_promoted_count, preroute_backfill_tokens=metrics.preroute_backfill_tokens,
        preroute_false_route_count=metrics.preroute_false_route_count,
        stage_b_calls=metrics.stage_b_calls, stage_b_tokens=metrics.stage_b_tokens,
        stage_b_wait_p50_ms=metrics.stage_b_wait_p50_ms, stage_b_wait_max_ms=metrics.stage_b_wait_max_ms,
        short_urgent_triggered_count=metrics.short_urgent_triggered_count,
        short_urgent_saved_calls=metrics.short_urgent_saved_calls,
        short_urgent_superseded_corrections=metrics.short_urgent_superseded_corrections,
        fallback_template_count=metrics.fallback_template_count,
        slot_entry_skipped_calls=metrics.slot_entry_skipped_calls,
        slot_entry_discards=metrics.slot_entry_discards, slot_entry_reroutes=metrics.slot_entry_reroutes,
        slot_entry_rebuilds=metrics.slot_entry_rebuilds,
        digest_items_total=metrics.digest_items_total, digest_items_covered=metrics.digest_items_covered,
        digest_items_superseded=metrics.digest_items_superseded, digest_items_uncovered=metrics.digest_items_uncovered,
    )


def _scores(root, *, calibration):
    gate = ConformalWakeGate(tau_alpha=0, use_urgent_hint=False)
    digest = hashlib.sha256()
    scores = []
    for manifest_path in sorted(Path(root).glob("*/manifest.json")):
        folder = manifest_path.parent
        manifest, events, _, _ = load_trace_signals(folder)
        if not manifest.get("counted_in_suite", True):
            continue
        if calibration and manifest.get("split", "calibration") != "calibration":
            raise ValueError(f"Not a calibration trace: {folder}")
        path = folder / "event_labels.json"
        labels = json.loads(path.read_text()) if path.exists() or calibration else None
        if labels is not None and set(labels) != {e.event_id for e in events}:
            raise ValueError(f"Incomplete label coverage: {folder}")
        for source in (manifest_path, folder / "events.jsonl", path):
            if source.exists():
                digest.update(hashlib.sha256(source.read_bytes()).digest())
        reducer = MatterReducer(_initial(manifest))
        gate.reset_stream_state()
        for env in events:
            label = labels[env.event_id]["is_critical_positive"] if labels is not None else None
            if labels is not None and type(label) is not bool:
                raise ValueError(f"Expected a boolean label for {env.event_id}")
            scores.append((gate.decide(env, reducer.matters).score, label))
            reducer.apply(env)
    if not scores:
        raise ValueError(f"No traces in {root}")
    return scores, digest.hexdigest()


def run_conformal_pareto_sweep(
    calibration_root: str | Path = "benchmarks/calibration",
    alphas: tuple[float, ...] = (0.01, 0.03, 0.05, 0.10, 0.20, 0.30),
    *, output_path: str | Path | None = None,
) -> list[ConformalCalibrationResult]:
    scores, dataset_hash = _scores(calibration_root, calibration=True)
    gate = ConformalWakeGate(tau_alpha=0, use_urgent_hint=False)
    config = dict(bias=gate.bias, weights=gate.weights, use_source_priors=False, order="ready_time_ms",
                  context="sequential_reducer", window_size=16)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    results = [gate.calibrate_from_labeled_scores(scores, alpha, dataset_hash, config_hash) for alpha in alphas]
    if output_path is not None:
        path = Path(output_path)
        save_calibration_artifact(path, scores, alphas, dataset_hash, {**config, "config_hash": config_hash})
        data = json.loads(path.read_text())
        data.update(num_samples=len(scores), num_positives=sum(pos for _, pos in scores))
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results


def evaluate_thresholds(root, results):
    scores, _ = _scores(root, calibration=False)
    positives = [s for s, y in scores if y is True]
    negatives = [s for s, y in scores if y is False]
    complete = len(positives) + len(negatives) == len(scores)
    for result in results:
        tau = result.tau_alpha
        yield dict(alpha=result.alpha, tau_alpha=tau, pass_all_fallback=result.pass_all_fallback,
                   num_samples=len(scores), num_labeled=len(positives) + len(negatives),
                   permanent_drop_fnr=sum(s < tau for s in positives) / len(positives)
                   if complete and positives else None,
                   true_negative_filter_rate=sum(s < tau for s in negatives) / len(negatives)
                   if complete and negatives else None,
                   overall_wake_suppression_rate=sum(s < tau for s, _ in scores) / len(scores))


@dataclass(slots=True)
class PreemptionBenchmarkRow:
    preempt_mode: str
    scenario: str
    stage: str
    cache_state: str
    nonce: str
    prompt_bytes: int
    prompt_tokens: int
    chat_ttft_ms: int
    bg_total_done_ms: int
    total_logical_tokens: int
    total_decoded_tokens: int
    cached_tokens_on_resume: int
    preemptions_triggered: int
    resumes_completed: int
    recovery_action: str
    bg_output_preview: str
    usage_ledger: list[dict]
    warmup_ledger: list[dict]
    recovery_stats: dict
    chat_ttfts_ms: list[int]


async def run_preemption_benchmark(
    backend_kind: str = "mock", model_id: str | None = None,
    base_url: str = "http://127.0.0.1:8000/v1", api_key: str = "EMPTY", speedup: float = 1.0,
    cache_state: str = "cold", stage: str = "mid", seed: int = 0,
    backend_profile: str = "vllm",
) -> list[PreemptionBenchmarkRow]:
    if cache_state not in ("cold", "warm") or stage not in STAGES:
        raise ValueError("Unsupported cache state or injection stage")
    speed = 1 if backend_kind == "openai" else max(0.1, speedup)
    rng = random.Random(seed)
    tokenizer = TokenizerAdapter()
    items = "\n".join(f"- [{i}] 第{i}组请在周五 {9+i:02d}:00 前完成材料核对，向负责人提交记录并确认签收。"
                      for i in range(1, 9))
    rows = []
    trials = [(scenario, mode) for scenario in SCENARIOS for mode in PREEMPT_MODES]
    rng.shuffle(trials)
    lengths = {}
    used = set()
    for scenario, mode in trials:
        backend = build_backend(backend_kind, model_id, base_url, api_key, speed, backend_profile)
        store = SQLiteStore()
        start = time.monotonic()

        def clock():
            return int((time.monotonic() - start) * 1000 * speed)

        gateway = PriorityModelGateway(backend, store, 1, False, mode, clock)
        state = MatterState("task:submission", "demo-user", "office", "材料提交")

        def validate(req, partial, now_ms):
            if state.status == "cancelled" or state.rev != req.bound_matter_rev:
                return RecoveryDecision(RecoveryAction.DISCARD, "submission cancelled")
            return RecoveryDecision(RecoveryAction.RESUME, "still valid")

        valid = scenario == "valid_state"
        # Decimal digits are a subset of hex. Match both actual bytes and local token counts.
        for _ in range(1000):
            nonce = str(random.SystemRandom().randrange(10000000, 100000000))
            if nonce in used:
                continue
            marker = f"[批次#{nonce}]"
            bg = GenerationRequest(
                "bg", "preempt", "long_digest" if valid else "signal_matter", "background",
                marker + ("逐条归档以下八项通知，写出时间和跟进方式。" if valid else
                          "为这次集体材料提交编写逐组提醒，列出每组时间和跟进方式。"),
                items if valid else "新状态: " + items.replace("\n", "；"), max_tokens=360,
                bound_matter_key=state.matter_key, bound_matter_rev=state.rev,
                bound_policy_rev=1, recovery_validator=validate,
            )
            fg = GenerationRequest(
                "fg", "preempt", "chat_qa", "foreground", marker + "简洁准确回答用户问题。",
                "当前事项快照:\n- [日程] 今日讨论 14:00 在线举行\n用户提问: 讨论几点开始？",
                max_tokens=48, preemptible=False,
            )
            size = tuple((len(s.encode()), tokenizer.count(s))
                         for req in (bg, fg) for s in (req.system_prompt, req.user_prompt))
            if size == lengths.setdefault(scenario, size):
                used.add(nonce)
                break
        else:
            raise RuntimeError("Could not construct equal-length prompts")
        try:
            if cache_state == "warm":
                for req in (bg, fg):
                    await gateway.execute(replace(req, request_id="warm-" + req.request_id))
            start = time.monotonic()
            bg_task = asyncio.create_task(gateway.execute(bg, priority_rank=2, slack_ms=8000))
            # Target offsets in simulated milliseconds. The ledger preserves actual prefill/decode progress.
            offset = {"prefill": 15, "early": 390, "mid": 1550, "late": 3100, "multi": 620}[stage]
            ttfts = []
            for i in range(3 if stage == "multi" else 1):
                await asyncio.sleep(offset / 1000 / speed)
                if not valid and not i:
                    state.rev += 1
                    state.status = "cancelled"
                answer = await gateway.execute(replace(fg, request_id=f"fg-{i}"), priority_rank=0, slack_ms=200)
                ttfts.append(answer.usage.ttft_ms)
            res = await bg_task
            done = clock() if res.discarded_or_rerouted else res.usage.done_ms
            ledger = store.list_usage()
            usage = [u for u in ledger if not u.request_id.startswith("warm-")]
            rows.append(PreemptionBenchmarkRow(
                mode, scenario, stage, cache_state, nonce, sum(b for b, _ in size[:2]),
                sum(t for _, t in size[:2]), ttfts[0], done, sum(u.total_tokens for u in usage),
                sum(u.completion_tokens for u in usage), gateway.stats.cached_tokens_on_resume,
                gateway.stats.preemptions_triggered, gateway.stats.resumes_completed, res.recovery_action,
                res.text[:56].replace("\n", " "), [asdict(u) for u in usage],
                [asdict(u) for u in ledger if u.request_id.startswith("warm-")], asdict(gateway.stats), ttfts,
            ))
        finally:
            store.close()
    return rows
