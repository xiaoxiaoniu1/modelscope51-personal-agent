"""Open-loop deterministic multimodal replay engine, live perception integration, and isolated gold evaluator."""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pa.model import MockLowConcurrencyBackend, ModelBackend, OpenAICompatibleBackend, PriorityModelGateway
from pa.perception import MultimodalPerceptionPipeline, PerceptionResult
from pa.scheduler import PersonalAgentRuntime
from pa.schema import ActionRoute, ChatTurn, MatterState, Modality, SignalEnvelope
from pa.store import SQLiteStore


@dataclass(slots=True)
class ReplayReport:
    trace_id: str
    policy_mode: str
    concurrency: int
    model_id: str
    total_signals: int
    llm_calls_total: int
    llm_calls_signal: int
    total_tokens: int
    signal_tokens: int
    chat_ttft_p50_ms: int
    chat_ttft_max_ms: int
    delivered_notify_count: int
    delivered_digest_count: int
    revoked_outbox_count: int
    correction_count: int
    critical_recall: float
    false_interruptions: int
    false_interruption_rate: float
    outbox_items: list[dict[str, Any]]
    chat_replies: list[dict[str, Any]]
    perception_stats: list[PerceptionResult]


def load_trace_bundle(
    trace_dir: str | Path,
    live_perception: bool | None = None,
) -> tuple[
    dict[str, Any],
    list[SignalEnvelope],
    list[ChatTurn],
    dict[str, Any],
    list[PerceptionResult],
]:
    """
    Load multimodal trace bundle.
    When `live_perception=True` (or automatically when manifest sets `requires_live_perception=True`
    or any image/audio event has empty `observed_text`), runs real OCR (Apple Vision / RapidOCR)
    and real ASR (whisper.cpp / faster-whisper) on the `.png` and `.wav` files!
    """
    base = Path(trace_dir).expanduser().resolve()
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))

    raw_events: list[SignalEnvelope] = []
    needs_perception = bool(manifest.get("requires_live_perception", False))
    for line in (base / "events.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        env = SignalEnvelope.from_dict(json.loads(line))
        if env.evidence_ref and not env.evidence_ref.startswith(("im://", "http://", "https://")):
            media_path = base / env.evidence_ref
            if not media_path.exists():
                raise FileNotFoundError(f"Missing multimodal evidence file referenced in trace: {media_path}")
        if env.modality in (Modality.IMAGE, Modality.AUDIO) and not env.observed_text.strip():
            needs_perception = True
        raw_events.append(env)

    run_live = needs_perception if live_perception is None else live_perception
    perception_results: list[PerceptionResult] = []

    if run_live:
        pipeline = MultimodalPerceptionPipeline()
        # Process in ingest_time order so stateful frame-diff reflects true arrival sequence
        raw_events.sort(key=lambda e: e.ingest_time_ms)
        perceived_events: list[SignalEnvelope] = []
        for env in raw_events:
            # Keep deterministic trace ready_time_ms for reproducible replay clock alignment while recording real latency
            p_env, p_res = pipeline.process_envelope(env, trace_dir=base, update_ready_time=False)
            perceived_events.append(p_env)
            if env.modality in (Modality.IMAGE, Modality.AUDIO):
                perception_results.append(p_res)
        events = perceived_events
    else:
        events = raw_events

    events.sort(key=lambda e: e.ready_time_ms)

    chats: list[ChatTurn] = []
    chat_file = base / "chat.jsonl"
    if chat_file.exists():
        for line in chat_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                chats.append(ChatTurn.from_dict(json.loads(line)))
    chats.sort(key=lambda c: c.at_ms)

    gold_file = base / "gold.json"
    gold = json.loads(gold_file.read_text(encoding="utf-8")) if gold_file.exists() else {}
    return manifest, events, chats, gold, perception_results


def build_backend(
    backend_kind: str,
    model_id: str | None = None,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    speedup: float = 10.0,
) -> ModelBackend:
    if backend_kind == "mock":
        return MockLowConcurrencyBackend(
            model_id=model_id or "mock-qwen3-4b-q4",
            speedup=speedup,
        )
    if backend_kind == "openai":
        return OpenAICompatibleBackend(
            base_url=base_url,
            model_id=model_id or "qwen3-4b",
            api_key=api_key,
        )
    raise ValueError(f"Unknown backend_kind: {backend_kind}")


async def run_replay(
    trace_dir: str | Path,
    policy_mode: str,
    concurrency: int = 1,
    backend_kind: str = "mock",
    model_id: str | None = None,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    db_path: str = ":memory:",
    speedup: float = 10.0,
    window_ms: int = 800,
    live_perception: bool | None = None,
    preloaded_bundle: tuple[dict[str, Any], list[SignalEnvelope], list[ChatTurn], dict[str, Any], list[PerceptionResult]] | None = None,
) -> ReplayReport:
    if preloaded_bundle is not None:
        manifest, events, chats, gold, perception_results = preloaded_bundle
    else:
        manifest, events, chats, gold, perception_results = load_trace_bundle(
            trace_dir, live_perception=live_perception
        )
    trace_id = str(manifest.get("trace_id", Path(trace_dir).name))

    effective_speedup = 1.0 if backend_kind == "openai" and speedup == 10.0 else max(0.1, speedup)
    t0 = time.monotonic()

    def trace_clock_ms() -> int:
        return int((time.monotonic() - t0) * 1000.0 * effective_speedup)

    store = SQLiteStore(db_path=db_path)
    try:
        backend = build_backend(
            backend_kind=backend_kind,
            model_id=model_id,
            base_url=base_url,
            api_key=api_key,
            speedup=effective_speedup,
        )
        gateway = PriorityModelGateway(
            backend=backend,
            store=store,
            concurrency=concurrency,
            reserve_foreground_slot=(policy_mode != "direct"),
            now_ms_fn=trace_clock_ms,
        )

        init_matters = [
            MatterState(
                matter_key=m["matter_key"],
                owner=m.get("owner", "demo-user"),
                scope=m.get("scope", "group-chat"),
                title=m["title"],
                rev=int(m.get("rev", 1)),
                scheduled_time=m.get("scheduled_time", ""),
                location=m.get("location", ""),
                status=m.get("status", "active"),
                summary=m.get("summary", ""),
                last_event_time_ms=int(m.get("last_event_time_ms", 0)),
            )
            for m in manifest.get("initial_matters", [])
        ]

        runtime = PersonalAgentRuntime(
            policy_mode=policy_mode,
            gateway=gateway,
            store=store,
            now_ms_fn=trace_clock_ms,
            trace_id=trace_id,
            initial_matters=init_matters,
            window_ms=window_ms,
            speedup=effective_speedup,
        )

        async def _feed_events() -> None:
            for env in events:
                wait_ms = env.ready_time_ms - trace_clock_ms()
                if wait_ms > 0:
                    await asyncio.sleep((wait_ms / 1000.0) / effective_speedup)
                await runtime.ingest_signal(env)

        chat_tasks: list[asyncio.Task] = []

        async def _feed_chats() -> None:
            for turn in chats:
                wait_ms = turn.at_ms - trace_clock_ms()
                if wait_ms > 0:
                    await asyncio.sleep((wait_ms / 1000.0) / effective_speedup)
                chat_tasks.append(asyncio.create_task(runtime.handle_chat(turn)))

        await asyncio.gather(_feed_events(), _feed_chats())
        if chat_tasks:
            await asyncio.gather(*chat_tasks)
        await runtime.flush_and_drain()

        usages = store.list_usage()
        outbox = store.list_outbox()
        return _evaluate_run(
            trace_id=trace_id,
            policy_mode=policy_mode,
            concurrency=concurrency,
            model_id=backend.model_id,
            runtime=runtime,
            usages=usages,
            outbox=outbox,
            gold=gold,
            perception_results=perception_results,
        )
    finally:
        store.close()


def _evaluate_run(
    trace_id: str,
    policy_mode: str,
    concurrency: int,
    model_id: str,
    runtime: PersonalAgentRuntime,
    usages,
    outbox: list[dict[str, Any]],
    gold: dict[str, Any],
    perception_results: list[PerceptionResult],
) -> ReplayReport:
    total_tokens = sum(u.total_tokens for u in usages)
    signal_usages = [u for u in usages if u.purpose != "chat_qa"]
    signal_tokens = sum(u.total_tokens for u in signal_usages)

    qa_ttfts = [c.ttft_ms for c in runtime.metrics.chat_responses if not c.is_policy_update]
    ttft_p50 = int(statistics.median(qa_ttfts)) if qa_ttfts else 0
    ttft_max = max(qa_ttfts) if qa_ttfts else 0

    delivered_notifies = [
        o for o in outbox if o["status"] == "delivered" and o["route"] == ActionRoute.NOTIFY.value
    ]
    delivered_digests = [
        o for o in outbox if o["status"] == "delivered" and o["route"] == ActionRoute.DIGEST.value
    ]

    required = gold.get("required_notifications", [])
    matched_gold = 0
    claimed_delivery_ids: set[str] = set()
    for req_item in required:
        must_contain_any = req_item.get("must_contain_any", [])
        for d in delivered_notifies:
            if d["delivery_id"] in claimed_delivery_ids:
                continue
            if any(kw.lower() in d["content"].lower() for kw in must_contain_any):
                matched_gold += 1
                claimed_delivery_ids.add(d["delivery_id"])
                break
    critical_recall = (matched_gold / len(required)) if required else 1.0

    forbidden_after_ms: list[dict[str, Any]] = gold.get("forbidden_notifications", [])
    false_interruptions = 0
    for d in delivered_notifies:
        is_forbidden = False
        for rule in forbidden_after_ms:
            after_ms = int(rule.get("after_ms", 0))
            bad_kws = rule.get("keywords", [])
            if int(d["trigger_ready_ms"]) >= after_ms and any(
                kw in d["content"] or any(kw in ref for ref in d["evidence_refs"]) for kw in bad_kws
            ):
                is_forbidden = True
                break
        if is_forbidden or (required and d["delivery_id"] not in claimed_delivery_ids):
            false_interruptions += 1

    false_rate = (false_interruptions / len(delivered_notifies)) if delivered_notifies else 0.0

    return ReplayReport(
        trace_id=trace_id,
        policy_mode=policy_mode,
        concurrency=concurrency,
        model_id=model_id,
        total_signals=runtime.metrics.total_signals,
        llm_calls_total=len(usages),
        llm_calls_signal=len(signal_usages),
        total_tokens=total_tokens,
        signal_tokens=signal_tokens,
        chat_ttft_p50_ms=ttft_p50,
        chat_ttft_max_ms=ttft_max,
        delivered_notify_count=len(delivered_notifies),
        delivered_digest_count=len(delivered_digests),
        revoked_outbox_count=runtime.metrics.revoked_outbox_count,
        correction_count=runtime.metrics.correction_sent_count,
        critical_recall=critical_recall,
        false_interruptions=false_interruptions,
        false_interruption_rate=false_rate,
        outbox_items=outbox,
        chat_replies=[
            {
                "chat_id": c.chat_id,
                "ttft_ms": c.ttft_ms,
                "is_policy_update": c.is_policy_update,
                "reply": c.reply,
            }
            for c in runtime.metrics.chat_responses
        ],
        perception_stats=perception_results,
    )
