"""
Open-loop multimodal replay engine, single-slot Preemption + Prefix-Cache Resume benchmark,
Conformal Risk Pareto calibration sweep, and isolated gold evaluator.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pa.model import (
    GenerationRequest,
    MockLowConcurrencyBackend,
    ModelBackend,
    OpenAICompatibleBackend,
    PriorityModelGateway,
)
from pa.perception import MultimodalPerceptionPipeline, PerceptionResult
from pa.scheduler import PersonalAgentRuntime
from pa.schema import ActionRoute, ChatTurn, MatterState, Modality, SignalEnvelope
from pa.store import SQLiteStore
from pa.wake_gate import ConformalCalibrationResult, ConformalWakeGate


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
    cached_tokens: int
    preemptions_triggered: int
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


@dataclass(slots=True)
class PreemptionBenchmarkRow:
    preempt_mode: str
    chat_ttft_ms: int
    bg_total_done_ms: int
    total_logical_tokens: int
    total_decoded_tokens: int
    cached_tokens_on_resume: int
    preemptions_triggered: int
    resumes_completed: int
    bg_output_preview: str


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
        raw_events.sort(key=lambda e: e.ingest_time_ms)
        perceived_events: list[SignalEnvelope] = []
        for env in raw_events:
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
    preempt_mode: str = "prefix_resume",
    semantic_mode: str = "hybrid",
    use_llm_policy_compiler: bool = False,
    conformal_alpha: float = 0.03,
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
            preempt_mode=preempt_mode if policy_mode == "matter" else "none",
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
            semantic_mode=semantic_mode,
            use_llm_policy_compiler=use_llm_policy_compiler,
            conformal_alpha=conformal_alpha,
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
            gateway=gateway,
            usages=usages,
            outbox=outbox,
            gold=gold,
            perception_results=perception_results,
        )
    finally:
        store.close()


async def run_preemption_benchmark(
    backend_kind: str = "mock",
    model_id: str | None = None,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    speedup: float = 1.0,
) -> list[PreemptionBenchmarkRow]:
    """
    Directly benchmark physical single-slot (concurrency=1) Head-of-Line Blocking elimination:
    Starts a 220-token background multi-item digest on the single GPU slot, injects a live user Chat
    query 220ms into decoding, and compares `none` vs `abort_restart` vs `prefix_resume`.
    """
    eff_speedup = 1.0 if backend_kind == "openai" else max(0.1, speedup)
    results: list[PreemptionBenchmarkRow] = []

    long_bg_prompt = (
        "请逐条详细归档总结以下 8 条实验室延后群聊与办公通知（每条写出主题、关键时间与建议跟进方式，约180字）：\n"
        "- [1] 本周五下午 17:00 差旅与服务器耗材报销贴票截止，交至科研楼 201；\n"
        "- [2] 下周三晚 19:30 开源社区 Agent Runtime 线上技术沙龙直播报名；\n"
        "- [3] 学校图书馆新增 IEEE / ACM 大模型系统论文全文检索权限通知；\n"
        "- [4] 实验室公共 NAS 备份目录月度巡检报告已生成，无异常；\n"
        "- [5] 研究生教务系统本学期学术讲座打卡核对下周一截止；\n"
        "- [6] 课题组周报汇总文档模板已更新至飞书知识库；\n"
        "- [7] 校园网周日凌晨 02:00-04:00 核心交换机例行维护；\n"
        "- [8] 北邮学苑食堂二楼晚餐拼单群消息归档。"
    )

    for mode in ("none", "abort_restart", "prefix_resume"):
        t0 = time.monotonic()

        def clock_ms() -> int:
            return int((time.monotonic() - t0) * 1000.0 * eff_speedup)

        store = SQLiteStore(":memory:")
        try:
            backend = build_backend(
                backend_kind=backend_kind,
                model_id=model_id,
                base_url=base_url,
                api_key=api_key,
                speedup=eff_speedup,
            )
            gateway = PriorityModelGateway(
                backend=backend,
                store=store,
                concurrency=1,
                reserve_foreground_slot=False,
                preempt_mode=mode,
                now_ms_fn=clock_ms,
            )

            bg_req = GenerationRequest(
                request_id=f"bg-{mode}",
                trace_id="preempt-bench",
                purpose="long_digest",
                lane="background",
                system_prompt="你是常驻个人助理后台汇总器。请对每条延后通知分别详细列出事项摘要、时间节点与建议处理动作。",
                user_prompt=f"[归档批次: {mode}]\n{long_bg_prompt}",
                max_tokens=320,
                temperature=0.0,
                preemptible=True,
            )
            fg_req = GenerationRequest(
                request_id=f"fg-{mode}",
                trace_id="preempt-bench",
                purpose="chat_qa",
                lane="foreground",
                system_prompt="你是常驻个人助理。简洁准确回答用户问题。",
                user_prompt="当前事项快照:\n- [meeting:group-weekly rev=3] 组会 10:00 @ 302会议室\n\n用户提问: 我今天组会几点在哪里开？",
                max_tokens=48,
                temperature=0.0,
                preemptible=False,
            )

            bg_task = asyncio.create_task(gateway.execute(bg_req, priority_rank=2, slack_ms=8000))
            # Inject foreground Chat mid-stream after background has decoded several KV blocks
            inject_delay_s = 0.95 if backend_kind == "openai" else (0.28 / eff_speedup)
            await asyncio.sleep(inject_delay_s)
            chat_asked_ms = clock_ms()
            fg_res = await gateway.execute(fg_req, priority_rank=0, slack_ms=200)
            chat_ttft = max(1, fg_res.usage.first_token_ms - chat_asked_ms)
            bg_res = await bg_task
            bg_done = clock_ms()

            usages = store.list_usage()
            total_toks = sum(u.total_tokens for u in usages)
            decoded_toks = sum(u.completion_tokens for u in usages)
            results.append(
                PreemptionBenchmarkRow(
                    preempt_mode=mode,
                    chat_ttft_ms=chat_ttft,
                    bg_total_done_ms=bg_done,
                    total_logical_tokens=total_toks,
                    total_decoded_tokens=decoded_toks,
                    cached_tokens_on_resume=gateway.stats.cached_tokens_on_resume,
                    preemptions_triggered=gateway.stats.preemptions_triggered,
                    resumes_completed=gateway.stats.resumes_completed,
                    bg_output_preview=bg_res.text[:56].replace("\n", " "),
                )
            )
        finally:
            store.close()
    return results


def run_conformal_pareto_sweep(
    traces_root: str | Path,
    alphas: tuple[float, ...] = (0.01, 0.03, 0.05, 0.10, 0.20, 0.30),
) -> list[ConformalCalibrationResult]:
    """Evaluate Split Conformal Risk Control threshold calibration across risk bounds `alpha`."""
    root = Path(traces_root).expanduser().resolve()
    scenario_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("s"))

    gate = ConformalWakeGate()
    labeled_scores: list[tuple[float, bool]] = []
    for sdir in scenario_dirs:
        manifest, events, _, _, _ = load_trace_bundle(sdir, live_perception=True)
        gate.reset_stream_state()
        active_matters = {
            m["matter_key"]: MatterState(
                matter_key=m["matter_key"],
                owner=m.get("owner", "demo-user"),
                scope=m.get("scope", "group-chat"),
                title=m["title"],
                scheduled_time=m.get("scheduled_time", ""),
                location=m.get("location", ""),
                summary=m.get("summary", ""),
            )
            for m in manifest.get("initial_matters", [])
        }
        for env in events:
            feat = gate.extract_features(env, active_matters)
            score = gate.score_features(feat)
            # Ground-truth label: substantive non-ack, non-empty, non-stationary event
            txt = env.observed_text.strip()
            is_pos = bool(txt) and feat.ack_template_flag < 0.5 and (
                feat.polarity_shift > 0
                or feat.alert_severity > 0
                or feat.temporal_density > 0
                or env.urgent_hint
            )
            labeled_scores.append((score, is_pos))

    return [gate.calibrate_from_labeled_scores(labeled_scores, alpha=a) for a in alphas]


def _evaluate_run(
    trace_id: str,
    policy_mode: str,
    concurrency: int,
    model_id: str,
    runtime: PersonalAgentRuntime,
    gateway: PriorityModelGateway,
    usages,
    outbox: list[dict[str, Any]],
    gold: dict[str, Any],
    perception_results: list[PerceptionResult],
) -> ReplayReport:
    total_tokens = sum(u.total_tokens for u in usages)
    cached_tokens = sum(u.cached_tokens for u in usages)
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
        cached_tokens=cached_tokens,
        preemptions_triggered=gateway.stats.preemptions_triggered,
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
