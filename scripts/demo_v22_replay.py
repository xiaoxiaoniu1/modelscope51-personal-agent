#!/usr/bin/env python3
"""60-90s reproducible multimodal replay demo for ModelScope 5.1 (Mock, Recorded RTX 3090 log, or Live vLLM)."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

from pa.replay import load_trace_bundle, run_replay

ROOT = Path(__file__).resolve().parents[1]
DEMO_TRACE = ROOT / "benchmarks/demo_interview_focus"
RECORDED_DEMO_JSON = ROOT / "artifacts/experiments/qwen35_9b_v22_eval/demo_interview_focus_recorded.json"

MODE_BANNERS = {
    "mock": "离线 Mock 规则仿真（仅演示事件流转、版本覆盖与账本结构，不代表真实大模型准确率或延迟）",
    "recorded": "GPU 集群 (2×RTX 3090 TP=2) + Qwen/Qwen3.5-9B (vLLM 0.26.0, 应用单槽 concurrency=1) 实测账本回放",
    "live": "GPU 集群 (2×RTX 3090 TP=2) + Qwen/Qwen3.5-9B (vLLM 0.26.0, 应用单槽 concurrency=1) 现场实时推理",
}


def _step_sleep(pace_seconds: float, steps: int) -> None:
    if pace_seconds > 0 and steps > 0:
        time.sleep(pace_seconds / steps)


def render_demo_comparison(b0: dict, agent: dict, *, mode_key: str, pace_seconds: float, variant_label: str) -> None:
    print("=" * 88)
    print("ModelScope AI 公开赛 2027 · 课题 5.1 单槽事件驱动 Personal Agent 可复现回放演示")
    print(f"运行模式声明: 【{MODE_BANNERS[mode_key]}】")
    print(f"演示素材目录: {DEMO_TRACE.relative_to(ROOT)} (MIT 开源合成三模态示例：IM 群聊 + 本机截图 + 外部语音)")
    print("=" * 88)

    steps = 7
    print("\n[1/7] 用户对话动态设定专注规则 (t = 50 ms)")
    pol_turns = [c for c in agent["chat_replies"] if c.get("is_policy_update")]
    for c in pol_turns:
        print(f"  - 用户指令: “只提醒我面试变化，其他消息晚点汇总” -> {c['reply']}")
    _step_sleep(pace_seconds, steps)

    print("\n[2/7] 多模态输入与本地粗细粒度感知结果 (IM 文本 + Apple Vision OCR + whisper.cpp)")
    for p in agent.get("perception_stats", []):
        print(
            f"  - 事件={p['event_id']} | 模态={p['modality']} | 引擎={p['engine']} "
            f"| 最低置信度={p.get('min_confidence', 1.0):.3f} | 耗时={p['latency_ms']}ms\n"
            f"    提取文本: {p['extracted_text']}"
        )
    _step_sleep(pace_seconds, steps)

    print("\n[3/7] 逐事件门控、预路由、状态归约与版本覆盖轨迹 (OpenViking 风格先归档后决策)")
    by_evt: dict[str, list[dict]] = {}
    for d in agent.get("event_decisions", []):
        by_evt.setdefault(d["event_id"], []).append(d)
    for eid, decs in by_evt.items():
        chain = " -> ".join(
            f"{d['stage']}:{d['decision']}"
            + (f"(rev={d['matter_rev']},pol={d['policy_rev']})" if d.get("matter_rev") else "")
            + (f"[{d['reason']}]" if d.get("reason") else "")
            for d in decs
        )
        print(f"  - {eid:<16} ({decs[0].get('opaque_event_id','')}): {chain}")
    _step_sleep(pace_seconds, steps)

    print("\n[4/7] 用户中途插话提问与按事项依赖等待观测")
    for c in agent["chat_replies"]:
        if c.get("is_policy_update"):
            continue
        print(
            f"  - 提问时刻={c['asked_ms']}ms | 在线判定关联={c.get('inferred_dependent')} "
            f"| 依赖等待={c.get('waited_dependency_ms', 0)}ms | 超时={c.get('dependency_timed_out')}\n"
            f"  - 读取最新快照版本={c.get('snapshot_matter_revs')} | 首字延迟(TTFT)={c.get('ttft_ms')}ms\n"
            f"  - 助手回答: {c['reply']}"
        )
    _step_sleep(pace_seconds, steps)

    print(f"\n[5/7] 主动提醒投递对比：仅送达当前有效版本 vs 逐条直推 (已撤销旧草稿={agent['revoked_outbox_count']} 条)")
    print(f"  [{variant_label} 实际送达的即时提醒]:")
    for o in agent["outbox_items"]:
        if o["route"] == "notify" and o["status"] == "delivered":
            print(
                f"    * [{o['delivery_id']}] matter={o['matter_key']} rev={o['matter_rev']} "
                f"policy=v{o['policy_rev']} delivered={o['delivered_ms']}ms\n"
                f"      证据={o['evidence_refs']} | 内容: {o['content']}"
            )
    print(f"  [B0 逐条直推实际送达的即时提醒 (共 {b0['delivered_notify_count']} 条)]:")
    for o in b0["outbox_items"]:
        if o["route"] == "notify" and o["status"] == "delivered":
            print(f"    * [{o['delivery_id']}] delivered={o['delivered_ms']}ms | 内容: {o['content'][:92]}")
    _step_sleep(pace_seconds, steps)

    print("\n[6/7] 专注期结束/排空阶段交付的晚点汇总 (Digest)")
    for o in agent["outbox_items"]:
        if o["route"] == "digest" and o["status"] == "delivered":
            print(f"  - [{o['delivery_id']}] 覆盖证据={o['evidence_refs']}\n    {o['content']}")
    _step_sleep(pace_seconds, steps)

    b0_tok = b0["total_tokens"]
    a_tok = agent["total_tokens"]
    saving = (1.0 - a_tok / b0_tok) * 100.0 if b0_tok else 0.0
    print("\n[7/7] 同输入、同模型双方案完整逻辑 Token 与质量对账单")
    print("-" * 88)
    print(f"{'指标':<30} | {'B0 (direct 逐条直推)':<24} | {variant_label:<26}")
    print("-" * 88)
    print(f"{'全链路逻辑 Token (All Logical)':<28} | {b0_tok:<24} | {a_tok} (节省 {saving:.2f}%)")
    print(f"{'模型请求总次数 (LLM Calls)':<29} | {b0['llm_calls_total']:<24} | {agent['llm_calls_total']}")
    print(
        f"{'服务端精确 / 估算 / Mock Token':<27} | "
        f"{b0['server_reported_tokens']}/{b0['estimated_tokens']}/{b0['mock_simulated_tokens']:<16} | "
        f"{agent['server_reported_tokens']}/{agent['estimated_tokens']}/{agent['mock_simulated_tokens']}"
    )
    print(
        f"{'预路由命中 / 短提醒通道触发':<27} | {'0 / 0':<24} | "
        f"{agent.get('preroute_hits', 0)} / {agent.get('short_urgent_triggered_count', 0)}"
    )
    print(
        f"{'最终关键召回 / 按时关键召回':<27} | "
        f"{b0['eventual_critical_recall']*100:.1f}% / {b0['on_time_critical_recall']*100:.1f}%{'':<9} | "
        f"{agent['eventual_critical_recall']*100:.1f}% / {agent['on_time_critical_recall']*100:.1f}%"
    )
    print(f"{'误打扰次数 (过期/无关打断)':<27} | {b0['false_interruptions']:<24} | {agent['false_interruptions']}")
    print(f"{'前台插话首字延迟 (TTFT ms)':<28} | {str(b0['chat_ttft_p50_ms']):<24} | {str(agent['chat_ttft_p50_ms'])}")
    print("-" * 88)
    print("典型失败案例与局限性入口: docs/experiments/failure-analysis.md & docs/review/v21-audit-and-v22-plan.md")


async def run_live_or_mock(args: argparse.Namespace) -> tuple[dict, dict]:
    is_live = args.mode == "live"
    backend = "openai" if is_live else "mock"
    speedup = 1.0 if is_live else args.mock_speedup
    bundle = load_trace_bundle(DEMO_TRACE, live_perception=True)
    b0_rep = await run_replay(
        DEMO_TRACE, "direct", concurrency=1, backend_kind=backend, model_id=args.model,
        base_url=args.base_url, speedup=speedup, preloaded_bundle=bundle, max_context_tokens=600,
    )
    a_rep = await run_replay(
        DEMO_TRACE, "matter", concurrency=1, backend_kind=backend, model_id=args.model,
        base_url=args.base_url, speedup=speedup, preloaded_bundle=bundle, max_context_tokens=600,
        enable_policy_prerouting=True, enable_urgent_short_path=args.short_path,
    )
    b0_dict, a_dict = asdict(b0_rep), asdict(a_rep)
    if args.save_recorded:
        out_p = Path(args.save_recorded)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"B0": b0_dict, "Agent": a_dict, "short_path": args.short_path},
                                    ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return b0_dict, a_dict


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["mock", "recorded", "live"], default="recorded" if RECORDED_DEMO_JSON.is_file() else "mock")
    p.add_argument("--pace-seconds", type=float, default=65.0, help="Target terminal walkthrough duration (60-90s recommended; 0 for instant)")
    p.add_argument("--base-url", default="http://127.0.0.1:18029/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--mock-speedup", type=float, default=50.0)
    p.add_argument("--short-path", action="store_true", default=True)
    p.add_argument("--no-short-path", dest="short_path", action="store_false")
    p.add_argument("--save-recorded", help="Optional JSON output path when capturing a live GPU run")
    args = p.parse_args()

    t0 = time.monotonic()
    if args.mode == "recorded":
        if not RECORDED_DEMO_JSON.is_file():
            raise SystemExit(f"Recorded GPU ledger not found at {RECORDED_DEMO_JSON}; use --mode mock or --mode live.")
        payload = json.loads(RECORDED_DEMO_JSON.read_text(encoding="utf-8"))
        b0_dict, a_dict = payload["B0"], payload["Agent"]
        label = "A-short (预路由+短提醒)" if payload.get("short_path", True) else "A-preroute (策略预路由)"
        pace = args.pace_seconds
    elif args.mode == "live":
        b0_dict, a_dict = asyncio.run(run_live_or_mock(args))
        label = "A-short (预路由+短提醒)" if args.short_path else "A-preroute (策略预路由)"
        elapsed = time.monotonic() - t0
        pace = max(0.0, args.pace_seconds - elapsed) if args.pace_seconds > 0 else 0.0
    else:
        b0_dict, a_dict = asyncio.run(run_live_or_mock(args))
        label = "A-short (Mock 预路由+短提醒)" if args.short_path else "A-preroute (Mock 预路由)"
        elapsed = time.monotonic() - t0
        pace = max(0.0, args.pace_seconds - elapsed) if args.pace_seconds > 0 else 0.0

    render_demo_comparison(b0_dict, a_dict, mode_key=args.mode, pace_seconds=pace, variant_label=label)


if __name__ == "__main__":
    main()
