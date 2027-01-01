#!/usr/bin/env python3
"""Build deterministic, 100% real-ledger data bundle for the PA-51 interactive web studio.

Reads ONLY MIT-licensed public traces under benchmarks/ and recorded Qwen/Qwen3.5-9B
runs under artifacts/experiments/ (zero private chat text, zero mock fabrication).
"""

from __future__ import annotations

import json
import pathlib
import shutil
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
STUDIO = ROOT / "studio"
DATA_DIR = STUDIO / "data"
MEDIA_DIR = STUDIO / "media"

SCENARIO_SPECS = [
    {
        "id": "demo_interview_focus",
        "title": "面试连续改期与过期草稿撤回",
        "subtitle": "60s 官方三模态主演示 · IM + 日历截图 OCR + 中文语音 + 1ms 抢占",
        "badge": "0 误打扰 · 撤回旧草稿",
        "trace_dir": "benchmarks/demo_interview_focus",
        "source_kind": "demo_recorded",
        "source_file": "artifacts/experiments/qwen35_9b_v22_eval/demo_interview_focus_recorded.json",
        "hardware_note": "Qwen/Qwen3.5-9B (vLLM 0.26.0, C=1, Mock=0)",
        "highlight": "用户设定“只提醒面试变化”后，日历截图改 14:30、语音再改 15:30，中途插话毫秒级抢占，自动撤销过期 14:30 草稿，仅送达最终 rev=3。",
    },
    {
        "id": "s1_lab_meeting_storm",
        "title": "组会反复改期 + 附和刷屏风暴",
        "subtitle": "S1 单卡 Go 引擎 · 28 次直推压缩至 3 次调用 · 首字快 68.6×",
        "badge": "省 88.8% Token",
        "trace_dir": "benchmarks/traces/s1_lab_meeting_storm",
        "source_kind": "v101_jsonl",
        "source_file": "artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/batch7_s1_s12_all3seeds_live.jsonl",
        "seed": 51,
        "hardware_note": "1×RTX 3090 TP=1 --max-num-seqs 1 · Go 守护进程 (commit 95c8656)",
        "highlight": "群内密集刷屏“收到/+1”与多次改期时，CRC 门控拦截全部附和噪音，Go 网关触发 SSE 抢占并完成前缀续写，前台提问从 11.38 秒压至 166 ms。",
    },
    {
        "id": "wg06_project_group_debate_mentor_override",
        "title": "微信群多人争论 + 导师拍板改期",
        "subtitle": "WG06 真实微信群骨架 · 进槽前 0-Token 作废 · 问答 100%",
        "badge": "TTFT 快 10.6× · 0-Token 作废",
        "trace_dir": "benchmarks/streambench/wechat_group_v1/wg06_project_group_debate_mentor_override",
        "source_kind": "v101_jsonl",
        "source_file": "artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/batch6_wechat_group_v1_live.jsonl",
        "hardware_note": "1×RTX 3090 TP=1 --max-num-seqs 1 · Go 守护进程 (commit 95c8656)",
        "highlight": "多名群成员七嘴八舌讨论后由导师发图文拍板最终评审时间：多发言人前缀归约合并为单一事项，Go 进槽前新鲜度栅栏直接 0-Token 作废旧草稿。",
    },
    {
        "id": "wg02_dev_sidechat_vs_alert_3modal",
        "title": "研发群日常闲聊 vs 三模态故障报警",
        "subtitle": "WG02 真实微信群三模态 · 文字 + 报警海报 + 普通话语音",
        "badge": "三模态实时抢占 · QA 100%",
        "trace_dir": "benchmarks/streambench/wechat_group_v1/wg02_dev_sidechat_vs_alert_3modal",
        "source_kind": "v101_jsonl",
        "source_file": "artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/batch6_wechat_group_v1_live.jsonl",
        "hardware_note": "1×RTX 3090 TP=1 --max-num-seqs 1 · Go 守护进程 (commit 95c8656)",
        "highlight": "研发群高频闲聊夹杂真实截图与语音故障插报，准确过滤闲聊、及时送达故障提醒并在前台提问时触发单槽毫秒抢占。",
    },
    {
        "id": "wg03_college_duplicate_poster_tier1_dedup",
        "title": "学院通知群重复海报像素去重",
        "subtitle": "WG03 真实微信群三模态 · Tier-1 SHA-256 帧去重 · QA 100%",
        "badge": "重复海报秒去重 · 省 44.8%",
        "trace_dir": "benchmarks/streambench/wechat_group_v1/wg03_college_duplicate_poster_tier1_dedup",
        "source_kind": "v101_jsonl",
        "source_file": "artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/batch6_wechat_group_v1_live.jsonl",
        "hardware_note": "1×RTX 3090 TP=1 --max-num-seqs 1 · Go 守护进程 (commit 95c8656)",
        "highlight": "多个转发者连发相同学院通知海报时，Tier-1 像素哈希秒级跳过重复 OCR 与推理，仅在截止日期真正更新时唤醒更新。",
    },
    {
        "id": "s10_in_flight_invalidation_recovery",
        "title": "后台推理中途状态/规则失效恢复",
        "subtitle": "S10 单卡 Go 引擎 · 2 次真实 SSE 抢占与五动作恢复",
        "badge": "五动作业务有效性恢复",
        "trace_dir": "benchmarks/blind_test/s10_in_flight_invalidation_recovery",
        "source_kind": "v101_jsonl",
        "source_file": "artifacts/experiments/qwen35_9b_v101_go_fullscale_eval/batch7_s1_s12_all3seeds_live.jsonl",
        "seed": 51,
        "hardware_note": "1×RTX 3090 TP=1 --max-num-seqs 1 · Go 守护进程 (commit 95c8656)",
        "highlight": "后台正在生成提醒时前台插话与状态变更同时到来，Go 恢复控制器在重获槽位前核验 (matter_rev, policy_rev)，按最新状态安全重算或作废，杜绝残缺/过期投递。",
    },
]


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def copy_trace_media(trace_dir: pathlib.Path, scenario_id: str, events: list[dict[str, Any]]) -> dict[str, str]:
    """Copy referenced public PNG/WAV files for this scenario into studio/media/<scenario_id>_*."""
    mapping: dict[str, str] = {}
    for ev in events:
        ref = str(ev.get("evidence_ref") or "").strip()
        if not ref:
            continue
        cand = trace_dir / ref
        if not cand.exists():
            cand = trace_dir / "media" / pathlib.Path(ref).name
        if not cand.exists():
            cand = ROOT / ref
        if cand.exists() and cand.is_file() and cand.suffix.lower() in {".png", ".jpg", ".jpeg", ".wav"}:
            out_name = f"{scenario_id}__{cand.name}"
            shutil.copy2(cand, MEDIA_DIR / out_name)
            mapping[ref] = f"media/{out_name}"
    return mapping


def compact_usage(usage_ledger: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for u in usage_ledger:
        start = u.get("exec_started_ms")
        if start is None:
            start = u.get("submitted_ms", 0)
        end = u.get("slot_released_ms") or u.get("done_ms") or u.get("abort_requested_ms") or start
        if end < start:
            end = start
        ft = u.get("first_token_ms")
        ttft = (ft - u.get("submitted_ms", start)) if (ft is not None and u.get("submitted_ms") is not None) else None
        out.append({
            "request_id": u.get("request_id", ""),
            "attempt": u.get("attempt", 1),
            "purpose": u.get("purpose", ""),
            "lane": u.get("lane", "background"),
            "submitted_ms": u.get("submitted_ms", start),
            "exec_started_ms": start,
            "first_token_ms": ft,
            "abort_requested_ms": u.get("abort_requested_ms"),
            "done_ms": u.get("done_ms", end),
            "slot_released_ms": end,
            "ttft_ms": ttft,
            "prompt_tokens": u.get("prompt_tokens", 0),
            "completion_tokens": u.get("completion_tokens", 0),
            "total_tokens": u.get("prompt_tokens", 0) + u.get("completion_tokens", 0),
            "status": u.get("status", "ok"),
            "recovery_action": u.get("recovery_action", "none"),
            "usage_source": u.get("usage_source", "server_reported"),
        })
    return out


def compact_run(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "variant": run.get("variant", ""),
        "model_id": run.get("model_id", "Qwen/Qwen3.5-9B"),
        "total_tokens": run.get("total_tokens", 0),
        "server_reported_tokens": run.get("server_reported_tokens", 0),
        "estimated_tokens": run.get("estimated_tokens", 0),
        "mock_simulated_tokens": run.get("mock_simulated_tokens", 0),
        "llm_calls_total": run.get("llm_calls_total", 0),
        "stage_b_calls": run.get("stage_b_calls", 0),
        "preroute_hits": run.get("preroute_hits", 0),
        "short_urgent_triggered_count": run.get("short_urgent_triggered_count", 0),
        "preemptions_triggered": run.get("preemptions_triggered", 0),
        "slot_entry_discards": run.get("slot_entry_discards", 0),
        "slot_entry_rebuilds": run.get("slot_entry_rebuilds", 0),
        "revoked_outbox_count": run.get("revoked_outbox_count", 0),
        "false_interruptions": run.get("false_interruptions", 0),
        "eventual_critical_recall": run.get("eventual_critical_recall"),
        "on_time_critical_recall": run.get("on_time_critical_recall"),
        "chat_accuracy": run.get("chat_accuracy"),
        "digest_recall": run.get("digest_recall"),
        "chat_ttft_p50_ms": run.get("chat_ttft_p50_ms"),
        "chat_ttft_max_ms": run.get("chat_ttft_max_ms"),
        "recovery_stats": run.get("recovery_stats", {}),
        "perception_stats": [
            {
                "event_id": p.get("event_id"),
                "modality": p.get("modality"),
                "evidence_ref": p.get("evidence_ref"),
                "engine": p.get("engine"),
                "latency_ms": p.get("latency_ms"),
                "min_confidence": p.get("min_confidence"),
                "skipped_by_tier1": p.get("skipped_by_tier1", False),
                "skipped_by_tier2": p.get("skipped_by_tier2", False),
                "fine_roi_rechecked": p.get("fine_roi_rechecked", False),
                "asr_rechecked": p.get("asr_rechecked", False),
                "extracted_text": p.get("extracted_text", ""),
            }
            for p in run.get("perception_stats", [])
        ],
        "event_decisions": [
            {
                "seq": d.get("seq"),
                "event_id": d.get("event_id"),
                "opaque_event_id": d.get("opaque_event_id"),
                "stage": d.get("stage"),
                "decision": d.get("decision"),
                "reason": d.get("reason", ""),
                "score": round(d["score"], 4) if isinstance(d.get("score"), (int, float)) else None,
                "tau_drop": round(d["tau_drop"], 4) if isinstance(d.get("tau_drop"), (int, float)) else None,
                "matter_key": d.get("matter_key", ""),
                "matter_rev": d.get("matter_rev"),
                "policy_rev": d.get("policy_rev"),
                "at_ms": d.get("at_ms", 0),
            }
            for d in run.get("event_decisions", [])
        ],
        "chat_replies": [
            {
                "turn_id": c.get("turn_id"),
                "asked_ms": c.get("asked_ms", 0),
                "text": c.get("text", ""),
                "reply": c.get("reply", ""),
                "is_policy_update": c.get("is_policy_update", False),
                "ttft_ms": c.get("ttft_ms"),
                "waited_dependency_ms": c.get("waited_dependency_ms", c.get("dependency_wait_ms", 0)),
                "inferred_dependent": c.get("inferred_dependent"),
                "snapshot_matter_revs": c.get("snapshot_matter_revs"),
            }
            for c in run.get("chat_replies", [])
        ],
        "outbox_items": [
            {
                "delivery_id": o.get("delivery_id"),
                "route": o.get("route"),
                "status": o.get("status"),
                "matter_key": o.get("matter_key"),
                "matter_rev": o.get("matter_rev"),
                "policy_rev": o.get("policy_rev"),
                "created_ms": o.get("created_ms", 0),
                "delivered_ms": o.get("delivered_ms"),
                "revoke_reason": o.get("revoke_reason", ""),
                "evidence_refs": o.get("evidence_refs", []),
                "content": o.get("content", ""),
            }
            for o in run.get("outbox_items", [])
        ],
        "usage_ledger": compact_usage(run.get("usage_ledger", [])),
    }


def load_benchmark_summary() -> dict[str, Any]:
    pub = ROOT / "artifacts/experiments/qwen35_9b_v101_go_fullscale_eval"
    s_all = json.loads((pub / "summary_all_310_public_runs.json").read_text(encoding="utf-8"))
    s_p96 = json.loads((pub / "summary_batch7_parametric96_live.json").read_text(encoding="utf-8"))
    s_s12 = json.loads((pub / "summary_batch7_s1_s12_all3seeds_live.json").read_text(encoding="utf-8"))
    s_str = json.loads((pub / "summary_batch3_stress_300s_live.json").read_text(encoding="utf-8"))
    s_ch = json.loads((pub / "summary_batch4_challenge_v1_live.json").read_text(encoding="utf-8"))
    s_wx = json.loads((pub / "summary_batch5_wechat_burst_v1_live.json").read_text(encoding="utf-8"))
    s_wg = json.loads((pub / "summary_batch6_wechat_group_v1_live.json").read_text(encoding="utf-8"))
    s_w1 = json.loads((ROOT / "artifacts/experiments/qwen35_9b_v101_wechat_1v1_60win_numeric/summary_wechat_pilot_numeric.json").read_text(encoding="utf-8"))
    s_w9 = json.loads((ROOT / "artifacts/experiments/qwen35_9b_v101_wechat_group_scale_numeric/summary_wechat_group_multimodal_numeric.json").read_text(encoding="utf-8"))

    suites = [
        {
            "key": "parametric_96",
            "label": "96 条三模态参数化全集",
            "category": "public_scored",
            "runs": 192,
            "signals": 3840,
            "b0_tokens": s_p96["B0"]["total_tokens"],
            "a_tokens": s_p96["A-v23-m3"]["total_tokens"],
            "saving_pct": round(s_p96["A-v23-m3"]["token_saving_vs_same_batch_b0"] * 100, 2),
            "ci95": [round(x * 100, 2) for x in s_all["bootstrap_ci95"]["parametric_96"]["ci95"]],
            "b0_calls": s_p96["B0"]["llm_calls_total"],
            "a_calls": s_p96["A-v23-m3"]["llm_calls_total"],
            "b0_ttft_p50": s_p96["B0"]["pooled_chat_ttft_p50_ms"],
            "a_ttft_p50": s_p96["A-v23-m3"]["pooled_chat_ttft_p50_ms"],
            "b0_fi": s_p96["B0"]["false_interruptions_total"],
            "a_fi": s_p96["A-v23-m3"]["false_interruptions_total"],
            "quality_note": "规范最终召回 96.53% (139/144) vs B0 1.39%；误打扰 -95.0%",
        },
        {
            "key": "stress_300s",
            "label": "三档 5 分钟持续开环压测",
            "category": "public_scored",
            "runs": 6,
            "signals": 705,
            "b0_tokens": s_str["B0"]["total_tokens"],
            "a_tokens": s_str["A-v23-m3"]["total_tokens"],
            "saving_pct": round(s_str["A-v23-m3"]["token_saving_vs_same_batch_b0"] * 100, 2),
            "ci95": None,
            "b0_calls": s_str["B0"]["llm_calls_total"],
            "a_calls": s_str["A-v23-m3"]["llm_calls_total"],
            "b0_ttft_p50": s_str["B0"]["pooled_chat_ttft_p50_ms"],
            "a_ttft_p50": s_str["A-v23-m3"]["pooled_chat_ttft_p50_ms"],
            "b0_fi": s_str["B0"]["false_interruptions_total"],
            "a_fi": s_str["A-v23-m3"]["false_interruptions_total"],
            "quality_note": "最终 40/41 (97.6%)、按时 38/41 (92.7% vs B0 9.8%)；0 误打扰、0 饥饿",
        },
        {
            "key": "wechat_1v1_60win",
            "label": "本人真实微信私聊 60 窗",
            "category": "real_wechat_unscored",
            "runs": 120,
            "signals": 690,
            "b0_tokens": s_w1["variants"]["B0"]["total_tokens"],
            "a_tokens": s_w1["variants"]["A-v23-m3"]["total_tokens"],
            "saving_pct": round(s_w1["variants"]["A-v23-m3"]["token_saving_vs_same_batch_b0"] * 100, 2),
            "ci95": [round(x * 100, 2) for x in s_all["bootstrap_ci95"]["wechat_1v1_60win"]["ci95"]],
            "b0_calls": s_w1["variants"]["B0"]["llm_calls_total"],
            "a_calls": s_w1["variants"]["A-v23-m3"]["llm_calls_total"],
            "b0_ttft_p50": s_w1["variants"]["B0"]["pooled_mid_burst_chat_ttft_p50_ms"],
            "a_ttft_p50": s_w1["variants"]["A-v23-m3"]["pooled_mid_burst_chat_ttft_p50_ms"],
            "b0_fi": None,
            "a_fi": None,
            "quality_note": "显式 UNSCORED（零汉字入库）；98.12% 非 LLM 过滤，后台饥饿 38→0",
        },
        {
            "key": "wechat_group_74win",
            "label": "本人真实 9 群未裁剪 74 窗",
            "category": "real_wechat_unscored",
            "runs": 148,
            "signals": 665,
            "b0_tokens": s_w9["variants"]["B0"]["total_tokens"],
            "a_tokens": s_w9["variants"]["A-v23-m3"]["total_tokens"],
            "saving_pct": round(s_w9["variants"]["A-v23-m3"]["token_saving_vs_same_batch_b0"] * 100, 2),
            "ci95": [round(x * 100, 2) for x in s_all["bootstrap_ci95"]["wechat_group_74win"]["ci95"]],
            "b0_calls": s_w9["variants"]["B0"]["llm_calls_total"],
            "a_calls": s_w9["variants"]["A-v23-m3"]["llm_calls_total"],
            "b0_ttft_p50": s_w9["variants"]["B0"]["pooled_mid_burst_chat_ttft_p50_ms"],
            "a_ttft_p50": s_w9["variants"]["A-v23-m3"]["pooled_mid_burst_chat_ttft_p50_ms"],
            "b0_fi": None,
            "a_fi": None,
            "quality_note": "显式 UNSCORED；含 116 真图 + 3 真语音、47 窗 ≥3 人（多人讨论窗 -76.39%），饥饿 97→9",
        },
        {
            "key": "wechat_burst_v1",
            "label": "公开脱敏私聊题 WX01–08",
            "category": "public_scored",
            "runs": 16,
            "signals": 94,
            "b0_tokens": s_wx["B0"]["total_tokens"],
            "a_tokens": s_wx["A-v23-m3"]["total_tokens"],
            "saving_pct": round(s_wx["A-v23-m3"]["token_saving_vs_same_batch_b0"] * 100, 2),
            "ci95": None,
            "b0_calls": s_wx["B0"]["llm_calls_total"],
            "a_calls": s_wx["A-v23-m3"]["llm_calls_total"],
            "b0_ttft_p50": s_wx["B0"]["pooled_chat_ttft_p50_ms"],
            "a_ttft_p50": s_wx["A-v23-m3"]["pooled_chat_ttft_p50_ms"],
            "b0_fi": s_wx["B0"]["false_interruptions_total"],
            "a_fi": s_wx["A-v23-m3"]["false_interruptions_total"],
            "quality_note": "原判按时宏平均 87.50%，规范最终/按时均 7/7 (100%)，汇总 100%",
        },
        {
            "key": "s1_s12_3seed",
            "label": "S1–S12 混合全集三种子",
            "category": "public_scored",
            "runs": 72,
            "signals": 176,
            "b0_tokens": s_s12["B0"]["total_tokens"],
            "a_tokens": s_s12["A-v23-m3"]["total_tokens"],
            "saving_pct": round(s_s12["A-v23-m3"]["token_saving_vs_same_batch_b0"] * 100, 2),
            "ci95": [round(x * 100, 2) for x in s_all["bootstrap_ci95"]["s1_s12_3seed"]["ci95"]],
            "b0_calls": s_s12["B0"]["llm_calls_total"],
            "a_calls": s_s12["A-v23-m3"]["llm_calls_total"],
            "b0_ttft_p50": s_s12["B0"]["pooled_chat_ttft_p50_ms"],
            "a_ttft_p50": s_s12["A-v23-m3"]["pooled_chat_ttft_p50_ms"],
            "b0_fi": s_s12["B0"]["false_interruptions_total"],
            "a_fi": s_s12["A-v23-m3"]["false_interruptions_total"],
            "quality_note": "含五急事反例 S5（尚未达 80%，双卡批 69.11%）；最终 92.86%、QA 86.36% (+22 pp)、汇总 100%",
        },
        {
            "key": "wechat_group_v1",
            "label": "公开三模态群聊题 WG01–06",
            "category": "public_scored",
            "runs": 12,
            "signals": 44,
            "b0_tokens": s_wg["B0"]["total_tokens"],
            "a_tokens": s_wg["A-v23-m3"]["total_tokens"],
            "saving_pct": round(s_wg["A-v23-m3"]["token_saving_vs_same_batch_b0"] * 100, 2),
            "ci95": None,
            "b0_calls": s_wg["B0"]["llm_calls_total"],
            "a_calls": s_wg["A-v23-m3"]["llm_calls_total"],
            "b0_ttft_p50": s_wg["B0"]["pooled_chat_ttft_p50_ms"],
            "a_ttft_p50": s_wg["A-v23-m3"]["pooled_chat_ttft_p50_ms"],
            "b0_fi": s_wg["B0"]["false_interruptions_total"],
            "a_fi": s_wg["A-v23-m3"]["false_interruptions_total"],
            "quality_note": "按时 4/5 (83.3%) 追平 B0；问答 5/5 (100%)；TTFT 快 4.0×；误打扰 6→2",
        },
        {
            "key": "challenge_v1",
            "label": "冻结对抗探针 CH01–06",
            "category": "public_scored",
            "runs": 12,
            "signals": 24,
            "b0_tokens": s_ch["B0"]["total_tokens"],
            "a_tokens": s_ch["A-v23-m3"]["total_tokens"],
            "saving_pct": round(s_ch["A-v23-m3"]["token_saving_vs_same_batch_b0"] * 100, 2),
            "ci95": None,
            "b0_calls": s_ch["B0"]["llm_calls_total"],
            "a_calls": s_ch["A-v23-m3"]["llm_calls_total"],
            "b0_ttft_p50": s_ch["B0"]["pooled_chat_ttft_p50_ms"],
            "a_ttft_p50": s_ch["A-v23-m3"]["pooled_chat_ttft_p50_ms"],
            "b0_fi": s_ch["B0"]["false_interruptions_total"],
            "a_fi": s_ch["A-v23-m3"]["false_interruptions_total"],
            "quality_note": "规范最终与按时均 5/5 (100%)，攻克 CH06 流中切换免打扰边界",
        },
    ]

    stress_tiers = []
    for tid, label in [
        ("stress_light", "轻载档 Light (75 条 / 300s)"),
        ("stress_near_saturated", "接近饱和 Near-Saturated (210 条 / 300s)"),
        ("stress_overloaded", "过载洪峰 Overloaded (420 条 / 300s)"),
    ]:
        t = s_all["stress_300s_by_tier"][tid]
        b0, a = t["B0"], t["A-v23-m3"]
        stress_tiers.append({
            "id": tid,
            "label": label,
            "signals": b0["total_signals"],
            "b0_tokens": b0["total_tokens"],
            "a_tokens": a["total_tokens"],
            "saving_pct": round((1 - a["total_tokens"] / b0["total_tokens"]) * 100, 2),
            "b0_calls": b0["llm_calls_total"],
            "a_calls": a["llm_calls_total"],
            "b0_on_time_pct": round((b0["on_time_critical_recall"] or 0) * 100, 2),
            "a_on_time_pct": round((a["on_time_critical_recall"] or 0) * 100, 2),
            "a_eventual_pct": round((a["eventual_critical_recall"] or 0) * 100, 2),
            "b0_fi": b0["false_interruptions"],
            "a_fi": a["false_interruptions"],
            "b0_ttft": b0["chat_ttft_p50_ms"],
            "a_ttft": a["chat_ttft_p50_ms"],
            "b0_starv": b0["background_starvation_count"],
            "a_starv": a["background_starvation_count"],
            "b0_drain_ms": b0["drain_ms"],
            "a_drain_ms": a["drain_ms"],
            "b0_qdepth": b0["max_queue_depth"],
            "a_qdepth": a["max_queue_depth"],
        })

    return {
        "git_commit": s_all["git_commit"],
        "model_id": s_all["model_id"],
        "hardware": "1×RTX 3090 24GB · TP=1 · vLLM 0.26.0 --max-num-seqs 1 · --runtime-engine go · Mock=0",
        "grand_totals": {
            "total_runs": 578,
            "distinct_scenarios": 265,
            "unique_signals": 6238,
            "b0_tokens": 1834392,
            "a_tokens": 418778,
            "saving_pct": 77.17,
            "b0_calls": 7213,
            "a_calls": 1134,
            "call_saving_pct": 84.28,
            "public_310_saving_pct": round(s_all["token_saving_vs_b0"] * 100, 2),
            "public_310_ci95": [round(x * 100, 2) for x in s_all["bootstrap_ci95"]["all_public_155_pairs"]["ci95"]],
            "public_recovery_stats": s_all["A-v23-m3"]["recovery_stats"],
            "public_preroute_hits": s_all["A-v23-m3"]["preroute_hits"],
            "public_fi_b0": s_all["B0"]["false_interruptions"],
            "public_fi_a": s_all["A-v23-m3"]["false_interruptions"],
        },
        "suites": suites,
        "stress_tiers": stress_tiers,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    for old in MEDIA_DIR.iterdir():
        if old.is_file():
            old.unlink()

    scenarios_out = []
    for spec in SCENARIO_SPECS:
        tdir = ROOT / spec["trace_dir"]
        events = load_jsonl(tdir / "events.jsonl")
        chats = load_jsonl(tdir / "chat.jsonl")
        media_map = copy_trace_media(tdir, spec["id"], events)

        if spec["source_kind"] == "demo_recorded":
            raw = json.loads((ROOT / spec["source_file"]).read_text(encoding="utf-8"))
            b0_run, a_run = raw["B0"], raw["Agent"]
        else:
            rows = load_jsonl(ROOT / spec["source_file"])
            seed = spec.get("seed")
            matched = [
                r for r in rows
                if r["trace_id"] == spec["id"] and (seed is None or r.get("seed") == seed)
            ]
            b0_run = [r for r in matched if r["variant"] == "B0"][0]
            a_run = [r for r in matched if r["variant"] == "A-v23-m3"][0]

        a_compact = compact_run(a_run)
        b0_compact = compact_run(b0_run)

        # Compute display end timestamp across events, chats, usage, outbox
        all_ts = [0]
        for e in events:
            all_ts.extend([e.get("ingest_ms", 0), e.get("ready_ms", 0)])
        for c in chats:
            all_ts.append(c.get("asked_ms", 0))
        for u in a_compact["usage_ledger"] + b0_compact["usage_ledger"]:
            all_ts.extend([u["submitted_ms"], u["slot_released_ms"]])
        for o in a_compact["outbox_items"]:
            all_ts.extend([o["created_ms"], o["delivered_ms"] or 0])
        duration_ms = max(all_ts) + 300

        # Enrich events with media URLs & perception lookup
        perc_by_eid = {p["event_id"]: p for p in a_compact["perception_stats"]}
        ev_out = []
        for e in events:
            ref = str(e.get("evidence_ref") or "")
            p = perc_by_eid.get(e["event_id"])
            ev_out.append({
                "event_id": e["event_id"],
                "modality": e.get("modality", "text"),
                "source": e.get("source", ""),
                "sender": e.get("sender", ""),
                "event_time_ms": e.get("event_time_ms", 0),
                "ingest_ms": e.get("ingest_ms", 0),
                "ready_ms": e.get("ready_ms", e.get("ingest_ms", 0)),
                "text": e.get("raw_text", e.get("text", "")),
                "evidence_ref": ref,
                "media_url": media_map.get(ref),
                "perception": p,
            })

        scenarios_out.append({
            "id": spec["id"],
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "badge": spec["badge"],
            "hardware_note": spec["hardware_note"],
            "highlight": spec["highlight"],
            "modalities": sorted({e["modality"] for e in ev_out}),
            "duration_ms": duration_ms,
            "events": ev_out,
            "chats": chats,
            "b0": b0_compact,
            "agent": a_compact,
        })

    payload = {
        "schema_version": "pa51_studio_dashboard.v1",
        "repo_url": "https://github.com/xiaoxiaoniu1/modelscope51-personal-agent",
        "dataset_url": "https://modelscope.cn/datasets/znwhyxb/PA-StreamBench",
        "profile_url": "https://modelscope.cn/profile/znwhyxb",
        "benchmarks": load_benchmark_summary(),
        "scenarios": scenarios_out,
    }
    out_file = DATA_DIR / "dashboard_data.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    media_files = sorted(MEDIA_DIR.iterdir())
    total_media_kb = sum(p.stat().st_size for p in media_files) / 1024.0
    print(f"Wrote {out_file.relative_to(ROOT)} ({out_file.stat().st_size/1024:.1f} KB), {len(scenarios_out)} scenarios, {len(media_files)} media files ({total_media_kb:.1f} KB)")


if __name__ == "__main__":
    main()
