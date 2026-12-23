"""CLI entry point (`pa perceive`, `pa calibrate`, `pa benchmark-preempt`, `pa replay`, `pa compare`, `pa suite`)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from pa.replay import (
    ReplayReport,
    load_trace_bundle,
    run_conformal_pareto_sweep,
    run_preemption_benchmark,
    run_replay,
)


def _format_markdown_comparison(reports: list[ReplayReport]) -> str:
    b0 = next((r for r in reports if r.policy_mode == "direct"), reports[0])
    lines = [
        f"### Trace `{b0.trace_id}` · Concurrency = `{b0.concurrency}` · Model = `{b0.model_id}`",
        "",
        "| Policy | LLM Calls (All / Signal) | Logical Tokens (All / Signal / Cached) | Token Saving (All / Signal) | Chat TTFT p50 | Critical Recall | False Interruptions | Revoked / Corrected |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "direct": "**B0** `direct` (逐条直推)",
        "window": "**B2** `window` (窗口合批)",
        "matter": "**A** `matter` (保形门控+事项图+抢占)",
    }
    for r in reports:
        all_save = (1.0 - r.total_tokens / b0.total_tokens) * 100.0 if b0.total_tokens else 0.0
        sig_save = (1.0 - r.signal_tokens / b0.signal_tokens) * 100.0 if b0.signal_tokens else 0.0
        save_col = "参照基线" if r.policy_mode == "direct" else f"**{all_save:.1f}%** / {sig_save:.1f}%"
        lines.append(
            f"| {labels.get(r.policy_mode, r.policy_mode)} "
            f"| {r.llm_calls_total} / {r.llm_calls_signal} "
            f"| {r.total_tokens:,} / {r.signal_tokens:,} / {r.cached_tokens:,} "
            f"| {save_col} "
            f"| {r.chat_ttft_p50_ms} ms "
            f"| {r.critical_recall * 100:.0f}% "
            f"| {r.false_interruptions} ({r.false_interruption_rate * 100:.0f}%) "
            f"| {r.revoked_outbox_count} / {r.correction_count} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pa",
        description="Low-concurrency Personal Agent runtime: Conformal Wake Gate, Guided-JSON Matter Graph & Stream Preemption",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common_args(p: argparse.ArgumentParser, include_trace: bool = True) -> None:
        if include_trace:
            p.add_argument("--trace", default="benchmarks/traces/s1_lab_meeting_storm")
        p.add_argument("--concurrency", type=int, default=1, choices=[1, 2])
        p.add_argument("--backend", default="mock", choices=["mock", "openai"])
        p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
        p.add_argument("--model", default=None)
        p.add_argument("--api-key", default="EMPTY")
        p.add_argument("--db-path", default=":memory:")
        p.add_argument("--speedup", type=float, default=10.0)
        p.add_argument("--window-ms", type=int, default=800)
        p.add_argument("--preempt-mode", default="prefix_resume", choices=["none", "abort_restart", "prefix_resume"])
        p.add_argument("--semantic-mode", default="hybrid", choices=["hybrid", "llm", "rule"])
        p.add_argument("--llm-policy", action="store_true", help="Compile NL policy via Guided-JSON LLM AST compiler")
        p.add_argument("--alpha", type=float, default=0.03, help="Conformal missed-wake risk bound alpha")
        p.add_argument("--live-perception", action="store_true", default=None)

    p_perceive = sub.add_parser("perceive", help="Run Coarse-to-Fine OCR & Whisper ASR on a trace")
    p_perceive.add_argument("--trace", default="benchmarks/traces/s1_lab_meeting_storm")

    p_cal = sub.add_parser("calibrate", help="Run Split Conformal Risk Control Pareto sweep across alpha bounds")
    p_cal.add_argument("--traces-root", default="benchmarks/traces")

    p_pre = sub.add_parser(
        "benchmark-preempt",
        help="Benchmark single-slot SSE stream preemption + Prefix KV Cache continuation",
    )
    p_pre.add_argument("--backend", default="mock", choices=["mock", "openai"])
    p_pre.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p_pre.add_argument("--model", default=None)
    p_pre.add_argument("--api-key", default="EMPTY")
    p_pre.add_argument("--speedup", type=float, default=5.0)

    p_replay = sub.add_parser("replay", help="Run a single policy on a multimodal trace")
    _add_common_args(p_replay)
    p_replay.add_argument("--policy", default="matter", choices=["direct", "window", "matter"])
    p_replay.add_argument("--json", action="store_true")

    p_cmp = sub.add_parser("compare", help="Run B0 (direct), B2 (window), and A (matter) side-by-side")
    _add_common_args(p_cmp)

    p_suite = sub.add_parser("suite", help="Run full B0 vs B2 vs A benchmark across all S1..S6 scenarios")
    _add_common_args(p_suite, include_trace=False)
    p_suite.add_argument("--traces-root", default="benchmarks/traces")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "perceive":
        manifest, _, _, _, p_stats = load_trace_bundle(args.trace, live_perception=True)
        print(f"### Coarse-to-Fine Multimodal Perception · `{manifest.get('trace_id')}`\n")
        print("| Event ID | Modality | Media File | Engine | Filter / Recheck | Conf. | Latency | Extracted Text |")
        print("|---|---|---|---|---|---:|---:|---|")
        for p in p_stats:
            state = (
                "Tier-1 Pixel Skip"
                if p.skipped_by_tier1
                else (
                    "Tier-2 OCR Diff Skip"
                    if p.skipped_by_tier2
                    else ("Fine ROI 2.2x Rechecked" if p.fine_roi_rechecked else "Coarse Extracted")
                )
            )
            print(
                f"| `{p.event_id}` | `{p.modality}` | `{p.evidence_ref}` | `{p.engine}` "
                f"| {state} | {p.min_confidence:.2f} | {p.latency_ms} ms | {p.extracted_text or '(静音跳过)'} |"
            )
        return 0

    if args.cmd == "calibrate":
        rows = run_conformal_pareto_sweep(args.traces_root)
        print("### Split Conformal Risk Control (CRC) Wake Gate Pareto Curve\n")
        print("| Target Risk Bound `α` | Calibrated Threshold `τ_α` | Empirical Missed-Wake FNR | Empirical Recall | Wake Suppression Rate |")
        print("|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r.alpha:.2f}` | `{r.tau_alpha:.4f}` | `{r.empirical_fnr * 100:.2f}%` "
                f"| `{(1.0 - r.empirical_fnr) * 100:.2f}%` | **`{r.empirical_suppression_rate * 100:.1f}%`** |"
            )
        return 0

    if args.cmd == "benchmark-preempt":
        rows = asyncio.run(
            run_preemption_benchmark(
                backend_kind=args.backend,
                model_id=args.model,
                base_url=args.base_url,
                api_key=args.api_key,
                speedup=args.speedup,
            )
        )
        print("### Single-Slot (`concurrency=1`) Stream Preemption & Prefix-KV-Cache Resume Ablation\n")
        print("| Preemption Policy | User Chat TTFT | Bg Total Completion | Decoded Tokens | Uncached Compute Tokens | Resume Cached Tokens | Preempt / Resume | Output Integrity |")
        print("|---|---:|---:|---:|---:|---:|---:|---|")
        for r in rows:
            uncached_compute = max(0, r.total_logical_tokens - r.cached_tokens_on_resume)
            print(
                f"| `{r.preempt_mode}` | **{r.chat_ttft_ms} ms** | {r.bg_total_done_ms} ms "
                f"| **{r.total_decoded_tokens:,}** "
                f"| **{uncached_compute:,}** (logical {r.total_logical_tokens:,}) | **{r.cached_tokens_on_resume:,}** "
                f"| {r.preemptions_triggered} / {r.resumes_completed} | `{r.bg_output_preview}...` |"
            )
        return 0

    if args.cmd == "replay":
        rep = asyncio.run(
            run_replay(
                trace_dir=args.trace,
                policy_mode=args.policy,
                concurrency=args.concurrency,
                backend_kind=args.backend,
                model_id=args.model,
                base_url=args.base_url,
                api_key=args.api_key,
                db_path=args.db_path,
                speedup=args.speedup,
                window_ms=args.window_ms,
                live_perception=args.live_perception,
                preempt_mode=args.preempt_mode,
                semantic_mode=args.semantic_mode,
                use_llm_policy_compiler=args.llm_policy,
                conformal_alpha=args.alpha,
            )
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "trace_id": rep.trace_id,
                        "policy": rep.policy_mode,
                        "concurrency": rep.concurrency,
                        "llm_calls_total": rep.llm_calls_total,
                        "total_tokens": rep.total_tokens,
                        "signal_tokens": rep.signal_tokens,
                        "cached_tokens": rep.cached_tokens,
                        "preemptions_triggered": rep.preemptions_triggered,
                        "chat_ttft_p50_ms": rep.chat_ttft_p50_ms,
                        "critical_recall": rep.critical_recall,
                        "false_interruptions": rep.false_interruptions,
                        "revoked_outbox_count": rep.revoked_outbox_count,
                        "chat_replies": rep.chat_replies,
                        "outbox_items": rep.outbox_items,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(_format_markdown_comparison([rep]))
        return 0

    if args.cmd == "compare":
        bundle = load_trace_bundle(args.trace, live_perception=args.live_perception)
        reports: list[ReplayReport] = []
        for mode in ("direct", "window", "matter"):
            db_target = ":memory:" if args.db_path == ":memory:" else f"{args.db_path}.{mode}.sqlite3"
            rep = asyncio.run(
                run_replay(
                    trace_dir=args.trace,
                    policy_mode=mode,
                    concurrency=args.concurrency,
                    backend_kind=args.backend,
                    model_id=args.model,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    db_path=db_target,
                    speedup=args.speedup,
                    window_ms=args.window_ms,
                    preempt_mode=args.preempt_mode,
                    semantic_mode=args.semantic_mode,
                    use_llm_policy_compiler=args.llm_policy,
                    conformal_alpha=args.alpha,
                    preloaded_bundle=bundle,
                )
            )
            reports.append(rep)
        print(_format_markdown_comparison(reports))
        return 0

    if args.cmd == "suite":
        root = Path(args.traces_root).expanduser().resolve()
        scenario_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("s"))
        rows_md: list[str] = [
            f"### Multimodal Benchmark Suite (`concurrency={args.concurrency}`, `semantic={args.semantic_mode}`, `preempt={args.preempt_mode}`)",
            "",
            "| Scenario | B0 Tokens (Calls) | B2 Tokens (Saving) | A Tokens (All / Signal Saving) | A Cached Toks | B0 → A Chat TTFT | A Recall / False Int. | Note |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        sum_b0 = 0
        sum_a = 0
        sum_cached = 0
        sum_b0_main = 0
        sum_a_main = 0
        sum_cached_main = 0
        for sdir in scenario_dirs:
            bundle = load_trace_bundle(sdir, live_perception=True)
            manifest = bundle[0]
            is_boundary = bool(manifest.get("is_boundary_counterexample", False))
            reps: dict[str, ReplayReport] = {}
            for mode in ("direct", "window", "matter"):
                db_target = (
                    ":memory:"
                    if args.db_path == ":memory:"
                    else f"{args.db_path}.{sdir.name}.{mode}.sqlite3"
                )
                reps[mode] = asyncio.run(
                    run_replay(
                        trace_dir=sdir,
                        policy_mode=mode,
                        concurrency=args.concurrency,
                        backend_kind=args.backend,
                        model_id=args.model,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        db_path=db_target,
                        speedup=args.speedup,
                        window_ms=args.window_ms,
                        preempt_mode=args.preempt_mode,
                        semantic_mode=args.semantic_mode,
                        use_llm_policy_compiler=args.llm_policy,
                        conformal_alpha=args.alpha,
                        preloaded_bundle=bundle,
                    )
                )
            b0, b2, a = reps["direct"], reps["window"], reps["matter"]
            s_b2 = (1.0 - b2.total_tokens / b0.total_tokens) * 100.0
            s_a_all = (1.0 - a.total_tokens / b0.total_tokens) * 100.0
            s_a_sig = (1.0 - a.signal_tokens / b0.signal_tokens) * 100.0
            sum_b0 += b0.total_tokens
            sum_a += a.total_tokens
            sum_cached += a.cached_tokens
            if not is_boundary:
                sum_b0_main += b0.total_tokens
                sum_a_main += a.total_tokens
                sum_cached_main += a.cached_tokens
            note = "边界反例(无冗余急事撞车)" if is_boundary else str(manifest.get("tag", "日常多模态高频流"))
            rows_md.append(
                f"| `{sdir.name}` | {b0.total_tokens:,} ({b0.llm_calls_total}) "
                f"| {b2.total_tokens:,} ({s_b2:.1f}%) "
                f"| **{a.total_tokens:,}** (**{s_a_all:.1f}%** / {s_a_sig:.1f}%) "
                f"| {a.cached_tokens:,} "
                f"| {b0.chat_ttft_p50_ms} → **{a.chat_ttft_p50_ms} ms** "
                f"| {a.critical_recall * 100:.0f}% / {a.false_interruptions} "
                f"| {note} |"
            )
        if sum_b0_main > 0:
            main_save = (1.0 - sum_a_main / sum_b0_main) * 100.0
            net_main_save = (1.0 - max(0, sum_a_main - sum_cached_main) / sum_b0_main) * 100.0
            all_save = (1.0 - sum_a / sum_b0) * 100.0
            main_note = (
                f"逻辑达标 (≥80%, 扣缓存净省 {net_main_save:.1f}%)"
                if main_save >= 80.0
                else f"逻辑降幅 {main_save:.1f}% (扣缓存净省 {net_main_save:.1f}%)"
            )
            rows_md.append(
                f"| **合计 (日常与跨领域主场景)** | **{sum_b0_main:,}** | — | **{sum_a_main:,}** (**{main_save:.1f}%**) | **{sum_cached_main:,}** | — | — | {main_note} |"
            )
            rows_md.append(
                f"| **合计 (含 S5 极端反例)** | **{sum_b0:,}** | — | **{sum_a:,}** (**{all_save:.1f}%**) | **{sum_cached:,}** | — | — | 含零冗余压力边界 |"
            )
        print("\n".join(rows_md))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
