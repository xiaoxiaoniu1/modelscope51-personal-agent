"""Command line for replay, calibration, comparison and stress measurement."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path

from pa.replay import (
    PREEMPT_MODES, STAGES, ReplayReport, evaluate_thresholds, load_trace_bundle, load_trace_signals,
    run_conformal_pareto_sweep, run_preemption_benchmark, run_replay, run_stress_test,
)
from pa.scheduler import POLICIES, AblationConfig


def _rate(value):
    return f"{value:.2%}" if value is not None else "N/A"


def _format_markdown_comparison(reports: list[ReplayReport]) -> str:
    first = reports[0]
    baseline = next((r.total_tokens for r in reports if r.policy_mode == "direct"), None)
    lines = [
        f"### Trace `{first.trace_id}` · Concurrency = `{first.concurrency}` · Model = `{first.model_id}`",
        "",
        "| Policy | Calls | All Logical Tokens | Cached / Uncached Prompt / Completion | Token Saving "
        "| Chat TTFT p50 | QA Accuracy | On-Time / Eventual Recall | False Interruptions | Digest Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        saving = _rate(1 - r.total_tokens / baseline if baseline and r.policy_mode != "chat_only" else None)
        ttft = f"{r.chat_ttft_p50_ms} ms" if r.chat_ttft_p50_ms is not None else "N/A"
        lines.append(
            f"| {POLICIES[r.policy_mode]} | {r.llm_calls_total} | {r.total_tokens:,} "
            f"| {r.cached_tokens:,} / {r.uncached_prompt_tokens:,} / {r.completion_tokens:,} "
            f"| {saving} | {ttft} | {_rate(r.chat_accuracy)} | {_rate(r.critical_recall)} / "
            f"{_rate(r.eventual_critical_recall)} | {r.false_interruptions} | {_rate(r.digest_recall)} |"
        )
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(prog="pa")
    sub = parser.add_subparsers(dest="cmd", required=True)
    default_trace = "benchmarks/traces/s1_lab_meeting_storm"
    perceive = sub.add_parser("perceive")
    perceive.add_argument("--trace", default=default_trace)
    perceive.add_argument("--use-source-priors", action="store_true")
    cal = sub.add_parser("calibrate")
    cal.add_argument("--calibration-root", default="benchmarks/calibration")
    cal.add_argument("--eval-root", default="benchmarks/blind_test")
    cal.add_argument("--traces-root", "--dev-root", default="benchmarks/traces")
    dash = sub.add_parser("dashboard", help="Serve the local interactive visual replay dashboard (zero GPU)")
    dash.add_argument("--host", default="127.0.0.1")
    dash.add_argument("--port", type=int, default=7860)
    dash.add_argument("--studio-dir", default="studio")
    dash.add_argument("--open", action="store_true", help="Open the dashboard URL in the default browser")
    for name in ("benchmark-preempt", "go-daemon", "replay", "compare", "suite", "stress"):
        p = sub.add_parser(name)
        p.add_argument("--backend", default="mock", choices=["mock", "openai"])
        p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
        p.add_argument("--backend-profile", default="vllm")
        p.add_argument("--model")
        p.add_argument("--api-key", default="EMPTY")
        p.add_argument("--speedup", type=float, default=10.0)
        if name != "benchmark-preempt":
            p.add_argument("--concurrency", type=int, default=1, choices=[1, 2])
            p.add_argument("--db-path", default=":memory:")
        if name == "go-daemon":
            p.set_defaults(model="Qwen/Qwen3.5-9B")
            p.add_argument("--addr", default="127.0.0.1:8090")
            p.add_argument("--unix-socket", help="Listen on this Unix socket instead of TCP")
            continue
        p.add_argument("--json", action="store_true")
        if name == "benchmark-preempt":
            p.add_argument("--stage", choices=STAGES, default="mid")
            p.add_argument("--cache-state", choices=["cold", "warm"], default="cold")
            p.add_argument("--seed", type=int, default=0)
            continue
        if name in ("replay", "compare"):
            p.add_argument("--trace", default=default_trace)
        if name in ("replay", "stress"):
            p.add_argument("--policy", default="matter", choices=[*POLICIES, "window"])
            p.add_argument("--urgent-short-path", action="store_true")
        if name == "suite":
            p.add_argument("--traces-root", default="benchmarks/traces")
        if name == "stress":
            p.add_argument("--intensity", default="smoke_60s",
                           choices=["light", "near_saturated", "overloaded", "smoke_60s"])
            p.add_argument("--stress-root", default="benchmarks/stress")
            p.add_argument("--sample-interval-ms", type=int, default=250)
        p.add_argument("--runtime-engine", choices=["python", "go"], default="python")
        p.add_argument("--go-daemon-url", help="Attach to a running Go daemon via unix:///path or http://127.0.0.1:port")
        p.add_argument("--window-ms", type=int, default=800)
        p.add_argument("--preempt-mode", default="version_aware_resume", choices=PREEMPT_MODES)
        p.add_argument("--semantic-mode", default="hybrid", choices=["hybrid", "llm", "rule"])
        p.add_argument("--llm-policy", action="store_true")
        p.add_argument("--policy-prerouting", action="store_true")
        p.add_argument("--no-query-memory-view", action="store_true")
        p.add_argument("--no-slot-entry-freshness", action="store_true")
        p.add_argument("--no-structured-digest", action="store_true")
        p.add_argument("--alpha", type=float, default=0.03)
        p.add_argument("--max-context-tokens", type=int, default=600)
        p.add_argument("--max-wait-s", type=float, default=5.0)
        p.add_argument("--live-perception", action="store_true", default=None)
        p.add_argument("--use-source-priors", action="store_true")
        p.add_argument("--ablation", choices=list(AblationConfig.__dataclass_fields__))
    return parser


def _calibrate(args):
    target = Path(args.calibration_root) / "wake_gate_calibration.json"
    rows = run_conformal_pareto_sweep(args.calibration_root, output_path=target)
    print(f"{target} · n={rows[0].num_calibration} · positives={rows[0].num_positives}")
    print("| Split | α | τ drop | Permanent Drop FNR | True Negative Filter Rate "
          "| Overall Wake Suppression Rate | Pass-All Fallback |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for split, metrics in (("calibration", map(asdict, rows)),
                           ("blind", evaluate_thresholds(args.eval_root, rows)),
                           ("dev", evaluate_thresholds(args.traces_root, rows))):
        for row in metrics:
            print(f"| {split} | {row['alpha']:.2f} | {row['tau_alpha']:.5f} | {_rate(row['permanent_drop_fnr'])} "
                  f"| {_rate(row['true_negative_filter_rate'])} | {_rate(row['overall_wake_suppression_rate'])} "
                  f"| {row['pass_all_fallback']} |")
    print("N/A indicates missing event labels or an empty denominator.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "perceive":
        _, _, _, stats = load_trace_signals(args.trace, True, use_source_priors=args.use_source_priors)
        for item in stats:
            print(json.dumps(asdict(item), ensure_ascii=False))
        return 0
    if args.cmd == "calibrate":
        _calibrate(args)
        return 0
    if args.cmd == "dashboard":
        import functools
        import http.server
        import webbrowser

        studio_dir = Path(args.studio_dir).resolve()
        if not (studio_dir / "index.html").is_file():
            raise FileNotFoundError(f"Studio dashboard not found at {studio_dir / 'index.html'}")
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(studio_dir))
        server = http.server.ThreadingHTTPServer((args.host, args.port), handler)
        url = f"http://{args.host}:{args.port}/"
        print(f"PA-51 Interactive Studio serving {studio_dir} at {url} (Ctrl+C to stop)")
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    if args.cmd == "go-daemon":
        from pa.go_bridge import daemon_command

        cmd = daemon_command(
            addr=args.addr, unix_socket=args.unix_socket, db_path=args.db_path, backend=args.backend,
            upstream_url=args.base_url, backend_profile=args.backend_profile, model=args.model,
            api_key=args.api_key, speedup=args.speedup, concurrency=args.concurrency,
        )
        return os.execv(cmd[0], cmd)
    opts = dict(backend_kind=args.backend, model_id=args.model, base_url=args.base_url,
                api_key=args.api_key, speedup=args.speedup, backend_profile=args.backend_profile)
    if args.cmd == "benchmark-preempt":
        rows = asyncio.run(run_preemption_benchmark(**opts, stage=args.stage, seed=args.seed,
                                                     cache_state=args.cache_state))
        if args.json:
            print(json.dumps(list(map(asdict, rows)), ensure_ascii=False))
        else:
            print("| Scenario | Policy | Chat TTFT | Background | Logical Tokens | Decoded | Recovery |")
            print("|---|---|---:|---:|---:|---:|---|")
            for r in rows:
                print(f"| {r.scenario} | {r.preempt_mode} | {r.chat_ttft_ms} ms | {r.bg_total_done_ms} ms "
                      f"| {r.total_logical_tokens} | {r.total_decoded_tokens} | {r.recovery_action} |")
        return 0

    inputs = dict(live_perception=args.live_perception, use_source_priors=args.use_source_priors,
                  ablation={args.ablation: True} if args.ablation else None)
    opts.update(**inputs, runtime_engine=args.runtime_engine, go_daemon_url=args.go_daemon_url,
                concurrency=args.concurrency, db_path=args.db_path, window_ms=args.window_ms,
                preempt_mode=args.preempt_mode, semantic_mode=args.semantic_mode,
                use_llm_policy_compiler=args.llm_policy, conformal_alpha=args.alpha,
                enable_policy_prerouting=args.policy_prerouting,
                enable_query_memory_view=not args.no_query_memory_view,
                enable_slot_entry_freshness=not args.no_slot_entry_freshness,
                enable_structured_digest=not args.no_structured_digest,
                enable_urgent_short_path=getattr(args, "urgent_short_path", False),
                max_context_tokens=args.max_context_tokens, max_wait_s=args.max_wait_s)
    if args.cmd == "stress":
        report = asyncio.run(run_stress_test(args.intensity, args.policy, args.stress_root,
                                             args.sample_interval_ms, **opts))
        if args.json:
            print(json.dumps(asdict(report), ensure_ascii=False))
        else:
            print(_format_markdown_comparison([report]))
            print(json.dumps(report.stress))
        return 0
    if args.cmd == "suite":
        traces = sorted(p.parent for p in Path(args.traces_root).glob("*/manifest.json")
                        if json.loads(p.read_text()).get("counted_in_suite", True))
    else:
        traces = [Path(args.trace)]
    totals = dict.fromkeys(POLICIES, 0)
    for trace in traces:
        bundle = load_trace_bundle(trace, **inputs)
        modes = [args.policy] if args.cmd == "replay" else POLICIES
        reports = [asyncio.run(run_replay(trace, mode, preloaded_bundle=bundle, **opts)) for mode in modes]
        for r in reports:
            totals[r.policy_mode] += r.total_tokens
        if args.json:
            for r in reports:
                print(json.dumps({**asdict(r), "policy": r.policy_mode}, ensure_ascii=False))
        else:
            print(_format_markdown_comparison(reports))
    if args.cmd == "suite" and not args.json and totals["direct"]:
        print(f"Token Saving (A vs B0, all traces) = {1 - totals['matter']/totals['direct']:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
