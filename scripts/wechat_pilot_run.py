#!/usr/bin/env python3
"""Run Usage 1 (content-free burst skeleton stats) and Usage 2 (numeric-only WeChat pilot replay).

Raw WeChat exports are read locally, temporary replay traces are created strictly outside any
`.git` directory (`0o700`) and automatically deleted in a `finally:` block so zero private text
is ever persisted into the repository or left behind in temporary folders.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from pa.wechat_pilot import (
    PILOT_VARIANTS,
    extract_anonymized_burst_stats,
    prepare_private_wechat_streams,
    replay_private_wechat_numeric,
)

ROOT = Path(__file__).resolve().parents[1]


async def async_main(args: argparse.Namespace) -> None:
    src = Path(args.wechat_json).expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"WeChat JSON not found: {src}")

    if args.stats_out:
        stats_path = Path(args.stats_out).expanduser().resolve()
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats = extract_anonymized_burst_stats(
            src,
            skeleton_quantiles=tuple(args.quantiles),
            skeletons_per_quantile=args.skeletons_per_quantile,
        )
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[usage-1] wrote content-free burst stats -> {stats_path.name}: "
            f"total={stats['total_messages']} incoming={stats['incoming_messages']} "
            f"<=3s={stats['incoming_inter_arrival']['within_3s_ratio']*100:.1f}% "
            f"<=10s={stats['incoming_inter_arrival']['within_10s_ratio']*100:.1f}% "
            f"skeletons={len(stats['skeleton_windows'])}",
            flush=True,
        )

    if args.skip_replay:
        return

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    base_tmp = Path(tempfile.gettempdir()).resolve()
    private_dir = base_tmp / f"pa51_wechat_private_{ subprocess.check_output(['uuidgen'], text=True).strip() }"
    try:
        prepare_private_wechat_streams(
            src,
            private_dir,
            quantiles=tuple(args.quantiles),
            n_per_quantile=args.n_per_quantile,
            focus_probe=True,
            mid_burst_chat_probe=True,
        )
        out_dir = Path(args.numeric_out_dir).expanduser().resolve()
        await replay_private_wechat_numeric(
            private_dir,
            out_dir,
            variants=tuple(args.variants),
            runtime_engine=args.runtime_engine,
            backend_kind=args.backend,
            base_url=args.base_url,
            model_id=args.model,
            speedup=args.speedup,
            git_commit=commit,
        )
    finally:
        shutil.rmtree(private_dir, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wechat-json", required=True, help="Local path to private WeChat export JSON")
    p.add_argument(
        "--stats-out",
        default=str(ROOT / "benchmarks/streambench/wechat_real_burst_stats.json"),
        help="Output path for content-free Usage-1 burst statistics & timing skeletons",
    )
    p.add_argument(
        "--numeric-out-dir",
        default=str(ROOT / "artifacts/experiments/qwen35_9b_v10_wechat_pilot_numeric"),
        help="Output directory for text-free Usage-2 numeric replay ledgers",
    )
    p.add_argument("--quantiles", nargs="+", type=int, default=[50, 90, 95, 99])
    p.add_argument("--skeletons-per-quantile", type=int, default=3)
    p.add_argument("--n-per-quantile", type=int, default=2)
    p.add_argument("--variants", nargs="+", default=["B0", "A-v23-m3"], choices=list(PILOT_VARIANTS))
    p.add_argument("--runtime-engine", choices=["go", "python"], default="go")
    p.add_argument("--backend", choices=["openai", "mock"], default="openai")
    p.add_argument("--base-url", default="http://127.0.0.1:18029/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--speedup", type=float, default=1.0)
    p.add_argument("--skip-replay", action="store_true")
    asyncio.run(async_main(p.parse_args()))


if __name__ == "__main__":
    main()
