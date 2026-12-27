#!/usr/bin/env python3
"""Execute Step 1 (65.7k-message 5-channel zero-text stats) and Step 2 (live OCR + Whisper + Go
daemon numeric-only replay on real multimodal WeChat group windows).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from pa.wechat_group_pilot import (
    extract_multichannel_wechat_stats,
    prepare_private_group_multimodal_streams,
    replay_private_group_multimodal_numeric,
)
from pa.wechat_pilot import PILOT_VARIANTS

ROOT = Path(__file__).resolve().parents[1]


async def async_main(args: argparse.Namespace) -> None:
    p1v1 = Path(args.personal_1v1_json).expanduser().resolve()
    gzip = Path(args.group_batch_zip).expanduser().resolve()
    if not p1v1.is_file() or not gzip.is_file():
        raise SystemExit("Both --personal-1v1-json and --group-batch-zip must exist locally")

    if args.stats_out:
        out_stats = Path(args.stats_out).expanduser().resolve()
        out_stats.parent.mkdir(parents=True, exist_ok=True)
        stats = extract_multichannel_wechat_stats(p1v1, gzip)
        out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[step-1] wrote {out_stats.name}: grand_total={stats['grand_total_messages']} "
            f"(1v1={stats['personal_1v1_messages']}, groups={stats['group_total_messages']} across "
            f"{stats['group_sessions_count']} groups, imgs={stats['group_bundled_images_total']}, "
            f"wavs={stats['group_bundled_audio_total']}, skeletons={len(stats['group_skeleton_windows'])})",
            flush=True,
        )

    if args.skip_replay:
        return

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    uid = subprocess.check_output(["uuidgen"], text=True).strip()
    private_dir = tmp_root / f"pa51_wxgroup_private_{uid}"
    try:
        meta = prepare_private_group_multimodal_streams(
            gzip,
            private_dir,
            windows_per_archetype=args.windows_per_archetype,
            multi_speaker_windows_per_archetype=args.multi_speaker_per_archetype,
            preserve_raw_gaps=args.preserve_raw_gaps,
        )
        print(
            f"[step-2] staged {meta['window_count']} ephemeral group windows "
            f"(timing={meta['timing_mode']}, multi_sp_ge3={meta['multi_speaker_ge3_windows']}, "
            f"events={meta['total_incoming_events']}, live_imgs={meta['total_live_images']}, "
            f"live_wavs={meta['total_live_audios']})",
            flush=True,
        )
        await replay_private_group_multimodal_numeric(
            private_dir,
            Path(args.numeric_out_dir).expanduser().resolve(),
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
    p.add_argument("--personal-1v1-json", required=True)
    p.add_argument("--group-batch-zip", required=True)
    p.add_argument(
        "--stats-out",
        default=str(ROOT / "benchmarks/streambench/wechat_multichannel_stats.json"),
    )
    p.add_argument(
        "--numeric-out-dir",
        default=str(ROOT / "artifacts/experiments/qwen35_9b_v10_wechat_group_multimodal_numeric"),
    )
    p.add_argument("--windows-per-archetype", type=int, default=2)
    p.add_argument("--multi-speaker-per-archetype", type=int, default=0)
    p.add_argument("--preserve-raw-gaps", action="store_true")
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
