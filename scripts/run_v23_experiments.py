#!/usr/bin/env python3
"""v2.3 Phase 0 paired experiments with explicit perception and post-run diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit

from pa import evaluator, streambench
from pa.replay import ReplayVariant, load_trace_bundle, run_replay
from pa.schema import Modality
from pa.wake_gate import DEFAULT_CALIBRATION_ARTIFACT

ROOT = Path(__file__).resolve().parents[1]
# Reuse the frozen pairing, dataset checks, endpoint warmup and summaries, including under runpy.
sys.path.insert(0, str(ROOT / "scripts"))
try:
    v22 = import_module("run_v22_experiments")
finally:
    sys.path.pop(0)

VARIANT_SPECS = v22.BASELINES.copy()
VARIANT_SPECS["A-v23-m1"] = ReplayVariant("matter", True, True, True)
VARIANT_SPECS["A-v23-m2"] = ReplayVariant("matter", True, True, True, True)
VARIANT_SPECS["A-v23-m3"] = ReplayVariant("matter", True, True, True, True, True)

BATCHES = (
    "batch1_s1_s12_seed51", "batch1_parametric8", "batch1_oracle_asr_diag",
    "batch1_public_windows", "batch2_s1_s12_seeds52_53", "batch3_stress_300s",
    "batch4_challenge_v1", "batch5_wechat_burst_v1", "batch6_wechat_group_v1",
    "batch7_s1_s12_all3seeds", "batch7_parametric96",
)


def discover_wechat_burst_v1() -> list[Path]:
    return sorted(p.parent for p in (ROOT / "benchmarks/streambench/wechat_burst_v1").glob("*/manifest.json"))


def discover_wechat_group_v1() -> list[Path]:
    return sorted(p.parent for p in (ROOT / "benchmarks/streambench/wechat_group_v1").glob("*/manifest.json"))


def discover_parametric_96() -> list[Path]:
    return sorted(p.parent for p in (ROOT / "benchmarks/parametric").glob("p*/manifest.json"))


def sanitize_endpoint_models(value):
    """Keep model names and snapshot identifiers without exposing server directories."""
    if isinstance(value, dict):
        return {k: sanitize_endpoint_models(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_endpoint_models(v) for v in value]
    if isinstance(value, str) and Path(value).is_absolute():
        parts = Path(value).parts
        start = next((i for i, part in enumerate(parts) if part.startswith("models--")), len(parts) - 1)
        return "<SERVER_MODEL_CACHE>/" + "/".join(parts[start:])
    return value


def build_plan(args: argparse.Namespace) -> dict:
    if args.batch in (
        "batch5_wechat_burst_v1", "batch6_wechat_group_v1",
        "batch7_s1_s12_all3seeds", "batch7_parametric96",
    ):
        proxy = argparse.Namespace(**{**vars(args), "batch": BATCHES[0]})
        plan = v22.build_plan(proxy)
        plan["selected_batches"] = {}
    else:
        plan = v22.build_plan(args)
    if args.batch == "batch5_wechat_burst_v1":
        wx_paths = discover_wechat_burst_v1()
        plan["selected_batches"]["batch5_wechat_burst_v1"] = {
            "traces": [p.name for p in wx_paths],
            "seeds": [51],
            "variants": args.variants,
            "runs": len(wx_paths) * len(args.variants),
            "est_minutes": round(len(wx_paths) * len(args.variants) * 0.15, 1),
        }
    elif args.batch == "batch6_wechat_group_v1":
        wg_paths = discover_wechat_group_v1()
        plan["selected_batches"]["batch6_wechat_group_v1"] = {
            "traces": [p.name for p in wg_paths],
            "seeds": [51],
            "variants": args.variants,
            "runs": len(wg_paths) * len(args.variants),
            "est_minutes": round(len(wg_paths) * len(args.variants) * 0.18, 1),
        }
    elif args.batch == "batch7_s1_s12_all3seeds":
        s_paths = v22.discover_s1_s12()
        plan["selected_batches"]["batch7_s1_s12_all3seeds"] = {
            "traces": [p.name for p in s_paths],
            "seeds": [51, 52, 53],
            "variants": args.variants,
            "runs": len(s_paths) * 3 * len(args.variants),
            "est_minutes": round(len(s_paths) * 3 * len(args.variants) * 0.35, 1),
        }
    elif args.batch == "batch7_parametric96":
        p96_paths = discover_parametric_96()
        plan["selected_batches"]["batch7_parametric96"] = {
            "traces": [p.name for p in p96_paths],
            "seeds": [51],
            "variants": args.variants,
            "runs": len(p96_paths) * len(args.variants),
            "est_minutes": round(len(p96_paths) * len(args.variants) * 0.35, 1),
        }
    if args.batch in (
        "batch5_wechat_burst_v1", "batch6_wechat_group_v1",
        "batch7_s1_s12_all3seeds", "batch7_parametric96",
    ):
        plan["total_planned_runs"] = sum(v["runs"] for v in plan["selected_batches"].values())
        plan["total_estimated_minutes"] = round(
            sum(v["est_minutes"] for v in plan["selected_batches"].values()), 1
        )
    plan["runtime_engine"] = args.runtime_engine
    for name, batch in plan["selected_batches"].items():
        batch["variants"] = args.variants
        # The separate oracle control consumes the supplied observations, never an event-ID lookup.
        mode = "oracle" if name == "batch1_oracle_asr_diag" else args.perception_mode
        batch["perception_mode"] = mode
        if name == "batch1_parametric8":
            batch["output"] = "parametric8_real_asr" if mode == "live" else f"parametric8_{mode}"
        elif name == "batch1_oracle_asr_diag":
            batch["output"] = "parametric8_oracle_asr_diag"
        elif name != "batch1_public_windows":
            batch["output"] = f"{name}_{mode}"
    return plan


def write_batch_metadata(out: Path, batch: str, meta: dict) -> None:
    path = out / f"metadata_{batch}.json"
    v22.write_json(path, meta)
    index_path = out / "batches_index.json"
    # Two independently launched batches must not lose each other's index entries.
    with index_path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        index = json.loads(stream.read() or "{}")
        index[batch] = {"metadata": path.name, "updated_at_utc": meta["updated_at_utc"],
                        "git_commit": meta["git_commit"]}
        stream.truncate(0)
        print(json.dumps(index, ensure_ascii=False, indent=2), file=stream)


async def execute_scored_trace_set(
    paths: list[Path], variants: list[str], seeds: list[int], out_jsonl: Path, *,
    backend_cfg: dict, commit: str, perception_mode: str = "live",
    share_audio_sha_cache: bool = True, sample_interval_ms: int = 0,
) -> list[dict]:
    if perception_mode != "live" and "real_asr" in out_jsonl.name:
        raise ValueError("real_asr requires perception_mode='live'")
    rows = []
    completed = set()
    runtime_engine = backend_cfg.get("runtime_engine", "python")
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if (rec.get("perception_mode") != perception_mode or rec.get("git_commit") != commit
                    or rec.get("share_audio_sha_cache") != share_audio_sha_cache
                    or rec["metadata"]["backend_kind"] != backend_cfg["backend_kind"]
                    or rec["metadata"]["config"].get("runtime_engine", "python") != runtime_engine
                    or rec["model_id"] != backend_cfg["model_id"]):
                raise ValueError(f"Incompatible existing runs in {out_jsonl.name}")
            rows.append(rec)
            completed.add((int(rec["seed"]), rec["trace_id"], rec["variant"]))

    # Only the audio cache crosses trace boundaries. Frame history is always trace-local.
    audio_cache = {} if share_audio_sha_cache else None
    for seed_idx, seed in enumerate(seeds):
        ordered = paths.copy()
        random.Random(seed).shuffle(ordered)
        for trace_idx, path in enumerate(ordered):
            preview = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            tid = preview["trace_id"]
            order = [v for v in v22.rotated(variants, seed_idx + trace_idx) if (seed, tid, v) not in completed]
            if not order:
                continue
            dataset_hash = v22.dataset_sha(preview, path)
            bundle = load_trace_bundle(path, perception_mode=perception_mode, audio_cache=audio_cache)
            _, events, _, _, pstats = bundle
            live_media = perception_mode == "live" and any(
                e.modality in (Modality.IMAGE, Modality.AUDIO) for e in events
            )
            if live_media and not pstats:
                raise RuntimeError(f"Missing live perception records for {tid}")
            for variant in order:
                spec = VARIANT_SPECS[variant]
                start = time.monotonic()
                rep = await run_replay(
                    path, spec.policy_mode, concurrency=1, db_path=":memory:", max_context_tokens=600,
                    conformal_alpha=0.03, enable_policy_prerouting=spec.enable_policy_prerouting,
                    enable_urgent_short_path=spec.enable_urgent_short_path,
                    enable_query_memory_view=spec.enable_query_memory_view,
                    enable_slot_entry_freshness=spec.enable_slot_entry_freshness,
                    enable_structured_digest=spec.enable_structured_digest,
                    preloaded_bundle=bundle, perception_mode=perception_mode, git_commit=commit,
                    dataset_hash=dataset_hash, sample_interval_ms=sample_interval_ms, **backend_cfg,
                )
                wall_ms = int((time.monotonic() - start) * 1000)
                if live_media and rep.perception_calls <= 0:
                    raise RuntimeError(f"Zero live perception calls for {tid} {variant}")
                if backend_cfg["backend_kind"] == "openai" and rep.mock_simulated_tokens:
                    raise RuntimeError(f"Mock tokens detected in real OpenAI run: {tid} {variant}")
                gold = evaluator.load_gold(path)
                inputs = gold, rep.outbox_items, rep.chat_replies
                rec = {
                    "seed": seed, "variant": variant, "perception_mode": perception_mode,
                    "share_audio_sha_cache": share_audio_sha_cache,
                    "oracle_asr_diagnostic": perception_mode == "oracle", "wall_elapsed_ms": wall_ms,
                    "git_commit": commit, "dataset_sha256": dataset_hash,
                    "spacing_diagnostic": asdict(evaluator.evaluate_run_spacing_diagnostic(*inputs)),
                    "semantic_diagnostics": asdict(evaluator.evaluate_run_semantic_diagnostics(*inputs)),
                    **asdict(rep),
                }
                v22.append_jsonl(out_jsonl, rec)
                rows.append(rec)
                completed.add((seed, tid, variant))
                print(f"[v2.3] seed={seed} trace={tid} variant={variant} perception={perception_mode} "
                      f"perception_calls={rep.perception_calls} tokens={rep.total_tokens} "
                      f"eventual={rep.eventual_critical_recall} qa={rep.chat_accuracy} wall={wall_ms}ms", flush=True)
    return rows


def merge_shards(out: Path, batch: dict, count: int) -> None:
    stem = batch["output"]
    dest = out / f"{stem}.jsonl"
    expected = {(s, t, v) for s in batch["seeds"] for t in batch["traces"] for v in batch["variants"]}
    records = {}
    for i in range(count):
        shard = out / f"{stem}.shard{i}of{count}.jsonl"
        if not shard.is_file():
            raise SystemExit(f"Missing shard file: {shard}")
        lines = shard.read_text(encoding="utf-8").strip()
        if not lines:
            raise SystemExit(f"Empty shard file: {shard}")
        for line in lines.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (int(row["seed"]), row["trace_id"], row["variant"])
            if key in records and records[key] != row:
                raise SystemExit(f"Conflicting shard records for {key}")
            records[key] = row
    if not records or records.keys() != expected:
        raise SystemExit(f"Incomplete or unexpected shard records for {stem}")
    if dest.is_file():
        for line in dest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                key = (int(row["seed"]), row["trace_id"], row["variant"])
                if records.get(key) != row:
                    raise SystemExit(f"Would overwrite a different result for {key}")
    summary = v22.summarize_scored_rows(list(records.values()), batch["variants"])
    # Keep the source shards intact, even if writing the summary fails.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        ledger = Path(tmp) / dest.name
        report = Path(tmp) / f"summary_{stem}.json"
        with ledger.open("w", encoding="utf-8") as fp:
            for row in records.values():
                print(json.dumps(row, ensure_ascii=False), file=fp)
        v22.write_json(report, summary)
        ledger.replace(dest)
        report.replace(out / report.name)
    print(f"[merge-shards] merged {len(records)} runs -> {dest.name}", flush=True)


async def async_main(args: argparse.Namespace) -> None:
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("Require --shard-count >= 1 and 0 <= --shard-index < --shard-count")
    if args.merge_shards and args.shard_count == 1:
        raise SystemExit("--merge-shards requires --shard-count >= 2")
    if args.require_clean_git or not args.dry_run:
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                        cwd=ROOT, text=True).strip()
        if args.require_clean_git and dirty:
            raise SystemExit("--require-clean-git: tracked files have uncommitted changes")
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    batches = plan["selected_batches"]
    if "batch1_public_windows" in batches and not args.public_streams_dir:
        raise SystemExit("--public-streams-dir is required for batch1_public_windows")
    out = Path(args.out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources = [*sorted((ROOT / "src/pa").glob("*.py")), Path(__file__).resolve(),
               Path(v22.__file__).resolve(), DEFAULT_CALIBRATION_ARTIFACT]
    if args.runtime_engine == "go":
        daemon = ROOT / "go-daemon"
        sources.extend([daemon / "go.mod", daemon / "go.sum", *sorted(daemon.rglob("*.go"))])
    if args.merge_shards:
        for name, batch in batches.items():
            if name == "batch1_public_windows":
                continue
            merge_shards(out, batch, args.shard_count)
        return

    endpoint_models, warmup = None, []
    if args.backend == "openai":
        endpoint_models = sanitize_endpoint_models(v22.probe_vllm_endpoint(args.base_url))
        warmup = await v22.warmup_triton(args.base_url, args.model)

    public_args = vars(args).copy()
    public_args.pop("go_daemon_url")  # Local socket paths can contain private directory names.
    for key in ("out_dir", "public_streams_dir"):
        if public_args[key]:
            public_args[key] = Path(public_args[key]).name
    meta_batch_label = (
        f"{args.batch}_shard{args.shard_index}of{args.shard_count}"
        if args.shard_count > 1 else args.batch
    )
    write_batch_metadata(out, meta_batch_label, {
        "experiment_version": "v2.3", "git_commit": commit, "git_clean": not dirty,
        "runtime_engine": args.runtime_engine,
        "platform": platform.platform(), "args": public_args, "plan": plan,
        "endpoint_models": endpoint_models, "warmup": warmup,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    backend_cfg = dict(runtime_engine=args.runtime_engine, go_daemon_url=args.go_daemon_url,
                       backend_kind=args.backend, model_id=args.model, base_url=args.base_url,
                       backend_profile="vllm", api_key=os.getenv("PA_API_KEY", "EMPTY"), speedup=args.speedup)
    for name, batch in batches.items():
        if name == "batch1_public_windows":
            streams = Path(args.public_streams_dir).expanduser().resolve()
            # StreamBench keeps private replay logs outside Git, including for the default output directory.
            cost_root = streams.parent if out.is_relative_to(ROOT) else out
            port = urlsplit(args.base_url).port if args.backend == "openai" else None
            # Public windows share the same variants while retaining StreamBench's private cost log.
            variants = {key: replace(spec, runtime_engine=args.runtime_engine, go_daemon_url=args.go_daemon_url)
                        for key, spec in VARIANT_SPECS.items()}
            await streambench.replay_streams(streams, cost_root / f"public_cost_{time.time_ns()}",
                                            methods=args.variants, variants=variants, local_port=port, model=args.model)
            continue
        if name in ("batch1_parametric8", "batch1_oracle_asr_diag"):
            paths = v22.discover_parametric_8()
        elif name == "batch3_stress_300s":
            paths = [ROOT / "benchmarks/stress" / tid for tid in batch["traces"]]
        elif name == "batch4_challenge_v1":
            paths = v22.discover_challenge_v1()
        elif name == "batch5_wechat_burst_v1":
            paths = discover_wechat_burst_v1()
        elif name == "batch6_wechat_group_v1":
            paths = discover_wechat_group_v1()
        elif name == "batch7_parametric96":
            paths = discover_parametric_96()
        else:
            paths = v22.discover_s1_s12()
        if args.shard_count > 1:
            paths = [p for idx, p in enumerate(paths) if idx % args.shard_count == args.shard_index]
        stem = batch["output"]
        jsonl_path = (
            out / f"{stem}.shard{args.shard_index}of{args.shard_count}.jsonl"
            if args.shard_count > 1 else out / f"{stem}.jsonl"
        )
        rows = await execute_scored_trace_set(
            paths, args.variants, batch["seeds"], jsonl_path,
            backend_cfg=backend_cfg, commit=commit, perception_mode=batch["perception_mode"],
            share_audio_sha_cache=args.share_audio_sha_cache,
            sample_interval_ms=250 if name == "batch3_stress_300s" else 0,
        )
        if args.shard_count == 1:
            v22.write_json(out / f"summary_{stem}.json", v22.summarize_scored_rows(rows, args.variants))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", default=BATCHES[0], choices=("all", *BATCHES))
    p.add_argument("--variants", nargs="+", default=list(v22.VARIANT_SPECS), choices=list(VARIANT_SPECS))
    p.add_argument("--backend", choices=["mock", "openai"], default="openai")
    p.add_argument("--runtime-engine", choices=["python", "go"], default="python")
    p.add_argument("--go-daemon-url", help="Attach to a running Go daemon via Unix socket or loopback HTTP")
    p.add_argument("--base-url", default="http://127.0.0.1:18029/v1")
    p.add_argument("--model", default="qwen3.5-9b")
    p.add_argument("--speedup", type=float, default=1.0)
    p.add_argument("--out-dir", default=str(ROOT / "artifacts/experiments/qwen35_9b_v23_eval"))
    p.add_argument("--public-streams-dir", help="Path to outside-repo semi-synthetic public streams folder")
    p.add_argument("--perception-mode", choices=["live", "cached", "oracle"], default="live",
                   help="Perception for scored batches. The separate oracle diagnostic always uses oracle.")
    p.add_argument("--share-audio-sha-cache", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--merge-shards", action="store_true")
    p.add_argument("--require-clean-git", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    asyncio.run(async_main(p.parse_args()))


if __name__ == "__main__":
    main()
