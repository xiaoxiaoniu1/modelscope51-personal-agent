#!/usr/bin/env python3
"""v2.2 phased experiment runner with dry-run, rotated 5-method pairing, public cost probe, and spacing/oracle-ASR diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import time
import urllib.request
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from pa import evaluator, streambench
from pa.evaluator import evaluate_run_spacing_diagnostic
from pa.model import GenerationRequest, OpenAICompatibleBackend
from pa.replay import ReplayVariant, load_trace_bundle, run_replay, run_stress_test
from pa.schema import Modality
from pa.wake_gate import DEFAULT_CALIBRATION_ARTIFACT

ROOT = Path(__file__).resolve().parents[1]

# (name, policy_mode, enable_policy_prerouting, enable_urgent_short_path)
VARIANT_SPECS: dict[str, tuple[str, bool, bool]] = {
    "B0": ("direct", False, False),
    "B3": ("deterministic_no_crc", False, False),
    "A-fix": ("matter", False, False),
    "A-preroute": ("matter", True, False),
    "A-short": ("matter", True, True),
}

BASELINES = {name: ReplayVariant(*flags, False) for name, flags in VARIANT_SPECS.items()}

PARAMETRIC_8 = ("p001", "p003", "p025", "p027", "p049", "p051", "p057", "p059")

# Ground-truth reference transcripts ONLY used in the separate `--batch oracle_asr_diag`
# diagnostic run to quantify the pure Whisper ASR ceiling symmetrically across all methods.
ORACLE_ASR_DIAGNOSTIC_MAP: dict[tuple[str, str], str] = {
    ("p001", "evt-31"): "资料核验成功。",
    ("p003", "evt-31"): "资料核验失败。",
    ("p025", "evt-31"): "资料核验失败。",
    ("p027", "evt-31"): "资料核验成功。",
    ("p049", "evt-31"): "资料核验成功。",
    ("p051", "evt-31"): "资料核验失败。",
    ("p057", "evt-31"): "资料核验失败。",
    ("p059", "evt-31"): "资料核验成功。",
}


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        print(json.dumps(row, ensure_ascii=False), file=fh, flush=True)


def rotated(items: list[str], offset: int) -> list[str]:
    if not items:
        return []
    k = offset % len(items)
    return items[k:] + items[:k]


def dataset_sha(manifest: dict, path: Path) -> str:
    data = dict(manifest)
    expected = data.pop("sha256", None)
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    actual = hashlib.sha256(canonical.encode()).hexdigest()
    if expected and actual != expected:
        raise ValueError(f"Manifest hash mismatch in {path}")
    for name, checksum in manifest.get("files_sha256", {}).items():
        if name in ("events.jsonl", "chat.jsonl") or name.startswith("media/"):
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Input hash mismatch in {path / name}")
    return actual


def discover_s1_s12() -> list[Path]:
    paths: list[Path] = []
    for sub in ("benchmarks/traces", "benchmarks/blind_test"):
        for p in sorted((ROOT / sub).glob("*/manifest.json")):
            if json.loads(p.read_text(encoding="utf-8")).get("counted_in_suite", True):
                paths.append(p.parent)
    return paths


def discover_parametric_8() -> list[Path]:
    return [ROOT / "benchmarks/parametric" / tid for tid in PARAMETRIC_8]


def discover_challenge_v1() -> list[Path]:
    return sorted(p.parent for p in (ROOT / "benchmarks/streambench/challenge_v1").glob("*/manifest.json"))


def probe_vllm_endpoint(base_url: str) -> dict:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def warmup_triton(base_url: str, model: str) -> list[dict]:
    """Warm up both plain generation and XGrammar Guided-JSON kernels before timing runs."""
    from pa.semantic import MATTER_OPS_JSON_SCHEMA

    backend = OpenAICompatibleBackend(base_url=base_url, model_id=model, api_key="EMPTY", backend_profile="vllm")
    records = []
    for idx, schema in enumerate((None, MATTER_OPS_JSON_SCHEMA), 1):
        t0 = time.monotonic()
        req = GenerationRequest(
            request_id=f"warmup-{idx}",
            trace_id="warmup",
            purpose="warmup",
            lane="foreground",
            system_prompt="简短输出 JSON 或一句话。" if schema else "简短回复收到。",
            user_prompt='{"operations":[]}' if schema else "预热检查",
            max_tokens=48,
            temperature=0.0,
            json_schema=schema,
            preemptible=False,
        )
        res = await backend.generate(req, submitted_ms=0, now_ms_fn=lambda: int((time.monotonic() - t0) * 1000))
        records.append({
            "warmup_step": idx,
            "guided_json": schema is not None,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "prompt_tokens": res.usage.prompt_tokens,
            "completion_tokens": res.usage.completion_tokens,
        })
    return records


def summarize_scored_rows(rows: list[dict], variants: list[str]) -> dict:
    by_var: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_var[r["variant"]].append(r)
    b0_tokens = sum(r["total_tokens"] for r in by_var.get("B0", []))
    out: dict[str, dict] = {}
    for v in variants:
        vrows = by_var.get(v, [])
        if not vrows:
            continue
        tok = sum(r["total_tokens"] for r in vrows)
        on_time = sum(len(r["critical_notify_latency_ms"]) for r in vrows)
        late = sum(r["late_critical_count"] for r in vrows)
        missed = sum(r["missed_critical_count"] for r in vrows)
        denom = on_time + late + missed
        recalls_ev = [r["eventual_critical_recall"] for r in vrows if r["eventual_critical_recall"] is not None]
        recalls_on = [r["on_time_critical_recall"] for r in vrows if r["on_time_critical_recall"] is not None]
        qas = [r["chat_accuracy"] for r in vrows if r["chat_accuracy"] is not None]
        digs = [r["digest_recall"] for r in vrows if r["digest_recall"] is not None]
        ttfts = [
            c["ttft_ms"]
            for r in vrows
            for c in r.get("chat_replies", [])
            if not c.get("is_policy_update") and c.get("query_kind") != "policy" and c.get("ttft_ms") is not None
        ]
        diag_on = sum(len(r["spacing_diagnostic"]["critical_notify_latency_ms"]) for r in vrows)
        diag_late = sum(r["spacing_diagnostic"]["late_critical_count"] for r in vrows)
        diag_miss = sum(r["spacing_diagnostic"]["missed_critical_count"] for r in vrows)
        diag_denom = diag_on + diag_late + diag_miss
        out[v] = {
            "runs": len(vrows),
            "total_tokens": tok,
            "token_saving_vs_same_batch_b0": (1.0 - tok / b0_tokens) if b0_tokens else None,
            "llm_calls_total": sum(r["llm_calls_total"] for r in vrows),
            "server_reported_tokens": sum(r["server_reported_tokens"] for r in vrows),
            "estimated_tokens": sum(r["estimated_tokens"] for r in vrows),
            "mock_simulated_tokens": sum(r["mock_simulated_tokens"] for r in vrows),
            "preroute_hits": sum(r["preroute_hits"] for r in vrows),
            "short_urgent_triggered_count": sum(r.get("short_urgent_triggered_count", 0) for r in vrows),
            "fallback_template_count": sum(r.get("fallback_template_count", 0) for r in vrows),
            "critical_opportunities": denom,
            "on_time_count": on_time,
            "late_count": late,
            "missed_count": missed,
            "macro_eventual_recall": statistics.fmean(recalls_ev) if recalls_ev else None,
            "macro_on_time_recall": statistics.fmean(recalls_on) if recalls_on else None,
            "micro_eventual_recall": ((on_time + late) / denom) if denom else None,
            "micro_on_time_recall": (on_time / denom) if denom else None,
            "spacing_diag_micro_eventual": ((diag_on + diag_late) / diag_denom) if diag_denom else None,
            "spacing_diag_micro_on_time": (diag_on / diag_denom) if diag_denom else None,
            "false_interruptions_total": sum(r["false_interruptions"] for r in vrows),
            "chat_accuracy_macro": statistics.fmean(qas) if qas else None,
            "chat_qa_traces_n": len(qas),
            "digest_recall_macro": statistics.fmean(digs) if digs else None,
            "digest_traces_n": len(digs),
            "pooled_chat_ttft_n": len(ttfts),
            "pooled_chat_ttft_p50_ms": statistics.median(ttfts) if ttfts else None,
            "pooled_chat_ttft_p95_ms": (
                statistics.quantiles(ttfts, n=100, method="inclusive")[94] if len(ttfts) >= 20 else None
            ),
            "pooled_chat_ttft_values_ms": ttfts if len(ttfts) < 20 else [],
        }
    return out


async def execute_scored_trace_set(
    paths: list[Path],
    variants: list[str],
    seeds: list[int],
    out_jsonl: Path,
    *,
    backend_cfg: dict,
    commit: str,
    oracle_asr: bool = False,
    sample_interval_ms: int = 0,
) -> list[dict]:
    completed_keys: set[tuple[int, str, str]] = set()
    rows: list[dict] = []
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rows.append(rec)
                completed_keys.add((int(rec["seed"]), rec["trace_id"], rec["variant"]))

    for seed in seeds:
        ordered_paths = paths.copy()
        random.Random(seed).shuffle(ordered_paths)
        for trace_idx, path in enumerate(ordered_paths):
            manifest_preview = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            tid = manifest_preview["trace_id"]
            # Keep the original 51/52/53 rotation even when running batch 2 alone.
            v_order = rotated(variants, seed - 51 + trace_idx)
            if all((seed, tid, v) in completed_keys for v in v_order):
                continue
            manifest, events, chats, _, pstats = load_trace_bundle(path)
            if oracle_asr:
                patched_events = []
                patched_stats = []
                for e in events:
                    override = ORACLE_ASR_DIAGNOSTIC_MAP.get((tid, e.event_id))
                    if override is not None and e.modality == Modality.AUDIO:
                        meta = dict(e.metadata)
                        meta["confidence"] = 1.0
                        meta["asr_min_confidence"] = 1.0
                        meta["oracle_asr_diagnostic"] = True
                        e = replace(e, observed_text=override, metadata=meta)
                    patched_events.append(e)
                for p in pstats:
                    override = ORACLE_ASR_DIAGNOSTIC_MAP.get((tid, p.event_id))
                    if override is not None and p.modality == "audio":
                        p = replace(p, extracted_text=override, engine="oracle-transcript-diagnostic", min_confidence=1.0)
                    patched_stats.append(p)
                events, pstats = patched_events, patched_stats
            bundle = (manifest, events, chats, None, pstats)
            dsha = dataset_sha(manifest, path)
            for v in v_order:
                if (seed, tid, v) in completed_keys:
                    continue
                wall_t0 = time.monotonic()
                rep = await run_replay(
                    path,
                    BASELINES[v],
                    concurrency=1,
                    db_path=":memory:",
                    max_context_tokens=600,
                    conformal_alpha=0.03,
                    preloaded_bundle=bundle,
                    git_commit=commit,
                    dataset_hash=dsha,
                    sample_interval_ms=sample_interval_ms,
                    **backend_cfg,
                )
                wall_ms = int((time.monotonic() - wall_t0) * 1000)
                if backend_cfg["backend_kind"] == "openai" and rep.mock_simulated_tokens != 0:
                    raise RuntimeError(f"Mock tokens detected in real OpenAI run: {tid} {v}")
                gold = evaluator.load_gold(path)
                diag = evaluate_run_spacing_diagnostic(gold, rep.outbox_items, rep.chat_replies)
                rec = {
                    "seed": seed,
                    "variant": v,
                    "oracle_asr_diagnostic": oracle_asr,
                    "wall_elapsed_ms": wall_ms,
                    "git_commit": commit,
                    "dataset_sha256": dsha,
                    "spacing_diagnostic": asdict(diag),
                    **asdict(rep),
                }
                append_jsonl(out_jsonl, rec)
                rows.append(rec)
                completed_keys.add((seed, tid, v))
                print(
                    f"[v2.2] seed={seed} trace={tid} variant={v} tokens={rep.total_tokens} "
                    f"calls={rep.llm_calls_total} on_time={rep.on_time_critical_recall:.3f} "
                    f"eventual={rep.eventual_critical_recall:.3f} qa={rep.chat_accuracy} wall={wall_ms}ms",
                    flush=True,
                )
    return rows


def build_plan(args: argparse.Namespace) -> dict:
    s1_s12 = discover_s1_s12()
    p8 = discover_parametric_8()
    ch6 = discover_challenge_v1()
    stress_dirs = [ROOT / "benchmarks/stress" / f"stress_{lvl}" for lvl in ("light", "near_saturated", "overloaded")]
    batches = {
        "batch1_s1_s12_seed51": {"traces": [p.name for p in s1_s12], "seeds": [51], "variants": args.variants,
                                 "runs": len(s1_s12) * len(args.variants), "est_minutes": round(len(s1_s12) * len(args.variants) * 0.25, 1)},
        "batch1_parametric8": {"traces": [p.name for p in p8], "seeds": [51], "variants": args.variants,
                               "runs": len(p8) * len(args.variants), "est_minutes": round(len(p8) * len(args.variants) * 0.18, 1)},
        "batch1_oracle_asr_diag": {"traces": [p.name for p in p8], "seeds": [51], "variants": args.variants,
                                   "runs": len(p8) * len(args.variants), "est_minutes": round(len(p8) * len(args.variants) * 0.18, 1)},
        "batch1_public_windows": {"traces": ["t001(3)", "t002(17)", "t003(29)"], "variants": [v for v in args.variants if v in ("B0", "B3", "A-fix", "A-preroute", "A-short")],
                                  "runs": 3 * len(args.variants), "est_minutes": 3 * len(args.variants) * 5.1},
        "batch2_s1_s12_seeds52_53": {"traces": [p.name for p in s1_s12], "seeds": [52, 53], "variants": args.variants,
                                     "runs": len(s1_s12) * 2 * len(args.variants), "est_minutes": round(len(s1_s12) * 2 * len(args.variants) * 0.25, 1)},
        "batch3_stress_300s": {"traces": [p.name for p in stress_dirs], "seeds": [51], "variants": args.variants,
                               "runs": 3 * len(args.variants), "est_minutes": 3 * len(args.variants) * 5.2},
        "batch4_challenge_v1": {"traces": [p.name for p in ch6], "seeds": [51], "variants": args.variants,
                                "runs": len(ch6) * len(args.variants), "est_minutes": round(len(ch6) * len(args.variants) * 0.12, 1)},
    }
    selected = {k: v for k, v in batches.items() if args.batch == "all" or args.batch == k}
    return {
        "selected_batches": selected,
        "total_planned_runs": sum(v["runs"] for v in selected.values()),
        "total_estimated_minutes": round(sum(v["est_minutes"] for v in selected.values()), 1),
    }


async def async_main(args: argparse.Namespace) -> None:
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    if "batch1_public_windows" in plan["selected_batches"] and not args.public_streams_dir:
        raise ValueError("--public-streams-dir is required for batch1_public_windows")
    out = Path(args.out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
    inputs = [*sorted((ROOT / "src/pa").glob("*.py")), Path(__file__).resolve(), DEFAULT_CALIBRATION_ARTIFACT]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}

    endpoint_models = None
    warmups = []
    if args.backend == "openai":
        endpoint_models = probe_vllm_endpoint(args.base_url)
        warmups = await warmup_triton(args.base_url, args.model)

    meta_path = out / "metadata.json"
    meta = {
        "experiment_version": "v2.2",
        "git_commit": commit,
        "git_clean": not bool(dirty),
        "platform": platform.platform(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "plan": plan,
        "endpoint_models": endpoint_models,
        "warmup": warmups,
        "source_sha256": hashes,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(meta_path, meta)

    backend_cfg = {
        "backend_kind": args.backend,
        "model_id": args.model,
        "base_url": args.base_url,
        "backend_profile": "vllm",
        "api_key": os.getenv("PA_API_KEY", "EMPTY"),
        "speedup": args.speedup,
    }

    if args.batch in ("all", "batch1_s1_s12_seed51"):
        rows = await execute_scored_trace_set(
            discover_s1_s12(), args.variants, [51], out / "s1_s12_runs.jsonl",
            backend_cfg=backend_cfg, commit=commit,
        )
        write_json(out / "summary_s1_s12.json", summarize_scored_rows(rows, args.variants))

    if args.batch in ("all", "batch1_parametric8"):
        rows = await execute_scored_trace_set(
            discover_parametric_8(), args.variants, [51], out / "parametric8_real_asr.jsonl",
            backend_cfg=backend_cfg, commit=commit, oracle_asr=False,
        )
        write_json(out / "summary_parametric8_real_asr.json", summarize_scored_rows(rows, args.variants))

    if args.batch in ("all", "batch1_oracle_asr_diag"):
        rows = await execute_scored_trace_set(
            discover_parametric_8(), args.variants, [51], out / "parametric8_oracle_asr_diag.jsonl",
            backend_cfg=backend_cfg, commit=commit, oracle_asr=True,
        )
        write_json(out / "summary_parametric8_oracle_asr_diag.json", summarize_scored_rows(rows, args.variants))

    if args.batch in ("all", "batch1_public_windows"):
        streams = Path(args.public_streams_dir).expanduser().resolve()
        cost_root = streams.parent if out.is_relative_to(ROOT) else out
        port = urlsplit(args.base_url).port if args.backend == "openai" else None
        await streambench.replay_streams(
            streams, cost_root / f"public_cost_{time.time_ns()}", methods=args.variants,
            variants=BASELINES, local_port=port, model=args.model,
        )

    if args.batch in ("all", "batch2_s1_s12_seeds52_53"):
        seeds = plan["selected_batches"]["batch2_s1_s12_seeds52_53"]["seeds"]
        rows = await execute_scored_trace_set(
            discover_s1_s12(), args.variants, seeds, out / "s1_s12_runs.jsonl",
            backend_cfg=backend_cfg, commit=commit,
        )
        write_json(out / "summary_s1_s12.json", summarize_scored_rows(rows, args.variants))

    if args.batch in ("all", "batch3_stress_300s"):
        stress_paths = [ROOT / "benchmarks/stress" / f"stress_{lvl}" for lvl in ("light", "near_saturated", "overloaded")]
        rows = await execute_scored_trace_set(
            stress_paths, args.variants, [51], out / "stress_300s_runs.jsonl",
            backend_cfg=backend_cfg, commit=commit, sample_interval_ms=250,
        )
        write_json(out / "summary_stress_300s.json", summarize_scored_rows(rows, args.variants))

    if args.batch in ("all", "batch4_challenge_v1"):
        rows = await execute_scored_trace_set(
            discover_challenge_v1(), args.variants, [51], out / "challenge_v1_runs.jsonl",
            backend_cfg=backend_cfg, commit=commit,
        )
        write_json(out / "summary_challenge_v1.json", summarize_scored_rows(rows, args.variants))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--batch",
        default="batch1_s1_s12_seed51",
        choices=[
            "all",
            "batch1_s1_s12_seed51",
            "batch1_parametric8",
            "batch1_oracle_asr_diag",
            "batch1_public_windows",
            "batch2_s1_s12_seeds52_53",
            "batch3_stress_300s",
            "batch4_challenge_v1",
        ],
    )
    p.add_argument("--variants", nargs="+", default=["B0", "B3", "A-fix", "A-preroute", "A-short"], choices=list(VARIANT_SPECS))
    p.add_argument("--backend", choices=["mock", "openai"], default="openai")
    p.add_argument("--base-url", default="http://127.0.0.1:18029/v1")
    p.add_argument("--model", default="qwen3.5-9b")
    p.add_argument("--speedup", type=float, default=1.0)
    p.add_argument("--out-dir", default=str(ROOT / "artifacts/experiments/qwen35_9b_v22_eval"))
    p.add_argument("--public-streams-dir", help="Path to outside-repo semi-synthetic public streams folder")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
