#!/usr/bin/env python3
"""Interleaved v2 runs. Example smoke run:

uv run python scripts/run_v2_experiments.py --trace benchmarks/traces/golden_meeting_storm \
    --seeds 7 9 --repeats 2 --ablations no_stream_abort --stages mid --stress smoke_60s
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import statistics
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from pa import evaluator
from pa.replay import STAGES, load_trace_bundle, run_preemption_benchmark, run_replay, run_stress_test
from pa.scheduler import AblationConfig
from pa.wake_gate import DEFAULT_CALIBRATION_ARTIFACT

ROOT = Path(__file__).resolve().parents[1]
ORDER = ("direct", "custom_window", "matter", "direct_priority", "deterministic_no_crc", "chat_only")
FACTORS = tuple(AblationConfig.__dataclass_fields__)


def item_scores(trace, report):
    """Use the scorer's full interruption verdict before attributing individual facts."""
    gold = evaluator.load_gold(trace)
    matters = [m for m in gold["expected_matters"] if m.get("expected_action", "notify") == "notify"]
    matched = {}
    entries = [o for o in report.outbox_items if o["status"] == "delivered" and o["route"] == "notify"]
    for entry in sorted(entries, key=lambda o: o["delivered_ms"]):
        if evaluator.evaluate_run(gold, [entry]).false_interruptions:
            continue
        clauses = evaluator.analyze_clauses(entry["content"])
        contexts = evaluator._contexts(clauses, matters)
        for m in matters:
            mid = m["matter_id"]
            actual = entry["delivered_ms"]
            if mid in matched or actual < m.get("earliest_valid_time_ms", 0):
                continue
            if not set(m.get("evidence_requirements", [])).issubset(entry["evidence_refs"]):
                continue
            if evaluator._verify(m, clauses, contexts[mid] if len(matters) > 1 else None)[0]:
                deadline = m.get("delivery_deadline_ms")
                matched[mid] = {"delivery_id": entry["delivery_id"], "delivered_ms": actual,
                                "on_time": deadline is None or actual <= deadline}
    if (len(matters) - len(matched) != report.missed_critical_count
            or sum(not v["on_time"] for v in matched.values()) != report.late_critical_count):
        raise ValueError(f"Item attribution mismatch in {report.run_id}")
    return {
        "notifications": {m["matter_id"]: matched.get(m["matter_id"]) for m in matters},
        "chat": {item["chat_id"]: evaluator.evaluate_run(
            {"expected_chat_answers": [item]}, [], report.chat_replies
        ).chat_accuracy for item in gold.get("expected_chat_answers", [])},
        "digest": {item["digest_id"]: evaluator.evaluate_run(
            {"expected_digest_items": [item]}, report.outbox_items
        ).digest_recall for item in gold.get("expected_digest_items", [])},
    }


def paired_bootstrap(blocks, draws, seed):
    """Resample whole paired trace families within split and boundary strata."""
    rng = random.Random(seed)
    strata = defaultdict(lambda: defaultdict(list))
    for stratum, unit, paired in blocks:
        strata[stratum][unit].append(paired)
    groups = [list(clusters.values()) for clusters in strata.values()]

    def estimates(pairs):
        result = {}
        for name in pairs[0]:
            if name == "direct":
                continue
            reference = "matter" if name in FACTORS or name == "matter_preroute" else "direct"
            baseline = sum(pair[reference]["total_tokens"] for pair in pairs)
            if baseline and name != "chat_only":
                result[f"{name}/vs/{reference}/token_saving"] = (
                    1 - sum(pair[name]["total_tokens"] for pair in pairs) / baseline
                )
            for metric in ("on_time_critical_recall", "false_interruptions", "chat_accuracy",
                           "chat_ttft_p50_ms", "digest_recall"):
                differences = [p[name][metric] - p[reference][metric] for p in pairs
                               if p[name][metric] is not None and p[reference][metric] is not None]
                if differences:
                    result[f"{name}/vs/{reference}/delta_{metric}"] = statistics.fmean(differences)
        return result

    point = estimates([p for _, _, p in blocks])
    samples = defaultdict(list)
    for _ in range(draws):
        sample = [p for group in groups for cluster in rng.choices(group, k=len(group)) for p in cluster]
        for key, value in estimates(sample).items():
            samples[key].append(value)
    results = {}
    for key, estimate in point.items():
        values = sorted(samples[key])
        limits = [values[int(q * (len(values) - 1))] for q in (0.025, 0.975)] if values else None
        results[key] = dict(estimate=estimate, ci95=limits, valid_draws=len(values))
    return dict(strata={k: len(v) for k, v in strata.items()}, paired_blocks=len(blocks),
                draws=draws, seed=seed, results=results)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append(path, data):
    with path.open("a", encoding="utf-8") as log:
        print(json.dumps(data, ensure_ascii=False), file=log)


def dataset_sha(manifest, path):
    data = dict(manifest)
    expected = data.pop("sha256", None)
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    actual = hashlib.sha256(canonical.encode()).hexdigest()
    if expected and actual != expected:
        raise ValueError(f"Manifest hash mismatch in {path}")
    for name, checksum in manifest.get("files_sha256", {}).items():
        if name == "events.jsonl" or name == "chat.jsonl" or name.startswith("media/"):
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Input hash mismatch in {path / name}")
    return actual


async def run(args):
    paths = list(map(Path, args.trace or []))
    if not paths:
        paths = sorted(p.parent for root in args.traces_root for p in Path(root).glob("*/manifest.json")
                       if json.loads(p.read_text()).get("counted_in_suite", True))
    if not paths:
        raise ValueError("No input traces")
    out = ROOT / "artifacts/experiments" / args.experiment_id
    if out.parent != ROOT / "artifacts/experiments" or out.name in (".", ".."):
        raise ValueError("Expected a single experiment ID")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    inputs = [*sorted((ROOT / "src/pa").glob("*.py")), Path(__file__).resolve(), DEFAULT_CALIBRATION_ARTIFACT]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    out.mkdir(parents=True, exist_ok=False)
    variants = (*ORDER, "matter_preroute") if args.policy_prerouting else ORDER
    write_json(out / "metadata.json", dict(args=vars(args), git_commit=commit, source_sha256=hashes,
                                          order=variants, started=datetime.now(timezone.utc).isoformat()))
    backend = dict(backend_kind=args.backend, model_id=args.model, speedup=args.speedup,
                   base_url=args.base_url, backend_profile=args.backend_profile,
                   api_key=os.getenv("PA_API_KEY", "EMPTY"))
    config = dict(**backend, concurrency=args.concurrency, git_commit=commit, conformal_alpha=args.alpha,
                  semantic_mode=args.semantic_mode, use_llm_policy_compiler=args.llm_policy)
    blocks = []
    for seed in args.seeds:
        order = paths.copy()
        random.Random(seed).shuffle(order)
        for repeat in range(args.repeats):
            trial = dict(seed=seed, repeat=repeat)
            for path in order:
                bundle = load_trace_bundle(path)
                manifest = bundle[0]
                dataset = dataset_sha(manifest, path)
                split = manifest.get("split", "unknown")
                unit = manifest.get("pair_id") or manifest["trace_id"]
                stratum = split + ("/boundary" if manifest.get("is_boundary_counterexample") else "/regular")
                paired = {}
                for name in (*variants, *args.ablations):
                    factor = {name: True} if name in FACTORS else {}
                    preroute = name == "matter_preroute"
                    mode = "matter" if factor or preroute else name
                    prepared = bundle
                    if name in ("no_frame_diff", "no_roi_recheck", "with_source_priors"):
                        prepared = load_trace_bundle(path, ablation=factor)
                    result = await run_replay(path, mode, **config, dataset_hash=dataset, ablation=factor,
                                              enable_policy_prerouting=preroute,
                                              preloaded_bundle=prepared)
                    record = {**trial, "variant": name, "stratum": stratum, "unit": unit,
                              "git_commit": commit, "dataset_sha256": dataset, **asdict(result),
                              "item_evaluation": item_scores(path, result)}
                    append(out / "raw_runs.jsonl", record)
                    paired[name] = {k: record[k] for k in ("total_tokens", "on_time_critical_recall",
                                    "false_interruptions", "chat_accuracy", "chat_ttft_p50_ms", "digest_recall")}
                blocks.append((stratum, unit, paired))
                print(seed, repeat, path.name, "complete", flush=True)
            for stage in args.stages:
                for cache in args.cache_states:
                    matrix = await run_preemption_benchmark(**backend, stage=stage, cache_state=cache,
                                                            seed=seed + repeat)
                    for row in matrix:
                        append(out / "preemption.jsonl", {**trial, **asdict(row)})
            for level in args.stress:
                for name in (("matter", "matter_preroute") if args.policy_prerouting else ("matter",)):
                    stress = await run_stress_test(level, **config, enable_policy_prerouting=name == "matter_preroute")
                    append(out / "stress.jsonl", {**trial, "intensity": level, "variant": name, **asdict(stress)})
    write_json(out / "bootstrap.json", paired_bootstrap(blocks, args.bootstrap, args.seeds[0]))
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--trace", action="append")
    parser.add_argument("--traces-root", nargs="+", default=["benchmarks/traces", "benchmarks/blind_test"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[51, 52, 53])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    parser.add_argument("--backend-profile", default="vllm")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model")
    parser.add_argument("--speedup", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=0.03)
    parser.add_argument("--concurrency", type=int, choices=[1, 2], default=1)
    parser.add_argument("--semantic-mode", choices=["hybrid", "llm", "rule"], default="hybrid")
    parser.add_argument("--llm-policy", action="store_true")
    parser.add_argument("--policy-prerouting", action="store_true")
    parser.add_argument("--ablations", nargs="*", choices=FACTORS, default=FACTORS)
    parser.add_argument("--stages", nargs="*", choices=STAGES, default=STAGES)
    parser.add_argument("--cache-states", nargs="+", choices=["cold", "warm"], default=["cold", "warm"])
    levels = ("smoke_60s", "light", "near_saturated", "overloaded")
    parser.add_argument("--stress", nargs="*", choices=levels, default=levels)
    args = parser.parse_args()
    if args.repeats < 1 or args.bootstrap < 1:
        parser.error("repeats and bootstrap must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
