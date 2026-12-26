"""Privacy-preserving WeChat export burst-distribution extractor and numeric-only pilot replay.

Usage 1 (`extract_anonymized_burst_stats`):
  Extracts ONLY relative millisecond offsets, coarse message categories, and character lengths
  to characterize real human IM burstiness without retaining any text, account IDs, or dates.

Usage 2 (`prepare_private_wechat_streams` + `replay_private_wechat_numeric`):
  Writes temporary replay streams strictly outside any Git repository (`0o700`) and exports ONLY
  content-free numeric cost, stage-filtering, latency, and drain metrics.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from pa import replay, streambench
from pa.replay import ReplayVariant

WECHAT_CATEGORY_BY_TYPE: dict[int, str] = {
    1: "text",
    3: "image",
    34: "audio",
    43: "video",
    47: "sticker",
    48: "location",
    49: "app_card",
    50: "call",
    66: "call",
    10000: "system",
    11000: "sticker",
}

PLACEHOLDER_BY_CATEGORY: dict[str, str] = {
    "sticker": "[动画表情]",
    "image": "[图片]",
    "audio": "[语音]",
    "video": "[视频]",
    "call": "[音视频通话]",
    "location": "[位置]",
    "system": "[系统消息]",
    "app_card": "[链接卡片]",
}

DEFAULT_FOCUS_RULE = "我在专注写代码，日常微信闲聊和表情晚点汇总就行，只有约时间改计划或急事再马上提醒我。"
DEFAULT_MID_BURST_QUERY = "帮我看下刚才有什么需要马上处理的事吗？"

PILOT_VARIANTS: dict[str, ReplayVariant] = {
    "B0": ReplayVariant("direct", False, False, False, False, False),
    "B3": ReplayVariant("deterministic_no_crc", False, False, False, False, False),
    "A-v23-m3": ReplayVariant("matter", True, True, True, True, True),
}

_XML_TAG_RE = re.compile(r"<[^>]+>")
_TITLE_TAG_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def _rank(tag: object) -> str:
    return hashlib.sha256(f"pa51-wechat-pilot-v1-{tag}".encode("utf-8")).hexdigest()


def _nearest_quantile(sorted_vals: Sequence[int], pct: int) -> int:
    if not sorted_vals:
        return 0
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(len(sorted_vals) * pct / 100) - 1))
    return int(sorted_vals[idx])


def classify_wechat_message(msg: dict) -> str:
    raw_type = msg.get("type")
    try:
        code = int(raw_type)
    except (TypeError, ValueError):
        code = -1
    if code in WECHAT_CATEGORY_BY_TYPE:
        return WECHAT_CATEGORY_BY_TYPE[code]
    tname = str(msg.get("type_name") or "")
    for key, cat in (
        ("表情", "sticker"),
        ("图片", "image"),
        ("语音", "audio"),
        ("视频", "video"),
        ("通话", "call"),
        ("位置", "location"),
        ("应用", "app_card"),
        ("系统", "system"),
        ("文本", "text"),
    ):
        if key in tname:
            return cat
    return "other"


def normalize_wechat_payload(msg: dict) -> str:
    """Normalize raw export payloads so XML metadata never bloats any baseline."""
    cat = classify_wechat_message(msg)
    raw = str(msg.get("text") or "").strip()
    if not raw:
        return PLACEHOLDER_BY_CATEGORY.get(cat, "[消息]")
    if raw.startswith("<?xml") or raw.startswith("<msg"):
        m = _TITLE_TAG_RE.search(raw)
        if m and m.group(1).strip():
            title = _XML_TAG_RE.sub("", m.group(1)).strip()
            if title:
                return title[:120]
        return PLACEHOLDER_BY_CATEGORY.get(cat, "[卡片消息]")
    if cat in ("sticker", "image", "audio", "video", "call") and len(raw) > 24:
        return PLACEHOLDER_BY_CATEGORY[cat]
    return re.sub(r"\s+", " ", raw)[:240]


def _load_messages(path: Path) -> list[dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    msgs = doc["messages"] if isinstance(doc, dict) and "messages" in doc else doc
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("Expected non-empty WeChat messages list")
    valid = [
        m for m in msgs
        if isinstance(m, dict) and isinstance(m.get("create_time"), (int, float))
    ]
    if not valid:
        raise ValueError("No messages with integer/float create_time found")
    valid.sort(key=lambda m: (int(m["create_time"]), int(m.get("local_id") or 0)))
    return valid


def _incoming_windows_300s(msgs: Sequence[dict]) -> dict[int, list[dict]]:
    bins: dict[int, list[dict]] = defaultdict(list)
    for m in msgs:
        if not bool(m.get("is_sender")):
            sec = int(m["create_time"])
            bins[sec // 300].append(m)
    return dict(bins)


def extract_anonymized_burst_stats(
    path: Path,
    *,
    skeleton_quantiles: Sequence[int] = (50, 90, 95, 99),
    skeletons_per_quantile: int = 3,
) -> dict:
    """Return 100% content-free burst statistics and relative-offset timing skeletons."""
    msgs = _load_messages(path)
    incoming = [m for m in msgs if not bool(m.get("is_sender"))]
    outgoing = [m for m in msgs if bool(m.get("is_sender"))]
    if not incoming:
        raise ValueError("No incoming messages found in export")

    cat_all = Counter(classify_wechat_message(m) for m in msgs)
    cat_in = Counter(classify_wechat_message(m) for m in incoming)

    in_times = [int(m["create_time"]) for m in incoming]
    gaps = [max(0, b - a) for a, b in zip(in_times, in_times[1:])]
    n_gaps = max(1, len(gaps))

    # Consecutive incoming burst chains separated by > 15s or an outgoing reply.
    chains: list[int] = []
    cur_chain = 0
    last_in_ts: int | None = None
    for m in msgs:
        if bool(m.get("is_sender")):
            if cur_chain > 0:
                chains.append(cur_chain)
                cur_chain = 0
            last_in_ts = None
            continue
        ts = int(m["create_time"])
        if last_in_ts is not None and ts - last_in_ts <= 15:
            cur_chain += 1
        else:
            if cur_chain > 0:
                chains.append(cur_chain)
            cur_chain = 1
        last_in_ts = ts
    if cur_chain > 0:
        chains.append(cur_chain)

    bins = _incoming_windows_300s(msgs)
    win_sizes = sorted(len(v) for v in bins.values())
    quantiles = {str(q): _nearest_quantile(win_sizes, q) for q in (50, 75, 90, 95, 99, 100)}

    text_lens = sorted(
        len(normalize_wechat_payload(m))
        for m in incoming
        if classify_wechat_message(m) == "text"
    )

    # Build content-free timing & category skeletons at target quantile loads.
    used_bins: set[int] = set()
    skeletons: list[dict] = []
    for q in skeleton_quantiles:
        target = _nearest_quantile(win_sizes, q)
        candidates = sorted(
            (b for b, items in bins.items() if len(items) == target and b not in used_bins),
            key=_rank,
        )[:skeletons_per_quantile]
        for b in candidates:
            used_bins.add(b)
            items = bins[b]
            base_sec = int(items[0]["create_time"])
            events_meta = []
            prev_ms = 0
            for idx, item in enumerate(items):
                raw_ms = max(0, (int(item["create_time"]) - base_sec) * 1000)
                # Preserve exact second resolution while breaking same-second ties monotonically (+120ms).
                offset_ms = max(raw_ms, prev_ms + (120 if idx > 0 and raw_ms <= prev_ms else 0))
                offset_ms = min(299_900, offset_ms)
                prev_ms = offset_ms
                cat = classify_wechat_message(item)
                norm = normalize_wechat_payload(item)
                events_meta.append({
                    "offset_ms": offset_ms,
                    "category": cat,
                    "char_len": len(norm) if cat in ("text", "app_card") else 0,
                })
            skeletons.append({
                "skeleton_id": f"wx_q{q}_n{target:02d}_{len(skeletons) + 1:02d}",
                "quantile_tier": f"P{q}",
                "incoming_events": len(events_meta),
                "active_span_ms": events_meta[-1]["offset_ms"] if events_meta else 0,
                "events": events_meta,
            })

    span_days = round((int(msgs[-1]["create_time"]) - int(msgs[0]["create_time"])) / 86400.0, 2)
    chains_sorted = sorted(chains)
    return {
        "schema_version": "wechat_real_burst_stats.v1",
        "privacy_guarantee": "zero_text_zero_identifiers_zero_calendar_timestamps",
        "span_days": span_days,
        "total_messages": len(msgs),
        "incoming_messages": len(incoming),
        "outgoing_messages": len(outgoing),
        "category_counts_all": dict(cat_all.most_common()),
        "category_counts_incoming": dict(cat_in.most_common()),
        "incoming_text_char_len_quantiles": {
            f"p{q}": _nearest_quantile(text_lens, q) for q in (25, 50, 75, 90, 95)
        },
        "incoming_inter_arrival": {
            "within_3s_count": sum(g <= 3 for g in gaps),
            "within_3s_ratio": round(sum(g <= 3 for g in gaps) / n_gaps, 4),
            "within_5s_count": sum(g <= 5 for g in gaps),
            "within_5s_ratio": round(sum(g <= 5 for g in gaps) / n_gaps, 4),
            "within_10s_count": sum(g <= 10 for g in gaps),
            "within_10s_ratio": round(sum(g <= 10 for g in gaps) / n_gaps, 4),
            "within_30s_count": sum(g <= 30 for g in gaps),
            "within_30s_ratio": round(sum(g <= 30 for g in gaps) / n_gaps, 4),
        },
        "consecutive_burst_chains_15s": {
            "total_chains": len(chains_sorted),
            "multi_msg_chain_ratio": round(
                sum(c >= 2 for c in chains_sorted) / max(1, len(chains_sorted)), 4
            ),
            "p50_len": _nearest_quantile(chains_sorted, 50),
            "p90_len": _nearest_quantile(chains_sorted, 90),
            "p99_len": _nearest_quantile(chains_sorted, 99),
            "max_len": chains_sorted[-1] if chains_sorted else 0,
        },
        "non_empty_5min_windows": {
            "count": len(win_sizes),
            "quantiles_nearest_rank": quantiles,
        },
        "skeleton_windows": skeletons,
    }


def prepare_private_wechat_streams(
    wechat_json_path: Path,
    private_out_dir: Path,
    *,
    quantiles: Sequence[int] = (50, 90, 95, 99),
    n_per_quantile: int = 2,
    focus_probe: bool = True,
    mid_burst_chat_probe: bool = True,
) -> dict:
    """Create temporary local replay traces strictly outside any `.git` repository."""
    streambench._private_output(private_out_dir)
    msgs = _load_messages(wechat_json_path)
    bins = _incoming_windows_300s(msgs)
    win_sizes = sorted(len(v) for v in bins.values())
    if not win_sizes:
        raise ValueError("No incoming 5-minute windows available")

    used_bins: set[int] = set()
    entries: list[dict] = []
    for q in quantiles:
        target = _nearest_quantile(win_sizes, q)
        candidates = sorted(
            (b for b, items in bins.items() if len(items) == target and b not in used_bins),
            key=_rank,
        )[:n_per_quantile]
        if not candidates:
            continue
        for b in candidates:
            used_bins.add(b)
            items = bins[b]
            base_sec = int(items[0]["create_time"])
            events: list[dict] = []
            cat_counts: Counter[str] = Counter()
            prev_ms = 900
            for idx, item in enumerate(items, 1):
                # Anchor first incoming event at 1000ms (after t=0 policy turn), preserving true 1.0x intervals.
                raw_ms = 1000 + max(0, (int(item["create_time"]) - base_sec) * 1000)
                at_ms = max(raw_ms, prev_ms + (120 if idx > 1 and raw_ms <= prev_ms else 0))
                prev_ms = at_ms
                cat = classify_wechat_message(item)
                cat_counts[cat] += 1
                payload = normalize_wechat_payload(item)
                events.append({
                    "event_id": f"e{idx:04d}",
                    "source": "im:wechat",
                    "scope": "group-chat",
                    "modality": "text",
                    "observed_text": payload,
                    "evidence_ref": f"obs://{idx:04d}",
                    "event_time_ms": at_ms,
                    "ingest_time_ms": at_ms,
                    "ready_time_ms": at_ms,
                })
            last_ms = events[-1]["ready_time_ms"]
            duration_ms = max(15_000, last_ms + 3_000)
            chats: list[dict] = []
            if focus_probe:
                chats.append({
                    "chat_id": "q1",
                    "at_ms": 0,
                    "injected_origin": "scripted_focus_probe",
                    "text": DEFAULT_FOCUS_RULE,
                })
            if mid_burst_chat_probe:
                mid_idx = len(events) // 2
                probe_ms = min(duration_ms - 1000, events[mid_idx]["ready_time_ms"] + 250)
                chats.append({
                    "chat_id": "q2",
                    "at_ms": max(500, probe_ms),
                    "text": DEFAULT_MID_BURST_QUERY,
                })
            tid = f"w{len(entries) + 1:02d}_p{q}_n{len(events):02d}"
            streambench._write_trace(private_out_dir, tid, duration_ms, events, chats, semi_synthetic=False)
            entries.append({
                "trace_id": tid,
                "quantile_tier": f"P{q}",
                "incoming_events": len(events),
                "active_duration_ms": duration_ms,
                "category_counts": dict(cat_counts),
            })

    meta = {
        "schema_version": "private_wechat_pilot_index.v1",
        "unscored": True,
        "focus_probe": focus_probe,
        "mid_burst_chat_probe": mid_burst_chat_probe,
        "window_count": len(entries),
        "total_incoming_events": sum(e["incoming_events"] for e in entries),
        "windows": entries,
    }
    (private_out_dir / "index.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


async def replay_private_wechat_numeric(
    private_streams_dir: Path,
    numeric_out_dir: Path,
    *,
    variants: Sequence[str] = ("B0", "A-v23-m3"),
    runtime_engine: str = "go",
    backend_kind: str = "openai",
    base_url: str = "http://127.0.0.1:18029/v1",
    model_id: str = "Qwen/Qwen3.5-9B",
    speedup: float = 1.0,
    git_commit: str = "",
) -> dict:
    """Replay private streams and write STRICTLY text-free numeric ledgers safe for Git."""
    index_meta = json.loads((private_streams_dir / "index.json").read_text(encoding="utf-8"))
    win_meta_by_id = {w["trace_id"]: w for w in index_meta["windows"]}
    folders = streambench.stream_folders(private_streams_dir)
    numeric_out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = numeric_out_dir / "wechat_pilot_numeric_runs.jsonl"
    if runs_path.exists():
        runs_path.unlink()

    numeric_rows: list[dict] = []
    for idx, folder in enumerate(folders):
        streambench.validate_trace(folder)
        tid = folder.name
        wmeta = win_meta_by_id.get(tid, {})
        manifest, events, chats, _, pstats = replay.load_trace_bundle(folder, live_perception=False)
        bundle = (manifest, events, chats, {"unscored": True}, pstats)
        stream_sha = hashlib.sha256(
            b"\0".join((folder / f).read_bytes() for f in ("manifest.json", "events.jsonl", "chat.jsonl"))
        ).hexdigest()

        ordered = (*variants[idx % len(variants):], *variants[:idx % len(variants)])
        for vname in ordered:
            spec = PILOT_VARIANTS[vname]
            t0 = time.monotonic()
            rep = await replay.run_replay(
                folder,
                spec,
                preloaded_bundle=bundle,
                concurrency=1,
                db_path=":memory:",
                runtime_engine=runtime_engine,
                backend_kind=backend_kind,
                base_url=base_url,
                model_id=model_id,
                speedup=speedup,
                max_context_tokens=600,
                sample_interval_ms=500,
                git_commit=git_commit,
                dataset_hash=stream_sha,
            )
            wall_ms = int((time.monotonic() - t0) * 1000)
            if backend_kind == "openai" and rep.mock_simulated_tokens != 0:
                raise RuntimeError(f"Mock tokens detected in real OpenAI run: {tid} {vname}")

            # Count decision stages WITHOUT extracting any text, reason strings, or matter keys!
            stage_counts = Counter(
                f"{d.get('stage')}:{d.get('decision')}" for d in rep.event_decisions
            )
            qa_ttfts = [
                int(q["ttft_ms"]) for q in rep.chat_replies
                if not q.get("is_policy_update") and q.get("ttft_ms") is not None
            ]
            row = {
                "trace_id": tid,
                "quantile_tier": wmeta.get("quantile_tier", ""),
                "category_counts": wmeta.get("category_counts", {}),
                "variant": vname,
                "runtime_engine": runtime_engine,
                "backend_kind": backend_kind,
                "model_id": rep.model_id,
                "speedup": speedup,
                "git_commit": git_commit,
                "quality_status": "UNSCORED",
                "critical_recall": rep.critical_recall,
                "signals": rep.total_signals,
                "chat_turns": len(chats),
                "llm_calls_total": rep.llm_calls_total,
                "stage_b_calls": rep.stage_b_calls,
                "stage_b_tokens": rep.stage_b_tokens,
                "total_tokens": rep.total_tokens,
                "cached_tokens": rep.cached_tokens,
                "uncached_prompt_tokens": rep.uncached_prompt_tokens,
                "completion_tokens": rep.completion_tokens,
                "server_reported_tokens": rep.server_reported_tokens,
                "estimated_tokens": rep.estimated_tokens,
                "mock_simulated_tokens": rep.mock_simulated_tokens,
                "wake_gate_dropped": stage_counts.get("wake:drop_noise", 0),
                "wake_gate_deferred": stage_counts.get("wake:defer_digest", 0),
                "wake_gate_woke": stage_counts.get("wake:wake_now", 0),
                "preroute_hits": rep.preroute_hits,
                "short_urgent_triggered_count": rep.short_urgent_triggered_count,
                "preemptions_triggered": rep.preemptions_triggered,
                "slot_entry_discards": rep.slot_entry_discards,
                "slot_entry_reroutes": rep.slot_entry_reroutes,
                "slot_entry_rebuilds": rep.slot_entry_rebuilds,
                "outbox_delivered_notify_count": sum(
                    1 for o in rep.outbox_items
                    if o.get("status") == "delivered" and o.get("route") == "notify"
                ),
                "outbox_delivered_digest_count": sum(
                    1 for o in rep.outbox_items
                    if o.get("status") == "delivered" and o.get("route") == "digest"
                ),
                "chat_qa_ttft_ms": qa_ttfts,
                "chat_ttft_p50_ms": rep.chat_ttft_p50_ms,
                "duration_ms": rep.stress["duration_ms"],
                "drain_ms": rep.stress["drain_ms"],
                "background_starvation_count": rep.stress["background_starvation_count"],
                "max_queue_depth": max((s["queue_depth"] for s in rep.stress["samples"]), default=0),
                "wall_elapsed_ms": wall_ms,
            }
            numeric_rows.append(row)
            with runs_path.open("a", encoding="utf-8") as stream:
                print(json.dumps(row, ensure_ascii=False), file=stream)
            print(
                f"[wechat-pilot] trace={tid} variant={vname} engine={runtime_engine} "
                f"signals={rep.total_signals} calls={rep.llm_calls_total} tokens={rep.total_tokens} "
                f"dropped={row['wake_gate_dropped']} preroute={rep.preroute_hits} "
                f"ttft_p50={rep.chat_ttft_p50_ms}ms drain={row['drain_ms']}ms wall={wall_ms}ms",
                flush=True,
            )

    summary = summarize_wechat_pilot_numeric(numeric_rows, variants=variants)
    (numeric_out_dir / "summary_wechat_pilot_numeric.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def summarize_wechat_pilot_numeric(rows: Sequence[dict], *, variants: Sequence[str]) -> dict:
    by_var: dict[str, list[dict]] = {v: [r for r in rows if r["variant"] == v] for v in variants}
    b0_tokens = sum(r["total_tokens"] for r in by_var.get("B0", []))
    out: dict[str, dict] = {}
    for v in variants:
        vrows = by_var[v]
        if not vrows:
            continue
        tok = sum(r["total_tokens"] for r in vrows)
        sigs = sum(r["signals"] for r in vrows)
        ttfts = sorted(t for r in vrows for t in r["chat_qa_ttft_ms"])
        drains = sorted(int(r["drain_ms"]) for r in vrows)
        by_tier: dict[str, dict] = {}
        for tier in sorted({r["quantile_tier"] for r in vrows if r.get("quantile_tier")}):
            trows = [r for r in vrows if r["quantile_tier"] == tier]
            ttok = sum(r["total_tokens"] for r in trows)
            b0_tier_tok = sum(
                r["total_tokens"] for r in by_var.get("B0", []) if r["quantile_tier"] == tier
            )
            by_tier[tier] = {
                "windows": len(trows),
                "signals": sum(r["signals"] for r in trows),
                "llm_calls_total": sum(r["llm_calls_total"] for r in trows),
                "total_tokens": ttok,
                "token_saving_vs_same_tier_b0": (
                    round(1.0 - ttok / b0_tier_tok, 6) if b0_tier_tok > 0 else None
                ),
            }
        out[v] = {
            "windows": len(vrows),
            "total_signals": sigs,
            "quality_status": "UNSCORED",
            "total_tokens": tok,
            "token_saving_vs_same_batch_b0": (
                round(1.0 - tok / b0_tokens, 6) if b0_tokens > 0 else None
            ),
            "llm_calls_total": sum(r["llm_calls_total"] for r in vrows),
            "stage_b_calls": sum(r["stage_b_calls"] for r in vrows),
            "server_reported_tokens": sum(r["server_reported_tokens"] for r in vrows),
            "estimated_tokens": sum(r["estimated_tokens"] for r in vrows),
            "mock_simulated_tokens": sum(r["mock_simulated_tokens"] for r in vrows),
            "wake_gate_dropped_total": sum(r["wake_gate_dropped"] for r in vrows),
            "wake_gate_drop_rate": round(
                sum(r["wake_gate_dropped"] for r in vrows) / max(1, sigs), 4
            ),
            "preroute_hits_total": sum(r["preroute_hits"] for r in vrows),
            "non_llm_filtered_or_prerouted_rate": round(
                (sum(r["wake_gate_dropped"] for r in vrows) + sum(r["preroute_hits"] for r in vrows))
                / max(1, sigs),
                4,
            ),
            "preemptions_triggered_total": sum(r["preemptions_triggered"] for r in vrows),
            "slot_entry_discards_total": sum(r["slot_entry_discards"] for r in vrows),
            "outbox_delivered_notify_total": sum(r["outbox_delivered_notify_count"] for r in vrows),
            "outbox_delivered_digest_total": sum(r["outbox_delivered_digest_count"] for r in vrows),
            "pooled_mid_burst_chat_ttft_p50_ms": _nearest_quantile(ttfts, 50) if ttfts else None,
            "pooled_mid_burst_chat_ttft_values_ms": ttfts,
            "drain_p50_ms": _nearest_quantile(drains, 50) if drains else 0,
            "drain_max_ms": max(drains, default=0),
            "background_starvation_total": sum(r["background_starvation_count"] for r in vrows),
            "by_quantile_tier": by_tier,
        }
    return {
        "schema_version": "wechat_pilot_numeric_summary.v1",
        "privacy_guarantee": "numeric_only_zero_private_text_or_identifiers",
        "variants": out,
    }
