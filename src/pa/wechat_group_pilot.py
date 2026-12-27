"""Multi-channel WeChat group + 1v1 distribution extractor (Step 1) and live OCR/Whisper
numeric-only private group replay adapter (Step 2).

Strict Privacy Contract:
- Reads `.zip` batch exports in-memory via `zipfile.ZipFile` without extracting raw conversations
  into the workspace.
- Anonymizes all group sessions into coarse academic/daily channel archetypes (`research_lab`,
  `college_notice`, `teaching_ta`, `casual_peer`, `career_info`) and speakers into per-window
  ordinal slots (`S1`, `S2`, ...).
- Persists ZERO Chinese characters, ZERO names, ZERO school/lab identifiers, and ZERO calendar
  dates in `wechat_multichannel_stats.json` and `qwen35_9b_v10_wechat_group_multimodal_numeric/`.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import subprocess
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from pa import perception, replay, streambench
from pa.schema import Modality
from pa.wechat_pilot import (
    DEFAULT_MID_BURST_QUERY,
    PILOT_VARIANTS,
    classify_wechat_message,
    extract_anonymized_burst_stats,
    normalize_wechat_payload,
)

GROUP_FOCUS_RULE = (
    "我在专注做实验写代码，微信群里的收到附和、表情包和与我无关的闲聊晚点汇总，"
    "只有重要组会课程改期或故障告警马上提醒我。"
)

_SHORT_ACK_RE = re.compile(
    r"^\s*(收到|好的|好滴|明白|了解|ok|okay|\+1|1+|收到谢谢|收到，谢谢老师|收到谢谢老师|收到，谢谢|谢谢老师|收到！|好的老师|好嘞)[！!。.~～，,\s]*$",
    re.IGNORECASE,
)


def _rank(tag: object) -> str:
    return hashlib.sha256(f"pa51-wxgroup-v1-{tag}".encode("utf-8")).hexdigest()


def _nearest_quantile(sorted_vals: Sequence[int], pct: int) -> int:
    if not sorted_vals:
        return 0
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(len(sorted_vals) * pct / 100) - 1))
    return int(sorted_vals[idx])


def _classify_group_archetype(raw_folder_name: str, msg_count: int, sticker_ratio: float) -> str:
    """Map raw local folder title to a strictly anonymized English archetype label."""
    if "实习" in raw_folder_name or "就业" in raw_folder_name:
        return "career_info"
    if "助教" in raw_folder_name:
        return "teaching_ta"
    if "摸" in raw_folder_name or sticker_ratio >= 0.10:
        return "casual_peer"
    if any(k in raw_folder_name for k in ("通知", "专硕", "新生", "学院", "班")):
        return "college_notice"
    return "research_lab"


def _iter_zip_group_sessions(zip_path: Path) -> list[dict]:
    """Load group sessions in-memory from a WeChat HTML/JS batch export zip."""
    with zipfile.ZipFile(zip_path) as zf:
        all_names = set(zf.namelist())
        sess_dirs = sorted({"/".join(Path(n).parts[:2]) for n in all_names if len(Path(n).parts) >= 3})
        raw_sessions: list[dict] = []
        for sdir in sess_dirs:
            js_chunks = sorted(
                n for n in all_names
                if n.startswith(sdir + "/") and Path(n).name.startswith("c00") and n.endswith(".js")
            )
            msgs: list[dict] = []
            for jf in js_chunks:
                raw_js = zf.read(jf).decode("utf-8", errors="ignore").strip()
                lbr, rbr = raw_js.find("["), raw_js.rfind("]")
                if 0 <= lbr < rbr:
                    arr = json.loads(raw_js[lbr : rbr + 1])
                    if isinstance(arr, list):
                        msgs.extend(
                            m for m in arr
                            if isinstance(m, dict) and isinstance(m.get("create_time"), (int, float))
                        )
            if not msgs:
                continue
            msgs.sort(key=lambda m: (int(m["create_time"]), int(m.get("local_id") or 0)))
            cats = Counter(classify_wechat_message(m) for m in msgs)
            sticker_ratio = cats["sticker"] / max(1, len(msgs))
            archetype = _classify_group_archetype(Path(sdir).name, len(msgs), sticker_ratio)

            bundled_imgs = sum(
                1 for n in all_names
                if n.startswith(sdir + "/") and Path(n).suffix.lower() in (".png", ".jpg", ".jpeg")
            )
            bundled_wavs = sum(
                1 for n in all_names
                if n.startswith(sdir + "/") and Path(n).suffix.lower() == ".wav"
            )
            raw_sessions.append({
                "sess_dir": sdir,
                "archetype": archetype,
                "messages": msgs,
                "bundled_imgs": bundled_imgs,
                "bundled_wavs": bundled_wavs,
            })

    # Assign stable anonymized IDs per archetype without retaining raw folder names.
    per_arch_seq: Counter[str] = Counter()
    for s in raw_sessions:
        per_arch_seq[s["archetype"]] += 1
        s["anon_session_id"] = f"{s['archetype']}_{per_arch_seq[s['archetype']]:02d}"
    return raw_sessions


def _resolve_best_media_in_zip(
    zf: zipfile.ZipFile, all_names: set[str], sess_dir: str, msg: dict
) -> tuple[str, str] | None:
    """Return `(modality, zip_member_path)` choosing the full-res image or wav attachment."""
    cat = classify_wechat_message(msg)
    resources = msg.get("resources")
    if not isinstance(resources, list) or not resources:
        return None
    if cat == "audio":
        for r in resources:
            if not isinstance(r, dict):
                continue
            rel = str(r.get("path") or "").lstrip("./")
            cand = f"{sess_dir}/{rel}"
            if rel.lower().endswith(".wav") and cand in all_names:
                return ("audio", cand)
    if cat == "image":
        best_member = None
        best_size = -1
        for r in resources:
            if not isinstance(r, dict):
                continue
            rel = str(r.get("path") or "").lstrip("./")
            cand = f"{sess_dir}/{rel}"
            if Path(rel).suffix.lower() in (".png", ".jpg", ".jpeg") and cand in all_names:
                fsize = zf.getinfo(cand).file_size
                # Prefer non-thumbnail or larger byte size so OCR sees crisp text.
                score = fsize + (10_000_000 if r.get("role") != "thumb" else 0)
                if score > best_size:
                    best_size = score
                    best_member = cand
        if best_member:
            return ("image", best_member)
    return None


def extract_multichannel_wechat_stats(
    personal_1v1_json: Path,
    group_batch_zip: Path,
    *,
    skeletons_per_archetype: int = 3,
) -> dict:
    """Produce a 100% zero-CJK, zero-ID 5-channel statistical comparison & group burst skeletons."""
    one_on_one = extract_anonymized_burst_stats(personal_1v1_json, skeletons_per_quantile=1)
    sessions = _iter_zip_group_sessions(group_batch_zip)

    by_arch: dict[str, list[dict]] = defaultdict(list)
    for s in sessions:
        by_arch[s["archetype"]].append(s)

    channel_summaries: dict[str, dict] = {
        "personal_1v1": {
            "sessions": 1,
            "max_unique_speakers_in_session": 2,
            "total_messages": one_on_one["total_messages"],
            "incoming_messages": one_on_one["incoming_messages"],
            "short_ack_count": 0,
            "short_ack_ratio": 0.0,
            "at_mention_count": 0,
            "at_mention_ratio": 0.0,
            "bundled_image_files": 0,
            "bundled_audio_files": 0,
            "category_counts": one_on_one["category_counts_all"],
            "incoming_within_3s_ratio": one_on_one["incoming_inter_arrival"]["within_3s_ratio"],
            "incoming_within_10s_ratio": one_on_one["incoming_inter_arrival"]["within_10s_ratio"],
            "window_5min_quantiles": one_on_one["non_empty_5min_windows"]["quantiles_nearest_rank"],
        }
    }

    skeletons: list[dict] = []
    with zipfile.ZipFile(group_batch_zip) as zf:
        all_names = set(zf.namelist())
        for arch in ("research_lab", "college_notice", "teaching_ta", "casual_peer", "career_info"):
            arch_sessions = by_arch.get(arch, [])
            if not arch_sessions:
                continue
            all_msgs = [m for s in arch_sessions for m in s["messages"]]
            in_msgs = [m for m in all_msgs if not bool(m.get("is_sender"))]
            cats = Counter(classify_wechat_message(m) for m in all_msgs)
            acks = sum(
                1 for m in all_msgs
                if classify_wechat_message(m) == "text" and _SHORT_ACK_RE.match(str(m.get("text") or "").strip())
            )
            mentions = sum(
                1 for m in all_msgs
                if classify_wechat_message(m) == "text"
                and ("@" in str(m.get("text") or "") or "所有人" in str(m.get("text") or ""))
            )

            gaps: list[int] = []
            win_sizes: list[int] = []
            candidate_windows: list[tuple[str, str, int, list[dict]]] = []
            max_speakers = 0
            for s in arch_sessions:
                s_msgs = s["messages"]
                speakers = {str(m.get("sender_wxid") or m.get("sender") or "") for m in s_msgs}
                speakers.discard("")
                max_speakers = max(max_speakers, len(speakers))
                s_in = [m for m in s_msgs if not bool(m.get("is_sender"))] or s_msgs
                ts = [int(m["create_time"]) for m in s_in]
                gaps.extend(max(0, b - a) for a, b in zip(ts, ts[1:]))
                bins: dict[int, list[dict]] = defaultdict(list)
                for m in s_in:
                    bins[int(m["create_time"]) // 300].append(m)
                for b_idx, items in bins.items():
                    win_sizes.append(len(items))
                    non_sys = sum(1 for it in items if classify_wechat_message(it) != "system")
                    if len(items) >= (3 if arch == "teaching_ta" else 5) and non_sys >= 3:
                        candidate_windows.append((s["anon_session_id"], s["sess_dir"], b_idx, items))

            win_sizes.sort()
            n_gaps = max(1, len(gaps))
            channel_summaries[arch] = {
                "sessions": len(arch_sessions),
                "max_unique_speakers_in_session": max_speakers,
                "total_messages": len(all_msgs),
                "incoming_messages": len(in_msgs),
                "short_ack_count": acks,
                "short_ack_ratio": round(acks / max(1, len(all_msgs)), 4),
                "at_mention_count": mentions,
                "at_mention_ratio": round(mentions / max(1, len(all_msgs)), 4),
                "bundled_image_files": sum(s["bundled_imgs"] for s in arch_sessions),
                "bundled_audio_files": sum(s["bundled_wavs"] for s in arch_sessions),
                "category_counts": dict(cats.most_common()),
                "incoming_within_3s_ratio": round(sum(g <= 3 for g in gaps) / n_gaps, 4),
                "incoming_within_10s_ratio": round(sum(g <= 10 for g in gaps) / n_gaps, 4),
                "window_5min_quantiles": {
                    str(q): _nearest_quantile(win_sizes, q) for q in (50, 75, 90, 95, 99, 100)
                },
            }

            if arch == "career_info" or not candidate_windows:
                continue

            # Deterministically sample active multi-speaker windows for this archetype.
            candidate_windows.sort(
                key=lambda item: (
                    -min(len(item[3]), 16),
                    _rank(f"{item[0]}:{item[2]}"),
                )
            )
            for anon_id, sdir, b_idx, items in candidate_windows[:skeletons_per_archetype]:
                base_sec = int(items[0]["create_time"])
                speaker_map: dict[str, str] = {}
                ev_list = []
                prev_ms = 0
                for idx, item in enumerate(items):
                    raw_ms = max(0, (int(item["create_time"]) - base_sec) * 1000)
                    offset_ms = min(299_900, max(raw_ms, prev_ms + (120 if idx > 0 and raw_ms <= prev_ms else 0)))
                    prev_ms = offset_ms
                    raw_sp = str(item.get("sender_wxid") or item.get("sender") or f"anon_{idx}")
                    sp_slot = speaker_map.setdefault(raw_sp, f"S{len(speaker_map) + 1}")
                    cat = classify_wechat_message(item)
                    txt = str(item.get("text") or "").strip()
                    norm = normalize_wechat_payload(item)
                    has_media = _resolve_best_media_in_zip(zf, all_names, sdir, item) is not None
                    ev_list.append({
                        "offset_ms": offset_ms,
                        "speaker_slot": sp_slot,
                        "category": cat,
                        "char_len": len(norm) if cat in ("text", "app_card") else 0,
                        "is_short_ack": bool(cat == "text" and _SHORT_ACK_RE.match(txt)),
                        "has_at_mention": bool(cat == "text" and ("@" in txt or "所有人" in txt)),
                        "has_bundled_media": has_media,
                    })
                skeletons.append({
                    "skeleton_id": f"wxg_{arch}_{len(skeletons) + 1:02d}",
                    "archetype": arch,
                    "distinct_speakers": len(speaker_map),
                    "incoming_events": len(ev_list),
                    "active_span_ms": ev_list[-1]["offset_ms"] if ev_list else 0,
                    "events": ev_list,
                })

    total_group_msgs = sum(len(s["messages"]) for s in sessions)
    return {
        "schema_version": "wechat_multichannel_stats.v1",
        "privacy_guarantee": "zero_cjk_zero_names_zero_school_or_lab_ids_zero_calendar_dates",
        "grand_total_messages": one_on_one["total_messages"] + total_group_msgs,
        "personal_1v1_messages": one_on_one["total_messages"],
        "group_sessions_count": len(sessions),
        "group_total_messages": total_group_msgs,
        "group_bundled_images_total": sum(s["bundled_imgs"] for s in sessions),
        "group_bundled_audio_total": sum(s["bundled_wavs"] for s in sessions),
        "channels": channel_summaries,
        "group_skeleton_windows": skeletons,
    }


def _stage_png(raw_bytes: bytes, dest_png: Path) -> None:
    dest_png.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.convert("RGB").save(dest_png, format="PNG")


def _stage_wav_16k_mono(raw_bytes: bytes, dest_wav: Path) -> None:
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_in = dest_wav.with_suffix(".raw.wav")
    tmp_in.write_bytes(raw_bytes)
    try:
        res = subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(tmp_in), str(dest_wav)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not dest_wav.is_file():
            dest_wav.write_bytes(raw_bytes)
    finally:
        tmp_in.unlink(missing_ok=True)


def prepare_private_group_multimodal_streams(
    group_batch_zip: Path,
    private_out_dir: Path,
    *,
    windows_per_archetype: int = 2,
    multi_speaker_windows_per_archetype: int = 0,
    max_events_per_window: int = 16,
    preserve_raw_gaps: bool = False,
) -> dict:
    """Stage temporary 3-modal & multi-speaker group windows strictly outside `.git` (`0o700`)."""
    streambench._private_output(private_out_dir)
    sessions = _iter_zip_group_sessions(group_batch_zip)
    by_arch: dict[str, list[dict]] = defaultdict(list)
    for s in sessions:
        by_arch[s["archetype"]].append(s)

    timing_mode = "raw_unclipped" if preserve_raw_gaps else "dense_clipped_160_1800ms"
    entries: list[dict] = []
    used_keys: set[tuple[str, int]] = set()

    def _emit_window(
        zf: zipfile.ZipFile,
        all_names: set[str],
        arch: str,
        sdir: str,
        items: list[dict],
        window_kind: str,
    ) -> None:
        kind_tag = "mm" if window_kind == "multimodal" else "ms"
        tid = f"g{len(entries) + 1:03d}_{arch}_{kind_tag}_n{len(items):02d}"
        folder = private_out_dir / "streams" / tid
        folder.mkdir(parents=True, exist_ok=True)

        base_sec = int(items[0]["create_time"])
        speakers: dict[str, str] = {}
        events_rows: list[dict] = []
        cat_counts: Counter[str] = Counter()
        staged_imgs = staged_wavs = 0
        prev_ms = 900

        for idx, item in enumerate(items, 1):
            raw_dt = max(0, (int(item["create_time"]) - base_sec) * 1000)
            if idx == 1:
                at_ms = 1000
            elif preserve_raw_gaps:
                raw_ms = 1000 + raw_dt
                at_ms = max(raw_ms, prev_ms + (120 if raw_ms <= prev_ms else 0))
            else:
                prev_raw = max(0, (int(items[idx - 2]["create_time"]) - base_sec) * 1000)
                gap = max(160, min(1800, raw_dt - prev_raw))
                at_ms = prev_ms + gap
            prev_ms = at_ms

            raw_sp = str(item.get("sender_wxid") or item.get("sender") or f"u_{idx}")
            sp_tag = speakers.setdefault(raw_sp, f"U{len(speakers) + 1}")
            media_info = _resolve_best_media_in_zip(zf, all_names, sdir, item)
            if media_info and media_info[0] == "image" and staged_imgs < 4:
                rel_ref = f"media/clip_{idx:04d}.png"
                _stage_png(zf.read(media_info[1]), folder / rel_ref)
                modality = "image"
                obs_text = ""
                staged_imgs += 1
                cat_counts["image_live_ocr"] += 1
            elif media_info and media_info[0] == "audio":
                rel_ref = f"media/clip_{idx:04d}.wav"
                _stage_wav_16k_mono(zf.read(media_info[1]), folder / rel_ref)
                modality = "audio"
                obs_text = ""
                staged_wavs += 1
                cat_counts["audio_live_asr"] += 1
            else:
                modality = "text"
                rel_ref = f"obs://{idx:04d}"
                payload = normalize_wechat_payload(item)
                obs_text = payload if payload.startswith("[") else f"{sp_tag} · {payload}"
                cat_counts[classify_wechat_message(item)] += 1

            events_rows.append({
                "event_id": f"e{idx:04d}",
                "source": f"im:{arch}",
                "scope": "group-chat",
                "modality": modality,
                "observed_text": obs_text,
                "evidence_ref": rel_ref,
                "event_time_ms": at_ms,
                "ingest_time_ms": at_ms,
                "ready_time_ms": at_ms,
            })

        last_ms = events_rows[-1]["ready_time_ms"]
        duration_ms = max(12_000, last_ms + 3_000)
        mid_ms = events_rows[len(events_rows) // 2]["ready_time_ms"] + 220
        chats_rows = [
            {"chat_id": "q1", "at_ms": 0, "injected_origin": "scripted_focus_probe", "text": GROUP_FOCUS_RULE},
            {"chat_id": "q2", "at_ms": min(duration_ms - 800, mid_ms), "text": DEFAULT_MID_BURST_QUERY},
        ]
        for fname, rows in (("events.jsonl", events_rows), ("chat.jsonl", chats_rows)):
            with (folder / fname).open("w", encoding="utf-8") as fh:
                for r in rows:
                    print(json.dumps(r, ensure_ascii=False), file=fh)
        manifest = {
            "trace_id": tid,
            "duration_ms": duration_ms,
            "counted_in_suite": False,
            "initial_matters": [],
            "requires_live_perception": (staged_imgs + staged_wavs) > 0,
            "unscored": True,
            "modalities": sorted({r["modality"] for r in events_rows}),
        }
        (folder / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        entries.append({
            "trace_id": tid,
            "archetype": arch,
            "window_kind": window_kind,
            "timing_mode": timing_mode,
            "distinct_speakers": len(speakers),
            "incoming_events": len(events_rows),
            "live_images": staged_imgs,
            "live_audios": staged_wavs,
            "category_counts": dict(cat_counts),
        })

    with zipfile.ZipFile(group_batch_zip) as zf:
        all_names = set(zf.namelist())
        for arch in ("research_lab", "college_notice", "teaching_ta", "casual_peer"):
            media_candidates: list[tuple[int, int, int, str, str, int, list[dict]]] = []
            multisp_candidates: list[tuple[int, int, str, str, int, list[dict]]] = []
            for s in by_arch.get(arch, []):
                s_in = [m for m in s["messages"] if not bool(m.get("is_sender"))] or s["messages"]
                bins: dict[int, list[dict]] = defaultdict(list)
                for m in s_in:
                    bins[int(m["create_time"]) // 300].append(m)
                for b_idx, items in bins.items():
                    sliced = items[:max_events_per_window]
                    media_hits = [
                        _resolve_best_media_in_zip(zf, all_names, s["sess_dir"], m)
                        for m in sliced
                    ]
                    n_audio = sum(1 for h in media_hits if h and h[0] == "audio")
                    n_img = sum(1 for h in media_hits if h and h[0] == "image")
                    n_sp = len({str(x.get("sender_wxid") or x.get("sender") or "") for x in sliced})
                    min_len = 1 if n_audio > 0 else (3 if arch == "teaching_ta" else 4)
                    if len(items) >= min_len and (n_audio + n_img > 0):
                        media_candidates.append(
                            (n_audio, min(n_img, 4), min(n_sp, 4), _rank(f"{s['anon_session_id']}:{b_idx}"),
                             s["sess_dir"], b_idx, sliced)
                        )
                    if len(items) >= 4 and n_sp >= 3:
                        multisp_candidates.append(
                            (min(n_sp, 8), min(len(sliced), 16), _rank(f"ms:{s['anon_session_id']}:{b_idx}"),
                             s["sess_dir"], b_idx, sliced)
                        )

            media_candidates.sort(key=lambda c: (-c[0], -c[1], -c[2], c[3]))
            for _, _, _, _, sdir, b_idx, items in media_candidates[:windows_per_archetype]:
                used_keys.add((sdir, b_idx))
                _emit_window(zf, all_names, arch, sdir, items, "multimodal")

            if multi_speaker_windows_per_archetype > 0:
                multisp_candidates.sort(key=lambda c: (-c[0], -c[1], c[2]))
                added_ms = 0
                for _, _, _, sdir, b_idx, items in multisp_candidates:
                    if (sdir, b_idx) in used_keys:
                        continue
                    used_keys.add((sdir, b_idx))
                    _emit_window(zf, all_names, arch, sdir, items, "multi_speaker_discussion")
                    added_ms += 1
                    if added_ms >= multi_speaker_windows_per_archetype:
                        break

    meta = {
        "schema_version": "private_wechat_group_multimodal_index.v1",
        "unscored": True,
        "timing_mode": timing_mode,
        "window_count": len(entries),
        "multi_speaker_ge3_windows": sum(1 for e in entries if e["distinct_speakers"] >= 3),
        "total_incoming_events": sum(e["incoming_events"] for e in entries),
        "total_live_images": sum(e["live_images"] for e in entries),
        "total_live_audios": sum(e["live_audios"] for e in entries),
        "windows": entries,
    }
    (private_out_dir / "index.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


async def replay_private_group_multimodal_numeric(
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
    """Run live local OCR/Whisper + remote/local LLM and export ONLY zero-CJK numeric ledgers."""
    index_meta = json.loads((private_streams_dir / "index.json").read_text(encoding="utf-8"))
    wmeta_by_id = {w["trace_id"]: w for w in index_meta["windows"]}
    folders = streambench.stream_folders(private_streams_dir)
    numeric_out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = numeric_out_dir / "wechat_group_multimodal_numeric_runs.jsonl"
    runs_path.unlink(missing_ok=True)

    audio_cache: dict = {}
    rows: list[dict] = []
    for idx, folder in enumerate(folders):
        tid = folder.name
        wmeta = wmeta_by_id[tid]
        # Execute real Apple Vision OCR + whisper.cpp locally on Mac once per window (symmetric across B0 & A).
        manifest, events, chats, _, pstats = replay.load_trace_bundle(
            folder, perception_mode="live", audio_cache=audio_cache
        )
        bundle = (manifest, events, chats, {"unscored": True}, pstats)
        has_media = any(e.modality in (Modality.IMAGE, Modality.AUDIO) for e in events)
        if has_media and not pstats:
            raise RuntimeError(f"Expected live perception records for {tid}")

        ocr_tier1 = sum(1 for p in pstats if p.modality == "image" and p.skipped_by_tier1)
        ocr_tier2 = sum(1 for p in pstats if p.modality == "image" and p.skipped_by_tier2)
        ocr_roi = sum(1 for p in pstats if p.modality == "image" and p.fine_roi_rechecked)
        asr_rechecked = sum(1 for p in pstats if p.modality == "audio" and p.asr_rechecked)
        perc_ms_total = sum(int(p.latency_ms) for p in pstats)

        ordered = (*variants[idx % len(variants):], *variants[: idx % len(variants)])
        for vname in ordered:
            spec = PILOT_VARIANTS[vname]
            t0 = time.monotonic()
            rep = await replay.run_replay(
                folder,
                spec,
                preloaded_bundle=bundle,
                perception_mode="live",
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
            )
            wall_ms = int((time.monotonic() - t0) * 1000)
            if backend_kind == "openai" and rep.mock_simulated_tokens != 0:
                raise RuntimeError(f"Mock usage detected in real OpenAI run: {tid} {vname}")

            stage_counts = Counter(f"{d.get('stage')}:{d.get('decision')}" for d in rep.event_decisions)
            qa_ttfts = [
                int(q["ttft_ms"]) for q in rep.chat_replies
                if not q.get("is_policy_update") and q.get("ttft_ms") is not None
            ]
            rec = {
                "trace_id": tid,
                "archetype": wmeta["archetype"],
                "window_kind": wmeta.get("window_kind", "multimodal"),
                "timing_mode": wmeta.get("timing_mode", "dense_clipped_160_1800ms"),
                "distinct_speakers": wmeta["distinct_speakers"],
                "live_images": wmeta["live_images"],
                "live_audios": wmeta["live_audios"],
                "category_counts": wmeta["category_counts"],
                "variant": vname,
                "runtime_engine": runtime_engine,
                "backend_kind": backend_kind,
                "model_id": rep.model_id,
                "speedup": speedup,
                "git_commit": git_commit,
                "quality_status": "UNSCORED",
                "signals": rep.total_signals,
                "perception_calls": rep.perception_calls,
                "perception_latency_total_ms": perc_ms_total,
                "ocr_tier1_sha_skips": ocr_tier1,
                "ocr_tier2_text_skips": ocr_tier2,
                "ocr_tier3_roi_rechecks": ocr_roi,
                "asr_rechecked_count": asr_rechecked,
                "llm_calls_total": rep.llm_calls_total,
                "stage_b_calls": rep.stage_b_calls,
                "total_tokens": rep.total_tokens,
                "server_reported_tokens": rep.server_reported_tokens,
                "estimated_tokens": rep.estimated_tokens,
                "mock_simulated_tokens": rep.mock_simulated_tokens,
                "wake_gate_dropped": stage_counts.get("wake:drop_noise", 0),
                "preroute_hits": rep.preroute_hits,
                "preemptions_triggered": rep.preemptions_triggered,
                "slot_entry_discards": rep.slot_entry_discards,
                "outbox_delivered_notify_count": sum(
                    1 for o in rep.outbox_items if o.get("status") == "delivered" and o.get("route") == "notify"
                ),
                "outbox_delivered_digest_count": sum(
                    1 for o in rep.outbox_items if o.get("status") == "delivered" and o.get("route") == "digest"
                ),
                "chat_qa_ttft_ms": qa_ttfts,
                "chat_ttft_p50_ms": rep.chat_ttft_p50_ms,
                "drain_ms": rep.stress["drain_ms"],
                "background_starvation_count": rep.stress["background_starvation_count"],
                "wall_elapsed_ms": wall_ms,
            }
            rows.append(rec)
            with runs_path.open("a", encoding="utf-8") as fh:
                print(json.dumps(rec, ensure_ascii=False), file=fh)
            print(
                f"[wx-group-3modal] trace={tid} variant={vname} sig={rep.total_signals} "
                f"img={wmeta['live_images']} wav={wmeta['live_audios']} perc={rep.perception_calls} "
                f"calls={rep.llm_calls_total} tok={rep.total_tokens} drop={rec['wake_gate_dropped']} "
                f"pre={rep.preroute_hits} ttft={rep.chat_ttft_p50_ms}ms wall={wall_ms}ms",
                flush=True,
            )

    summary = _summarize_group_numeric(rows, variants=variants)
    (numeric_out_dir / "summary_wechat_group_multimodal_numeric.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _summarize_group_numeric(rows: Sequence[dict], *, variants: Sequence[str]) -> dict:
    by_var = {v: [r for r in rows if r["variant"] == v] for v in variants}
    b0_tok = sum(r["total_tokens"] for r in by_var.get("B0", []))
    out: dict[str, dict] = {}
    for v in variants:
        vrows = by_var[v]
        if not vrows:
            continue
        tok = sum(r["total_tokens"] for r in vrows)
        sigs = sum(r["signals"] for r in vrows)
        ttfts = sorted(t for r in vrows for t in r["chat_qa_ttft_ms"])
        drains = sorted(int(r["drain_ms"]) for r in vrows)
        by_arch: dict[str, dict] = {}
        for arch in sorted({r["archetype"] for r in vrows}):
            arows = [r for r in vrows if r["archetype"] == arch]
            atok = sum(r["total_tokens"] for r in arows)
            b0_atok = sum(r["total_tokens"] for r in by_var.get("B0", []) if r["archetype"] == arch)
            by_arch[arch] = {
                "windows": len(arows),
                "signals": sum(r["signals"] for r in arows),
                "live_images": sum(r["live_images"] for r in arows),
                "live_audios": sum(r["live_audios"] for r in arows),
                "llm_calls_total": sum(r["llm_calls_total"] for r in arows),
                "total_tokens": atok,
                "token_saving_vs_same_archetype_b0": (
                    round(1.0 - atok / b0_atok, 6) if b0_atok > 0 else None
                ),
            }
        by_kind: dict[str, dict] = {}
        for wk in sorted({r.get("window_kind", "multimodal") for r in vrows}):
            krows = [r for r in vrows if r.get("window_kind", "multimodal") == wk]
            ktok = sum(r["total_tokens"] for r in krows)
            b0_ktok = sum(
                r["total_tokens"] for r in by_var.get("B0", [])
                if r.get("window_kind", "multimodal") == wk
            )
            by_kind[wk] = {
                "windows": len(krows),
                "signals": sum(r["signals"] for r in krows),
                "multi_speaker_ge3_windows": sum(1 for r in krows if r["distinct_speakers"] >= 3),
                "live_images": sum(r["live_images"] for r in krows),
                "live_audios": sum(r["live_audios"] for r in krows),
                "llm_calls_total": sum(r["llm_calls_total"] for r in krows),
                "total_tokens": ktok,
                "token_saving_vs_same_kind_b0": (
                    round(1.0 - ktok / b0_ktok, 6) if b0_ktok > 0 else None
                ),
            }
        out[v] = {
            "windows": len(vrows),
            "multi_speaker_ge3_windows": sum(1 for r in vrows if r["distinct_speakers"] >= 3),
            "timing_modes": sorted({r.get("timing_mode", "dense_clipped_160_1800ms") for r in vrows}),
            "total_signals": sigs,
            "total_live_images": sum(r["live_images"] for r in vrows),
            "total_live_audios": sum(r["live_audios"] for r in vrows),
            "perception_calls_total": sum(r["perception_calls"] for r in vrows),
            "ocr_tier1_sha_skips_total": sum(r["ocr_tier1_sha_skips"] for r in vrows),
            "ocr_tier2_text_skips_total": sum(r["ocr_tier2_text_skips"] for r in vrows),
            "ocr_tier3_roi_rechecks_total": sum(r["ocr_tier3_roi_rechecks"] for r in vrows),
            "quality_status": "UNSCORED",
            "total_tokens": tok,
            "token_saving_vs_same_batch_b0": round(1.0 - tok / b0_tok, 6) if b0_tok > 0 else None,
            "llm_calls_total": sum(r["llm_calls_total"] for r in vrows),
            "stage_b_calls": sum(r["stage_b_calls"] for r in vrows),
            "server_reported_tokens": sum(r["server_reported_tokens"] for r in vrows),
            "estimated_tokens": sum(r["estimated_tokens"] for r in vrows),
            "mock_simulated_tokens": sum(r["mock_simulated_tokens"] for r in vrows),
            "wake_gate_dropped_total": sum(r["wake_gate_dropped"] for r in vrows),
            "preroute_hits_total": sum(r["preroute_hits"] for r in vrows),
            "non_llm_filtered_or_prerouted_rate": round(
                (sum(r["wake_gate_dropped"] for r in vrows) + sum(r["preroute_hits"] for r in vrows))
                / max(1, sigs),
                4,
            ),
            "preemptions_triggered_total": sum(r["preemptions_triggered"] for r in vrows),
            "slot_entry_discards_total": sum(r["slot_entry_discards"] for r in vrows),
            "pooled_mid_burst_chat_ttft_p50_ms": _nearest_quantile(ttfts, 50) if ttfts else None,
            "pooled_mid_burst_chat_ttft_values_ms": ttfts,
            "drain_p50_ms": _nearest_quantile(drains, 50) if drains else 0,
            "background_starvation_total": sum(r["background_starvation_count"] for r in vrows),
            "by_archetype": by_arch,
            "by_window_kind": by_kind,
        }
    return {
        "schema_version": "wechat_group_multimodal_numeric_summary.v1",
        "privacy_guarantee": "numeric_only_zero_cjk_zero_names_zero_raw_media_in_git",
        "variants": out,
    }
