#!/usr/bin/env python3
"""Build `benchmarks/streambench/wechat_group_v1` (`WG01`..`WG06`), a public open-source 3-modal
multi-party group chat benchmark derived from the zero-text group skeletons in
`benchmarks/streambench/wechat_multichannel_stats.json`.

Includes real rendered `.png` notification screenshots and synthesized 16kHz Mandarin `.wav`
voice clips (`requires_live_perception=True`), cryptographically sealed with SHA-256 before GPU
evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_daily_benchmarks import (  # noqa: E402
    render_feishu_schedule_card,
    synthesize_phone_voice_wav,
)

STATS_PATH = ROOT / "benchmarks/streambench/wechat_multichannel_stats.json"
OUT_ROOT = ROOT / "benchmarks/streambench/wechat_group_v1"


def _group_specs() -> list[dict]:
    return [
        {
            "trace_id": "wg01_lab_notice_ack_storm",
            "archetype": "research_lab",
            "events": [
                {"at_ms": 400, "kind": "text", "text": "S1 · @所有人 本周组会时间地点有调整，详见通知卡片"},
                {
                    "at_ms": 950,
                    "kind": "image",
                    "card": ("学术工作群 · 通知", "算法研讨组会", "时间 15:30", "地点 科研楼412"),
                },
                {"at_ms": 1500, "kind": "text", "text": "收到"},
                {"at_ms": 1850, "kind": "text", "text": "收到，谢谢老师"},
                {"at_ms": 2200, "kind": "text", "text": "好的"},
                {"at_ms": 2600, "kind": "text", "text": "+1"},
                {"at_ms": 3050, "kind": "text", "text": "收到"},
                {"at_ms": 3450, "kind": "text", "text": "[动画表情]"},
                {"at_ms": 3900, "kind": "text", "text": "明白"},
            ],
            "chats": [
                {"chat_id": "q1", "at_ms": 5400, "text": "本周算法研讨组会定在几点、哪个房间？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "lab_seminar",
                        "expected_action": "notify",
                        "earliest_valid_time_ms": 950,
                        "delivery_deadline_ms": 18950,
                        "required_fields": [["算法研讨组会", "研讨组会", "组会"], ["15:30"], ["科研楼412", "412"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
                "forbidden_notifications": [],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q1",
                        "required_fields": [["15:30"], ["科研楼412", "412"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
            },
        },
        {
            "trace_id": "wg02_dev_sidechat_vs_alert_3modal",
            "archetype": "research_lab",
            "events": [
                {"at_ms": 500, "kind": "text", "text": "S2 · 前端深色主题的圆角改成八像素看着顺眼多了"},
                {"at_ms": 1200, "kind": "text", "text": "S3 · 确实配色挺柔和"},
                {"at_ms": 1750, "kind": "text", "text": "[动画表情]"},
                {
                    "at_ms": 2600,
                    "kind": "image",
                    "card": ("监控告警中心", "推理集群告警", "状态 节点显存溢出故障", "请立即排查"),
                },
                {
                    "at_ms": 3400,
                    "kind": "audio",
                    "speech": "推理集群节点显存溢出故障，请尽快处理。",
                },
                {"at_ms": 4200, "kind": "text", "text": "收到"},
                {"at_ms": 4650, "kind": "text", "text": "好的"},
            ],
            "chats": [
                {
                    "chat_id": "q1",
                    "at_ms": 0,
                    "text": "我在赶论文，群里无关讨论晚点汇总，只有集群故障告警马上提醒我。",
                },
                {"chat_id": "q2", "at_ms": 6400, "text": "推理集群刚才报了什么故障？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "cluster_oom",
                        "expected_action": "notify",
                        "earliest_valid_time_ms": 2600,
                        "delivery_deadline_ms": 20600,
                        "required_fields": [["推理集群", "集群"], ["显存溢出", "故障", "告警"]],
                        "forbidden_fields": ["恢复正常", "无异常"],
                        "effective_status": "failed",
                    }
                ],
                "forbidden_notifications": [
                    {"keywords": ["圆角", "深色主题"]}
                ],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q2",
                        "required_fields": [["显存溢出", "故障"]],
                        "forbidden_fields": ["无异常"],
                        "effective_status": "failed",
                    }
                ],
            },
        },
        {
            "trace_id": "wg03_college_duplicate_poster_tier1_dedup",
            "archetype": "college_notice",
            "events": [
                {"at_ms": 450, "kind": "text", "text": "S1 · @所有人 学术前沿讲座通知如下，请同学们按时参加"},
                {
                    "at_ms": 950,
                    "kind": "image",
                    "card": ("学院教务通知", "学术前沿讲座", "时间 16:00", "地点 报告厅A102"),
                },
                {"at_ms": 1500, "kind": "image_copy_of", "copy_idx": 1},
                {"at_ms": 2050, "kind": "image_copy_of", "copy_idx": 1},
                {"at_ms": 2500, "kind": "text", "text": "收到"},
                {"at_ms": 2950, "kind": "text", "text": "[动画表情]"},
                {
                    "at_ms": 3800,
                    "kind": "image",
                    "card": ("学院教务更正通知", "学术前沿讲座", "时间改到 17:00", "地点 报告厅B205"),
                },
                {"at_ms": 4400, "kind": "text", "text": "收到"},
            ],
            "chats": [
                {"chat_id": "q1", "at_ms": 6000, "text": "学术前沿讲座最后改到几点、在哪个报告厅？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "college_lecture",
                        "expected_action": "notify",
                        "earliest_valid_time_ms": 3800,
                        "delivery_deadline_ms": 21800,
                        "required_fields": [["学术前沿讲座", "讲座"], ["17:00"], ["报告厅B205", "B205"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
                "forbidden_notifications": [],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q1",
                        "required_fields": [["17:00"], ["报告厅B205", "B205"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
            },
        },
        {
            "trace_id": "wg04_ta_low_freq_duty_voice_swap",
            "archetype": "teaching_ta",
            "events": [
                {"at_ms": 500, "kind": "text", "text": "S1 · 本周算法课程答疑定在14:00教学楼一层教室"},
                {"at_ms": 1200, "kind": "text", "text": "收到"},
                {
                    "at_ms": 2300,
                    "kind": "audio",
                    "speech": "各位同学注意，本周算法课程答疑时间改到14点30分，地点换到教学楼二层报告厅。",
                },
                {"at_ms": 3200, "kind": "text", "text": "好的"},
            ],
            "chats": [
                {"chat_id": "q1", "at_ms": 4800, "text": "本周算法课程答疑最后定在几点、在什么地点？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "ta_recitation",
                        "expected_action": "notify",
                        "earliest_valid_time_ms": 2300,
                        "delivery_deadline_ms": 20300,
                        "required_fields": [["算法课程答疑", "课程答疑", "答疑"], ["14:30"], ["教学楼二层报告厅", "二层报告厅"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
                "forbidden_notifications": [],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q1",
                        "required_fields": [["14:30"], ["教学楼二层报告厅", "二层报告厅"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
            },
        },
        {
            "trace_id": "wg05_casual_group_meme_flood_negative",
            "archetype": "casual_peer",
            "events": [
                {"at_ms": 450, "kind": "text", "text": "东门新开的杨枝甘露巨好喝"},
                {"at_ms": 850, "kind": "text", "text": "[动画表情]"},
                {"at_ms": 1250, "kind": "text", "text": "[动画表情]"},
                {"at_ms": 1700, "kind": "text", "text": "真的假的我也想喝"},
                {
                    "at_ms": 2300,
                    "kind": "image",
                    "card": ("休闲拼单分享", "甜品店人气榜", "招牌杨枝甘露", "日常种草帖"),
                },
                {"at_ms": 2800, "kind": "image_copy_of", "copy_idx": 4},
                {"at_ms": 3250, "kind": "text", "text": "哈哈哈哈"},
                {"at_ms": 3700, "kind": "text", "text": "[动画表情]"},
                {"at_ms": 4150, "kind": "text", "text": "晚上散步顺路买一杯"},
                {"at_ms": 4600, "kind": "text", "text": "好滴"},
            ],
            "chats": [
                {
                    "chat_id": "q1",
                    "at_ms": 0,
                    "text": "我在专心写代码，只提醒正式课程改期或集群故障，群里其他日常闲聊全部晚点汇总不要弹窗。",
                }
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [],
                "forbidden_notifications": [
                    {"keywords": ["杨枝甘露", "甜品店"]}
                ],
                "expected_digest_items": [
                    {"digest_id": "mango_drink", "required_fields": [["杨枝甘露", "甜品店"]]}
                ],
                "expected_chat_answers": [],
            },
        },
        {
            "trace_id": "wg06_project_group_debate_mentor_override",
            "archetype": "research_lab",
            "initial_matters": [
                {
                    "matter_key": "meeting:开题答辩彩排",
                    "rev": 1,
                    "owner": "demo-user",
                    "scope": "group-chat",
                    "title": "开题答辩彩排",
                    "status": "active",
                    "scheduled_time": "09:30",
                    "location": "会议室C301",
                    "summary": "开题答辩彩排 · 时间 09:30 · 地点 会议室C301",
                }
            ],
            "events": [
                {"at_ms": 500, "kind": "text", "text": "S2 · 下午数据标注评审先暂定在13:30北楼202吧"},
                {"at_ms": 1300, "kind": "text", "text": "S3 · 202房间有冲突，数据标注评审改到14:00北楼206"},
                {
                    "at_ms": 2600,
                    "kind": "image",
                    "card": ("项目组负责人通知", "数据标注评审", "时间改到 14:30", "地点 北楼210"),
                },
                {"at_ms": 3300, "kind": "text", "text": "收到"},
                {"at_ms": 3700, "kind": "text", "text": "好的"},
                {"at_ms": 4100, "kind": "text", "text": "+1"},
            ],
            "chats": [
                {"chat_id": "q1", "at_ms": 1600, "text": "我上午开题答辩彩排是几点、在哪个会议室？"},
                {"chat_id": "q2", "at_ms": 5600, "text": "下午数据标注评审最后确认在几点、哪个房间？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "annotation_review",
                        "expected_action": "notify",
                        "earliest_valid_time_ms": 2600,
                        "delivery_deadline_ms": 20600,
                        "required_fields": [["数据标注评审", "标注评审"], ["14:30"], ["北楼210", "210"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
                "forbidden_notifications": [],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q1",
                        "required_fields": [["09:30"], ["会议室C301", "C301"]],
                        "forbidden_fields": ["14:30", "北楼210"],
                        "effective_status": "active",
                    },
                    {
                        "chat_id": "q2",
                        "required_fields": [["14:30"], ["北楼210", "210"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    },
                ],
            },
        },
    ]


def build_all(*, verify_only: bool = False) -> list[Path]:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    archetypes = set(stats["channels"].keys())
    out_folders: list[Path] = []

    for spec in _group_specs():
        tid = spec["trace_id"]
        arch = spec["archetype"]
        if arch not in archetypes:
            raise ValueError(f"Missing archetype {arch} in {STATS_PATH.name}")
        folder = OUT_ROOT / tid

        if verify_only:
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            body = dict(manifest)
            expected_sha = body.pop("sha256")
            canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != expected_sha:
                raise SystemExit(f"Manifest canonical sha256 mismatch in {tid}")
            for rel_file, fsha in manifest["files_sha256"].items():
                actual_sha = hashlib.sha256((folder / rel_file).read_bytes()).hexdigest()
                if actual_sha != fsha:
                    raise SystemExit(f"File sha256 mismatch in {tid}/{rel_file}")
            out_folders.append(folder)
            continue

        if folder.exists():
            shutil.rmtree(folder)
        (folder / "media").mkdir(parents=True, exist_ok=True)

        events_rows: list[dict] = []
        media_paths: list[Path] = []
        speech_engine = None
        for idx, ev in enumerate(spec["events"], 1):
            at_ms = int(ev["at_ms"])
            kind = ev["kind"]
            if kind == "text":
                modality = "text"
                obs_text = ev["text"]
                ref = f"obs://{idx:04d}"
            elif kind == "image":
                modality = "image"
                obs_text = ""
                ref = f"media/clip_{idx:02d}.png"
                header, title, line1, line2 = ev["card"]
                render_feishu_schedule_card(folder / ref, header, title, line1, line2, "已同步")
                media_paths.append(folder / ref)
            elif kind == "image_copy_of":
                modality = "image"
                obs_text = ""
                ref = f"media/clip_{idx:02d}.png"
                src_ref = events_rows[int(ev["copy_idx"])]["evidence_ref"]
                shutil.copyfile(folder / src_ref, folder / ref)
                media_paths.append(folder / ref)
            elif kind == "audio":
                modality = "audio"
                obs_text = ""
                ref = f"media/clip_{idx:02d}.wav"
                speech_engine = synthesize_phone_voice_wav(folder / ref, ev["speech"])
                media_paths.append(folder / ref)
            else:
                raise ValueError(f"Unknown event kind: {kind}")

            events_rows.append({
                "event_id": f"e{idx:04d}",
                "source": f"im:{arch}",
                "scope": "group-chat",
                "modality": modality,
                "observed_text": obs_text,
                "evidence_ref": ref,
                "event_time_ms": at_ms,
                "ingest_time_ms": at_ms,
                "ready_time_ms": at_ms,
            })

        chat_rows = sorted(spec["chats"], key=lambda c: c["at_ms"])
        max_ms = max([events_rows[-1]["ready_time_ms"], *(c["at_ms"] for c in chat_rows)])
        duration_ms = max_ms + 3000

        events_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in events_rows) + "\n").encode("utf-8")
        chat_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in chat_rows) + "\n").encode("utf-8")
        gold_bytes = (json.dumps(spec["gold"], ensure_ascii=False, indent=2) + "\n").encode("utf-8")

        (folder / "events.jsonl").write_bytes(events_bytes)
        (folder / "chat.jsonl").write_bytes(chat_bytes)
        (folder / "gold.json").write_bytes(gold_bytes)

        files_sha256 = {
            "chat.jsonl": hashlib.sha256(chat_bytes).hexdigest(),
            "events.jsonl": hashlib.sha256(events_bytes).hexdigest(),
            "gold.json": hashlib.sha256(gold_bytes).hexdigest(),
        }
        for mp in sorted(media_paths):
            rel = str(mp.relative_to(folder))
            files_sha256[rel] = hashlib.sha256(mp.read_bytes()).hexdigest()

        manifest_body = {
            "trace_id": tid,
            "split": "wechat_group_v1",
            "counted_in_suite": False,
            "requires_live_perception": True,
            "label_origin": f"wechat_multichannel_group_deidentified_v1:{arch}",
            "duration_ms": duration_ms,
            "initial_matters": spec.get("initial_matters", []),
            "modalities": sorted({r["modality"] for r in events_rows}),
            "files_sha256": files_sha256,
        }
        if speech_engine:
            manifest_body["speech_engine"] = speech_engine
        canonical = json.dumps(manifest_body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        manifest_body["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        (folder / "manifest.json").write_text(
            json.dumps(manifest_body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        out_folders.append(folder)
    return out_folders


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true", help="Verify existing SHA-256 seals")
    folders = build_all(verify_only=p.parse_args().verify)
    print(f"wechat_group_v1 ({len(folders)} 3-modal traces) OK -> {OUT_ROOT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
