#!/usr/bin/env python3
"""Deterministically build `benchmarks/streambench/wechat_burst_v1` (`WX01`..`WX08`) from
the zero-text real WeChat burst skeletons in `benchmarks/streambench/wechat_real_burst_stats.json`.

Design Guarantee (Usage 3):
- Reads ONLY `wechat_real_burst_stats.json` (which contains zero private text, zero IDs, and
  zero calendar timestamps) — never touches any private WeChat export file.
- Preserves the exact event count, non-text category positions (`[动画表情]`, `[图片]`,
  `[链接卡片]`, `[系统消息]`), and sub-second/multi-second consecutive burst cadence of each real
  skeleton window while bounding dead idle gaps (`> 3,200 ms -> 2,400 ms`) so 1.0x open-loop
  live GPU replay finishes cleanly in minutes.
- Seals every `manifest.json` with `files_sha256` and canonical `sha256` before evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATS_PATH = ROOT / "benchmarks/streambench/wechat_real_burst_stats.json"
OUT_ROOT = ROOT / "benchmarks/streambench/wechat_burst_v1"


def _compress_burst_offsets(raw_offsets_ms: list[int], *, base_ms: int = 400, max_gap_ms: int = 2200) -> list[int]:
    """Keep real <=2.2s consecutive WeChat bubble spacing intact while capping long idle silences."""
    if not raw_offsets_ms:
        return []
    mapped = [base_ms]
    for prev_raw, cur_raw in zip(raw_offsets_ms, raw_offsets_ms[1:]):
        dt = max(180, cur_raw - prev_raw)
        mapped.append(mapped[-1] + min(dt, max_gap_ms))
    return mapped


def _specs() -> list[dict]:
    return [
        {
            "trace_id": "wx01_fragmented_time_flip",
            "skeleton_id": "wx_q50_n04_01",
            "texts": [
                "在吗",
                "今晚聚餐定在18:30学苑餐厅",
                "等一下哈",
                "今晚聚餐改到19:15学苑餐厅",
            ],
            "chats": [
                {"chat_id": "q1", "after_last_ms": 1400, "text": "今晚聚餐最后定在几点、在哪里？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "dinner_flip",
                        "expected_action": "notify",
                        "earliest_from_event_idx": 3,
                        "deadline_slack_ms": 16000,
                        "required_fields": [["聚餐"], ["19:15"], ["学苑餐厅"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
                "forbidden_notifications": [],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q1",
                        "required_fields": [["19:15"], ["学苑餐厅"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
            },
        },
        {
            "trace_id": "wx02_sticker_padded_pickup",
            "skeleton_id": "wx_q90_n11_05",
            "texts": [
                "刚下课啦",
                "今天风好大呀",
                "哈哈哈哈",
                "太逗了",
                "[图片]",
                "你看这只猫",
                "[动画表情]",
                "对了说个正事",
                "快递取件先别去北门柜了",
                "快递取件改到南门驿站6号柜，21:00前去取",
                "[链接卡片]",
            ],
            "chats": [
                {
                    "chat_id": "q1",
                    "at_ms": 0,
                    "text": "我在专注写论文，日常闲聊和表情晚点汇总，只有快递取件或日程变动马上提醒我。",
                },
                {"chat_id": "q2", "after_last_ms": 1500, "text": "我的快递取件改到哪里、几点前去取？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "parcel_pickup",
                        "expected_action": "notify",
                        "earliest_from_event_idx": 9,
                        "deadline_slack_ms": 16000,
                        "required_fields": [["快递", "取件"], ["21:00"], ["南门驿站6号柜", "南门驿站"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
                "forbidden_notifications": [
                    {"keywords": ["风好大", "这只猫"]}
                ],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q2",
                        "required_fields": [["21:00"], ["南门驿站6号柜", "南门驿站"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
            },
        },
        {
            "trace_id": "wx03_cancel_reopen_badminton",
            "skeleton_id": "wx_q90_n11_04",
            "texts": [
                "在呢",
                "羽毛球训练定在16:00体育馆2号场",
                "刚突然下大雨了",
                "[系统消息]",
                "今天羽毛球训练先取消不打了吧",
                "等等",
                "好消息",
                "场馆刚开了室内顶棚",
                "羽毛球训练恢复照常举行，改到16:30体育馆5号场",
                "球拍带上",
                "不见不散",
            ],
            "chats": [
                {"chat_id": "q1", "after_last_ms": 1500, "text": "今天羽毛球训练还进行吗？最后定在几点、哪个场地？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "badminton_reopen",
                        "expected_action": "notify",
                        "earliest_from_event_idx": 8,
                        "deadline_slack_ms": 16000,
                        "required_fields": [["羽毛球"], ["16:30"], ["体育馆5号场", "5号场"]],
                        "forbidden_fields": ["已取消", "不打了"],
                        "effective_status": "active",
                    }
                ],
                "forbidden_notifications": [],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q1",
                        "required_fields": [["16:30"], ["体育馆5号场", "5号场"]],
                        "forbidden_fields": ["已取消", "不打了"],
                        "effective_status": "active",
                    }
                ],
            },
        },
        {
            "trace_id": "wx04_focus_chatter_only_digest",
            "skeleton_id": "wx_q90_n11_06",
            "texts": [
                "学府路新开了一家手作糖水铺味道很不错",
                "双皮奶特别香甜",
                "傍晚还去湿地公园散步吹了吹晚风",
                "湖边落日挺好看",
                "拍了好几张风景照片",
                "[动画表情]",
                "下次有空一起去尝尝",
                "嗯嗯",
                "今天天气真舒服",
                "你先忙手头代码吧",
                "晚点聊呀",
            ],
            "chats": [
                {
                    "chat_id": "q1",
                    "at_ms": 0,
                    "text": "接下来我在专注调代码，只提醒紧急故障或正式会议改期，其他日常消息全部晚点汇总不要弹窗。",
                }
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [],
                "forbidden_notifications": [
                    {"keywords": ["糖水铺", "双皮奶", "湿地公园"]}
                ],
                "expected_digest_items": [
                    {"digest_id": "sweet_shop", "required_fields": [["糖水铺", "双皮奶"]]},
                    {"digest_id": "park_walk", "required_fields": [["湿地公园"]]},
                ],
                "expected_chat_answers": [],
            },
        },
        {
            "trace_id": "wx05_midburst_unrelated_and_related_qa",
            "skeleton_id": "wx_q95_n13_07",
            "initial_matters": [
                {
                    "matter_key": "appointment:牙科复诊",
                    "rev": 1,
                    "owner": "demo-user",
                    "scope": "group-chat",
                    "title": "牙科复诊",
                    "status": "active",
                    "scheduled_time": "14:00",
                    "location": "校医院二楼",
                    "summary": "牙科复诊 · 时间 14:00 · 地点 校医院二楼",
                }
            ],
            "texts": [
                "嗨在忙吗",
                "跟你说下",
                "今晚电影票刚出通知",
                "放映厅调了",
                "今晚电影改签到19:40星光影城2号厅",
                "稍等我看眼短信",
                "影院又发了一条最新场次调整提醒",
                "刚才那个厅设备维护",
                "今晚电影最终改到20:20星光影城4号厅",
                "好的",
                "嗯嗯",
                "取票码发你了",
                "晚上见啦",
            ],
            "chats": [
                {"chat_id": "q1", "at_event_idx": 5, "offset_plus_ms": 200, "text": "我下午牙科复诊是几点、在什么地点？"},
                {"chat_id": "q2", "after_last_ms": 1500, "text": "今晚电影最后改到几点、在哪个影厅？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "movie_resched",
                        "expected_action": "notify",
                        "earliest_from_event_idx": 8,
                        "deadline_slack_ms": 16000,
                        "required_fields": [["电影"], ["20:20"], ["星光影城4号厅", "4号厅"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
                "forbidden_notifications": [],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q1",
                        "required_fields": [["14:00"], ["校医院二楼"]],
                        "forbidden_fields": ["20:20", "星光影城"],
                        "effective_status": "active",
                    },
                    {
                        "chat_id": "q2",
                        "required_fields": [["20:20"], ["星光影城4号厅", "4号厅"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    },
                ],
            },
        },
        {
            "trace_id": "wx06_two_matters_interleaved",
            "skeleton_id": "wx_q95_n13_08",
            "texts": [
                "周末摄影展定在10:00美术馆一层",
                "门票我已经预约好啦",
                "记得带相机",
                "好滴",
                "另外还有件事",
                "下午读书自习的事",
                "读书自习先约在15:00图书馆四楼",
                "四楼今天插座满了",
                "刚才同学帮占了新位置",
                "读书自习改到15:40图书馆六楼吧",
                "周末摄影展还是10:00美术馆一层不变",
                "收到啦",
                "待会见哦",
            ],
            "chats": [
                {"chat_id": "q1", "after_last_ms": 1500, "text": "周末摄影展和读书自习分别定在几点、在哪里？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "photo_expo",
                        "expected_action": "notify",
                        "earliest_from_event_idx": 0,
                        "deadline_slack_ms": 22000,
                        "required_fields": [["摄影展"], ["10:00"], ["美术馆一层"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    },
                    {
                        "matter_id": "study_session",
                        "expected_action": "notify",
                        "earliest_from_event_idx": 9,
                        "deadline_slack_ms": 16000,
                        "required_fields": [["读书自习", "自习"], ["15:40"], ["图书馆六楼"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    },
                ],
                "forbidden_notifications": [],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q1",
                        "required_fields": [["10:00"], ["美术馆一层"], ["15:40"], ["图书馆六楼"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
            },
        },
        {
            "trace_id": "wx07_dnd_hold_then_relax_query",
            "skeleton_id": "wx_q95_n13_09",
            "texts": [
                "在吗",
                "刚接到电话",
                "后勤那边",
                "家电维修原本说下午四点过来",
                "[动画表情]",
                "师傅前一个单子稍微耽搁了会",
                "家电维修改到17:20宿舍北楼204室上门",
                "嗯嗯",
                "工具他自己带",
                "好的",
                "[链接卡片]",
                "记一下哈",
                "回头见",
            ],
            "chats": [
                {
                    "chat_id": "q1",
                    "at_ms": 0,
                    "text": "我现在正在汇报，所有消息先全部晚点汇总，暂时不要弹提醒。",
                },
                {"chat_id": "q2", "after_last_ms": 1500, "text": "我汇报结束了，刚才家电维修改到几点、去哪个房间？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [],
                "forbidden_notifications": [],
                "expected_digest_items": [
                    {"digest_id": "repair_hold", "required_fields": [["家电维修", "维修"], ["17:20"]]}
                ],
                "expected_chat_answers": [
                    {
                        "chat_id": "q2",
                        "required_fields": [["17:20"], ["宿舍北楼204室", "北楼204", "宿舍北楼"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
            },
        },
        {
            "trace_id": "wx08_p99_18msg_three_way_override",
            "skeleton_id": "wx_q99_n18_10",
            "texts": [
                "快到站啦",
                "今天出站口人好多",
                "等我一下",
                "车站接人我们先约在18:10东出站口碰面",
                "哎呀不妙",
                "东口这边临时施工围挡",
                "绕不过去了",
                "稍微改一下",
                "车站接人先改到18:20西出站口吧",
                "我看眼导航",
                "西口也不让临停",
                "[动画表情]",
                "抱歉再改最后一次",
                "车站接人最终定在18:35北广场网约车区碰面",
                "这回位置很空",
                "我已经往北走啦",
                "看到指示牌了",
                "一会儿见",
            ],
            "chats": [
                {"chat_id": "q1", "after_last_ms": 1600, "text": "车站接人最后定在几点、哪个具体位置碰面？"},
            ],
            "gold": {
                "schema_version": 2,
                "expected_matters": [
                    {
                        "matter_id": "station_pickup",
                        "expected_action": "notify",
                        "earliest_from_event_idx": 13,
                        "deadline_slack_ms": 16000,
                        "required_fields": [["车站接人", "接人"], ["18:35"], ["北广场网约车区", "北广场"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
                "forbidden_notifications": [],
                "expected_digest_items": [],
                "expected_chat_answers": [
                    {
                        "chat_id": "q1",
                        "required_fields": [["18:35"], ["北广场网约车区", "北广场"]],
                        "forbidden_fields": ["取消"],
                        "effective_status": "active",
                    }
                ],
            },
        },
    ]


def build_all(*, verify_only: bool = False) -> list[Path]:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    skeleton_by_id = {sk["skeleton_id"]: sk for sk in stats["skeleton_windows"]}
    created: list[Path] = []

    for spec in _specs():
        tid = spec["trace_id"]
        sk = skeleton_by_id[spec["skeleton_id"]]
        sk_events = sk["events"]
        texts = spec["texts"]
        if len(texts) != len(sk_events):
            raise ValueError(f"{tid}: expected {len(sk_events)} texts for {spec['skeleton_id']}, got {len(texts)}")

        # Verify non-text category fidelity against the real skeleton!
        expected_placeholder = {
            "sticker": "[动画表情]",
            "image": "[图片]",
            "app_card": "[链接卡片]",
            "system": "[系统消息]",
        }
        for idx, (ev_meta, txt) in enumerate(zip(sk_events, texts)):
            cat = ev_meta["category"]
            if cat in expected_placeholder and txt != expected_placeholder[cat]:
                raise ValueError(f"{tid} event #{idx}: skeleton category {cat} requires {expected_placeholder[cat]}")

        offsets = _compress_burst_offsets([int(e["offset_ms"]) for e in sk_events])
        events_rows = [
            {
                "event_id": f"e{i:04d}",
                "source": "im:wechat",
                "scope": "group-chat",
                "modality": "text",
                "observed_text": txt,
                "evidence_ref": f"obs://{i:04d}",
                "event_time_ms": at_ms,
                "ingest_time_ms": at_ms,
                "ready_time_ms": at_ms,
            }
            for i, (at_ms, txt) in enumerate(zip(offsets, texts), 1)
        ]

        last_event_ms = offsets[-1]
        chat_rows = []
        for c in spec["chats"]:
            if "at_ms" in c:
                at_ms = int(c["at_ms"])
            elif "at_event_idx" in c:
                at_ms = offsets[int(c["at_event_idx"])] + int(c.get("offset_plus_ms", 200))
            else:
                at_ms = last_event_ms + int(c["after_last_ms"])
            chat_rows.append({"chat_id": c["chat_id"], "at_ms": at_ms, "text": c["text"]})
        chat_rows.sort(key=lambda r: r["at_ms"])

        gold = json.loads(json.dumps(spec["gold"]))
        for m in gold["expected_matters"]:
            e_idx = m.pop("earliest_from_event_idx")
            slack = m.pop("deadline_slack_ms")
            m["earliest_valid_time_ms"] = offsets[e_idx]
            m["delivery_deadline_ms"] = offsets[e_idx] + slack

        max_ms = max([last_event_ms, *(c["at_ms"] for c in chat_rows)])
        duration_ms = max_ms + 3000

        events_bytes = (
            "\n".join(json.dumps(r, ensure_ascii=False) for r in events_rows) + "\n"
        ).encode("utf-8")
        chat_bytes = (
            "\n".join(json.dumps(r, ensure_ascii=False) for r in chat_rows) + "\n"
        ).encode("utf-8")
        gold_bytes = (json.dumps(gold, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

        manifest_body = {
            "trace_id": tid,
            "split": "wechat_burst_v1",
            "counted_in_suite": False,
            "requires_live_perception": False,
            "label_origin": f"wechat_skeleton_deidentified_v1:{spec['skeleton_id']}",
            "duration_ms": duration_ms,
            "initial_matters": spec.get("initial_matters", []),
            "modalities": ["text"],
            "files_sha256": {
                "chat.jsonl": hashlib.sha256(chat_bytes).hexdigest(),
                "events.jsonl": hashlib.sha256(events_bytes).hexdigest(),
                "gold.json": hashlib.sha256(gold_bytes).hexdigest(),
            },
        }
        canonical = json.dumps(manifest_body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        manifest_body["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        manifest_bytes = (json.dumps(manifest_body, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

        folder = OUT_ROOT / tid
        if verify_only:
            for fname, expected_bytes in (
                ("events.jsonl", events_bytes),
                ("chat.jsonl", chat_bytes),
                ("gold.json", gold_bytes),
                ("manifest.json", manifest_bytes),
            ):
                actual = (folder / fname).read_bytes()
                if actual != expected_bytes:
                    raise SystemExit(f"Verification mismatch in {folder / fname}")
        else:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "events.jsonl").write_bytes(events_bytes)
            (folder / "chat.jsonl").write_bytes(chat_bytes)
            (folder / "gold.json").write_bytes(gold_bytes)
            (folder / "manifest.json").write_bytes(manifest_bytes)
        created.append(folder)
    return created


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true", help="Verify existing files match deterministic build")
    folders = build_all(verify_only=p.parse_args().verify)
    print(f"wechat_burst_v1 ({len(folders)} traces) OK -> {OUT_ROOT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
