"""Unit and privacy-boundary tests for WeChat burst skeleton extraction & numeric-only pilot replay."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from pa.wechat_pilot import (
    extract_anonymized_burst_stats,
    normalize_wechat_payload,
    prepare_private_wechat_streams,
    replay_private_wechat_numeric,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_wechat_export() -> dict:
    """100% synthetic fixture containing fake tokens to assert zero text leakage."""
    secret_phrase = "SECRET_PRIVATE_CHAT_TOKEN_99281"
    secret_wxid = "wxid_fake_secret_user_001"
    msgs = [
        # Window 1 (4 incoming messages: sticker + rapid burst + outgoing reply)
        {"local_id": 1, "type": 1, "type_name": "文本", "create_time": 1_700_000_100,
         "sender_wxid": secret_wxid, "is_sender": 0, "text": f"在吗 {secret_phrase}"},
        {"local_id": 2, "type": 47, "type_name": "动画表情", "create_time": 1_700_000_102,
         "sender_wxid": secret_wxid, "is_sender": 0, "text": "[动画表情]"},
        {"local_id": 3, "type": 1, "type_name": "文本", "create_time": 1_700_000_105,
         "sender_wxid": secret_wxid, "is_sender": 0, "text": "今晚19:30一起去食堂吃饭吧"},
        {"local_id": 4, "type": 49, "type_name": "应用消息", "create_time": 1_700_000_109,
         "sender_wxid": secret_wxid, "is_sender": 0,
         "text": "<?xml version='1.0'?><msg><appmsg><title>菜单分享</title></appmsg></msg>"},
        {"local_id": 5, "type": 1, "type_name": "文本", "create_time": 1_700_000_120,
         "sender_wxid": "wxid_self", "is_sender": 1, "text": "好呀"},
        # Window 2 (2 incoming messages)
        {"local_id": 6, "type": 3, "type_name": "图片", "create_time": 1_700_000_700,
         "sender_wxid": secret_wxid, "is_sender": 0, "text": "[图片]"},
        {"local_id": 7, "type": 34, "type_name": "语音", "create_time": 1_700_000_703,
         "sender_wxid": secret_wxid, "is_sender": 0, "text": "[语音]"},
    ]
    return {"metadata": {"name": "SECRET_SESSION_NAME"}, "messages": msgs, "count": len(msgs)}


def test_normalize_wechat_xml_does_not_bloat_baseline():
    xml_msg = {
        "type": 49,
        "type_name": "应用消息",
        "text": "<msg><appmsg><title>聚餐地点更新</title><url>https://example.com/" + "x" * 500 + "</url></appmsg></msg>",
    }
    assert normalize_wechat_payload(xml_msg) == "聚餐地点更新"
    emoji_xml = {"type": 47, "type_name": "动画表情", "text": "<msg><emoji md5='abc' cdnurl='http://cdn'/></msg>"}
    assert normalize_wechat_payload(emoji_xml) == "[动画表情]"


def test_usage1_burst_stats_contain_zero_private_text_or_ids(tmp_path: Path):
    src = tmp_path / "export.json"
    src.write_text(json.dumps(_synthetic_wechat_export(), ensure_ascii=False), encoding="utf-8")

    stats = extract_anonymized_burst_stats(src, skeleton_quantiles=(50, 99), skeletons_per_quantile=1)
    serialized = json.dumps(stats, ensure_ascii=False)

    assert "SECRET_PRIVATE_CHAT_TOKEN_99281" not in serialized
    assert "wxid_fake_secret_user_001" not in serialized
    assert "SECRET_SESSION_NAME" not in serialized
    assert "1700000100" not in serialized
    assert stats["total_messages"] == 7
    assert stats["incoming_messages"] == 6
    assert stats["outgoing_messages"] == 1
    assert stats["incoming_inter_arrival"]["within_3s_count"] >= 2
    assert len(stats["skeleton_windows"]) == 2
    for sk in stats["skeleton_windows"]:
        for ev in sk["events"]:
            assert set(ev.keys()) == {"offset_ms", "category", "char_len"}


def test_private_streams_reject_git_directory(tmp_path: Path):
    src = tmp_path / "export.json"
    src.write_text(json.dumps(_synthetic_wechat_export(), ensure_ascii=False), encoding="utf-8")
    inside_repo = REPO_ROOT / "runs" / "should_never_create"
    with pytest.raises(ValueError, match="outside Git repositories"):
        prepare_private_wechat_streams(src, inside_repo)


def test_usage2_numeric_replay_strips_all_text_and_runs_unscored(tmp_path: Path):
    src = tmp_path / "export.json"
    src.write_text(json.dumps(_synthetic_wechat_export(), ensure_ascii=False), encoding="utf-8")
    private_streams = tmp_path / "private_streams"
    numeric_out = tmp_path / "numeric_out"

    meta = prepare_private_wechat_streams(src, private_streams, quantiles=(50, 99), n_per_quantile=1)
    assert meta["window_count"] == 2

    summary = asyncio.run(
        replay_private_wechat_numeric(
            private_streams,
            numeric_out,
            variants=("B0", "A-v23-m3"),
            runtime_engine="python",
            backend_kind="mock",
            model_id="mock-qwen3.5-9b",
            speedup=100.0,
            git_commit="testcommit",
        )
    )
    assert summary["variants"]["A-v23-m3"]["quality_status"] == "UNSCORED"
    assert summary["variants"]["A-v23-m3"]["total_tokens"] < summary["variants"]["B0"]["total_tokens"]

    # Guarantee zero private text in ALL numeric output artifacts.
    for artifact in numeric_out.iterdir():
        text = artifact.read_text(encoding="utf-8")
        assert "SECRET_PRIVATE_CHAT_TOKEN_99281" not in text
        assert "今晚19:30" not in text
        assert "wxid_fake" not in text


def test_usage3_public_wechat_burst_v1_deterministic_and_replayable():
    import subprocess
    import sys
    from pa.replay import run_replay

    subprocess.run([sys.executable, str(REPO_ROOT / "scripts/build_wechat_burst_v1.py"), "--verify"], check=True)
    suite_dir = REPO_ROOT / "benchmarks/streambench/wechat_burst_v1"
    manifests = sorted(suite_dir.glob("*/manifest.json"))
    assert len(manifests) == 8

    # Ensure zero benchmark-leaked entities or personal identifiers in public WX01..WX08 traces.
    forbidden = ("CA1502", "B12", "C05", "PR #412", "302会议室", "顺丰冷链", "OmniDesk", "3090", "wxid")
    for mf in manifests:
        for fn in ("manifest.json", "events.jsonl", "chat.jsonl", "gold.json"):
            content = (mf.parent / fn).read_text(encoding="utf-8")
            for bad in forbidden:
                assert bad not in content, f"Forbidden token {bad} found in {mf.parent.name}/{fn}"

    # Verify offline end-to-end replay & evaluation on a representative trace.
    rep = asyncio.run(
        run_replay(
            suite_dir / "wx03_cancel_reopen_badminton",
            "matter",
            backend_kind="mock",
            speedup=100.0,
            enable_policy_prerouting=True,
            enable_urgent_short_path=True,
        )
    )
    assert rep.total_signals == 11
    assert rep.critical_recall is not None


def test_colloquial_im_time_glued_location_and_clause_final_policy():
    from pa.policy import parse_policy_instruction
    from pa.reducer import extract_location

    assert extract_location("日程改到19:15学苑餐厅") == "学苑餐厅"
    assert extract_location("训练恢复，改到16:30体育馆5号场") == "体育馆5号场"
    assert extract_location("展览定在10:00美术馆一层") == "美术馆一层"
    assert extract_location("自习改到15:40图书馆六楼吧") == "图书馆六楼"
    assert extract_location("最终定在18:35北广场网约车区碰面") == "北广场网约车区"

    rule = parse_policy_instruction("我在忙，日常闲聊晚点汇总，只有取件或日程变动马上提醒我。", 2, 0)
    assert "取件" in rule.focus_keywords and "日程" in rule.focus_keywords


def test_multichannel_group_zip_zero_cjk_and_public_wg01_wg06(tmp_path: Path):
    import io
    import subprocess
    import sys
    import zipfile
    from PIL import Image
    from pa.wechat_group_pilot import (
        extract_multichannel_wechat_stats,
        prepare_private_group_multimodal_streams,
    )

    p1v1 = tmp_path / "p1v1.json"
    p1v1.write_text(json.dumps(_synthetic_wechat_export(), ensure_ascii=False), encoding="utf-8")

    # Build a synthetic WeChat batch export zip with JS chunk + real PNG image + fake private group name
    gzip = tmp_path / "batch.zip"
    img_buf = io.BytesIO()
    Image.new("RGB", (120, 80), color=(255, 255, 255)).save(img_buf, format="PNG")
    group_msgs = [
        {"local_id": 1, "type": 1, "type_name": "文本", "create_time": 1_700_010_000,
         "sender_wxid": "wxid_prof_secret", "is_sender": 0, "text": "@所有人 秘密实验室通知"},
        {"local_id": 2, "type": 3, "type_name": "图片", "create_time": 1_700_010_003,
         "sender_wxid": "wxid_prof_secret", "is_sender": 0, "text": "[图片]",
         "resources": [{"kind": "image", "path": "media/img1.png", "role": "main"}]},
        {"local_id": 3, "type": 1, "type_name": "文本", "create_time": 1_700_010_005,
         "sender_wxid": "wxid_stu_a", "is_sender": 0, "text": "收到"},
        {"local_id": 4, "type": 1, "type_name": "文本", "create_time": 1_700_010_007,
         "sender_wxid": "wxid_stu_b", "is_sender": 0, "text": "收到，谢谢老师"},
        {"local_id": 5, "type": 1, "type_name": "文本", "create_time": 1_700_010_009,
         "sender_wxid": "wxid_stu_c", "is_sender": 0, "text": "+1"},
    ]
    with zipfile.ZipFile(gzip, "w") as zf:
        sdir = "export_root/SECRET_LAB_GROUP_999"
        zf.writestr(f"{sdir}/data/c000001.js", "window.msgs=" + json.dumps(group_msgs, ensure_ascii=False))
        zf.writestr(f"{sdir}/media/img1.png", img_buf.getvalue())

    stats = extract_multichannel_wechat_stats(p1v1, gzip)
    raw = json.dumps(stats, ensure_ascii=False)
    assert "SECRET_LAB_GROUP_999" not in raw
    assert "wxid_prof_secret" not in raw
    assert "秘密实验室" not in raw
    assert stats["channels"]["research_lab"]["short_ack_count"] == 3
    assert stats["channels"]["research_lab"]["at_mention_count"] == 1

    priv_dir = tmp_path / "priv_group"
    staged = prepare_private_group_multimodal_streams(gzip, priv_dir, windows_per_archetype=1)
    assert staged["window_count"] == 1 and staged["total_live_images"] == 1

    # Verify public WG01..WG06 SHA-256 seals & zero forbidden tokens.
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts/build_wechat_group_v1.py"), "--verify"], check=True)
    wg_manifests = sorted((REPO_ROOT / "benchmarks/streambench/wechat_group_v1").glob("*/manifest.json"))
    assert len(wg_manifests) == 6


def test_multispeaker_group_prefix_and_multiline_card_converge_to_single_matter():
    from pa.reducer import MatterReducer
    from pa.schema import Modality, SignalEnvelope

    r = MatterReducer()
    d1 = r.apply(SignalEnvelope(
        event_id="e1", source="im:grp", scope="grp", modality=Modality.TEXT,
        observed_text="S2 · 下午架构方案评审先暂定在13:30南楼101吧",
        event_time_ms=100, ingest_time_ms=100, ready_time_ms=100,
    ))
    d2 = r.apply(SignalEnvelope(
        event_id="e2", source="im:grp", scope="grp", modality=Modality.TEXT,
        observed_text="S3 · 101房间有冲突，架构方案评审改到14:00南楼105",
        event_time_ms=200, ingest_time_ms=200, ready_time_ms=200,
    ))
    d3 = r.apply(SignalEnvelope(
        event_id="e3", source="im:grp", scope="grp", modality=Modality.IMAGE,
        observed_text="技术负责人通知 | 架构方案评审时间改到 14:30 | 地点：南楼 108",
        event_time_ms=300, ingest_time_ms=300, ready_time_ms=300,
    ))
    assert d1.matter_key == d2.matter_key == d3.matter_key
    assert d3.rev == 3
    state = r.matters[d3.matter_key]
    assert state.title == "架构方案评审"
    assert state.scheduled_time == "14:30"
    assert state.location == "南楼108"

    d4 = r.apply(SignalEnvelope(
        event_id="e4", source="im:ta", scope="ta", modality=Modality.TEXT,
        observed_text="S1 · 本周数据结构课程答疑定在15:00教学楼三层教室",
        event_time_ms=400, ingest_time_ms=400, ready_time_ms=400,
    ))
    assert r.matters[d4.matter_key].title == "数据结构课程答疑"


def test_group_raw_unclipped_multispeaker_and_parametric96_plan(tmp_path: Path):
    import io
    import subprocess
    import sys
    import zipfile
    from PIL import Image
    from pa.wechat_group_pilot import prepare_private_group_multimodal_streams

    gzip = tmp_path / "batch_ms.zip"
    img_buf = io.BytesIO()
    Image.new("RGB", (100, 60), color=(240, 240, 240)).save(img_buf, format="PNG")
    # Window 1 (bin 0): multimodal with 1 image; Window 2 (bin 1): 4 msgs across 3 speakers with 25s raw gap
    msgs = [
        {"local_id": 1, "type": 3, "type_name": "图片", "create_time": 1_700_000_001,
         "sender_wxid": "u1", "is_sender": 0, "text": "[图片]",
         "resources": [{"kind": "image", "path": "media/a.png", "role": "main"}]},
        {"local_id": 2, "type": 1, "type_name": "文本", "create_time": 1_700_000_010,
         "sender_wxid": "u2", "is_sender": 0, "text": "收到"},
        {"local_id": 3, "type": 1, "type_name": "文本", "create_time": 1_700_000_020,
         "sender_wxid": "u3", "is_sender": 0, "text": "+1"},
        {"local_id": 4, "type": 1, "type_name": "文本", "create_time": 1_700_000_025,
         "sender_wxid": "u1", "is_sender": 0, "text": "好的"},
        # Bin 1 (300s later): 3 distinct speakers, raw 30s gap preserved
        {"local_id": 5, "type": 1, "type_name": "文本", "create_time": 1_700_000_305,
         "sender_wxid": "u1", "is_sender": 0, "text": "第一句"},
        {"local_id": 6, "type": 1, "type_name": "文本", "create_time": 1_700_000_335,
         "sender_wxid": "u2", "is_sender": 0, "text": "第二句间隔30秒"},
        {"local_id": 7, "type": 1, "type_name": "文本", "create_time": 1_700_000_340,
         "sender_wxid": "u3", "is_sender": 0, "text": "第三个人发言"},
        {"local_id": 8, "type": 1, "type_name": "文本", "create_time": 1_700_000_345,
         "sender_wxid": "u1", "is_sender": 0, "text": "第四句"},
    ]
    with zipfile.ZipFile(gzip, "w") as zf:
        sdir = "root/LAB_GROUP"
        zf.writestr(f"{sdir}/data/c000001.js", "window.msgs=" + json.dumps(msgs, ensure_ascii=False))
        zf.writestr(f"{sdir}/media/a.png", img_buf.getvalue())

    out = tmp_path / "priv_out"
    meta = prepare_private_group_multimodal_streams(
        gzip, out, windows_per_archetype=1, multi_speaker_windows_per_archetype=1, preserve_raw_gaps=True,
    )
    assert meta["timing_mode"] == "raw_unclipped"
    assert meta["window_count"] == 2
    assert meta["multi_speaker_ge3_windows"] == 2
    # Check raw 30s (30,000 ms) gap was NOT clipped to 1800ms
    ms_win = [w for w in meta["windows"] if w["window_kind"] == "multi_speaker_discussion"][0]
    ev_rows = [json.loads(ln) for ln in (out / "streams" / ms_win["trace_id"] / "events.jsonl").read_text().splitlines()]
    assert ev_rows[1]["ready_time_ms"] - ev_rows[0]["ready_time_ms"] == 30_000

    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/run_v23_experiments.py"),
         "--batch", "batch7_parametric96", "--variants", "B0", "A-v23-m3", "--dry-run"],
        capture_output=True, text=True, check=True,
    )
    plan = json.loads(res.stdout)
    assert plan["total_planned_runs"] == 192





