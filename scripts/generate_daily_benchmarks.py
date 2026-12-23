#!/usr/bin/env python3
"""
Generate six development scenarios and upgrade the original golden regression fixture:
- Real high-DPI desktop UI screenshots (.png) rendered via Pillow + macOS Chinese/Monospace fonts
- Real playable Mandarin spoken audio (.wav, 16kHz mono PCM) synthesized via multi-speaker voices + ffmpeg phone acoustics
- Office IM / Email / Bot streams (.jsonl) with NO ground-truth text leaked into image/audio events
- Strictly isolated gold evaluation specs (gold.json)
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACES_ROOT = REPO_ROOT / "benchmarks" / "traces"

CN_FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
]
MONO_FONT_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
]


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 1. Three Realistic macOS Window Screenshot Renderers (.png)
# ---------------------------------------------------------------------------


def render_feishu_schedule_card(
    out_path: Path,
    badge: str,
    title: str,
    time_line: str,
    room_line: str,
    footer_line: str,
) -> None:
    """Render a realistic Feishu/Lark schedule update notification card."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (920, 420), (238, 242, 248))
    draw = ImageDraw.Draw(img)

    # Card container + blue Feishu header bar
    draw.rounded_rectangle((36, 28, 884, 392), radius=18, fill=(255, 255, 255), outline=(206, 214, 226), width=2)
    draw.rounded_rectangle((36, 28, 884, 86), radius=18, fill=(20, 86, 240))
    draw.rectangle((36, 66, 884, 86), fill=(20, 86, 240))

    f_badge = load_font(CN_FONT_CANDIDATES, 24)
    f_title = load_font(CN_FONT_CANDIDATES, 36)
    f_body = load_font(CN_FONT_CANDIDATES, 30)
    f_foot = load_font(CN_FONT_CANDIDATES, 22)

    draw.text((64, 43), badge, fill=(255, 255, 255), font=f_badge)
    draw.text((64, 115), title, fill=(23, 26, 29), font=f_title)

    # Highlighted schedule box
    draw.rounded_rectangle((64, 178, 856, 316), radius=12, fill=(245, 248, 255), outline=(194, 212, 255), width=2)
    draw.text((86, 198), time_line, fill=(18, 54, 158), font=f_body)
    draw.text((86, 254), room_line, fill=(31, 35, 41), font=f_body)
    draw.text((64, 340), footer_line, fill=(100, 106, 115), font=f_foot)

    img.save(out_path, format="PNG")


def render_mac_calendar_card(
    out_path: Path,
    window_title: str,
    event_title: str,
    time_line: str,
    meeting_id_line: str,
    note_line: str,
    cursor_pos: tuple[int, int] | None = None,
) -> None:
    """Render a macOS Calendar event inspector window (with optional cursor movement noise)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (920, 420), (246, 246, 248))
    draw = ImageDraw.Draw(img)

    # macOS window frame + titlebar
    draw.rounded_rectangle((24, 20, 896, 400), radius=14, fill=(255, 255, 255), outline=(210, 210, 215), width=2)
    draw.rounded_rectangle((24, 20, 896, 68), radius=14, fill=(236, 236, 240))
    draw.rectangle((24, 52, 896, 68), fill=(236, 236, 240))

    # Traffic lights
    for cx, col in [(52, (255, 95, 86)), (76, (255, 189, 46)), (100, (39, 201, 63))]:
        draw.ellipse((cx - 7, 37, cx + 7, 51), fill=col)

    f_bar = load_font(CN_FONT_CANDIDATES, 20)
    f_title = load_font(CN_FONT_CANDIDATES, 34)
    f_row = load_font(CN_FONT_CANDIDATES, 29)
    f_note = load_font(CN_FONT_CANDIDATES, 23)

    draw.text((360, 32), window_title, fill=(60, 60, 67), font=f_bar)

    # Left accent bar
    draw.rounded_rectangle((56, 98, 68, 362), radius=6, fill=(255, 149, 0))
    draw.text((92, 102), event_title, fill=(28, 28, 30), font=f_title)
    draw.text((92, 174), time_line, fill=(0, 113, 227), font=f_row)
    draw.text((92, 232), meeting_id_line, fill=(28, 28, 30), font=f_row)
    draw.text((92, 302), note_line, fill=(110, 110, 115), font=f_note)

    if cursor_pos is not None:
        x, y = cursor_pos
        poly = [(x, y), (x, y + 26), (x + 7, y + 20), (x + 13, y + 31), (x + 17, y + 29), (x + 11, y + 18), (x + 19, y + 18)]
        draw.polygon(poly, fill=(20, 20, 20), outline=(255, 255, 255))

    img.save(out_path, format="PNG")


def render_dark_terminal_window(
    out_path: Path,
    title: str,
    lines: list[tuple[str, tuple[int, int, int]]],
) -> None:
    """Render a dark macOS SSH Terminal monitoring window (e.g. demo@gpu-node1.lab.local RTX 3090)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (980, 440), (18, 22, 31))
    draw = ImageDraw.Draw(img)

    # Titlebar
    draw.rectangle((0, 0, 980, 46), fill=(36, 41, 54))
    for cx, col in [(26, (255, 95, 86)), (50, (255, 189, 46)), (74, (39, 201, 63))]:
        draw.ellipse((cx - 7, 16, cx + 7, 30), fill=col)

    f_bar = load_font(CN_FONT_CANDIDATES, 19)
    # Use Chinese-capable font so mixed Chinese + ASCII terminal alerts render cleanly without missing glyphs
    f_term = load_font(CN_FONT_CANDIDATES, 26)

    draw.text((290, 11), title, fill=(195, 203, 217), font=f_bar)

    y = 74
    for text, color in lines:
        draw.text((34, y), text, fill=color, font=f_term)
        y += 48

    img.save(out_path, format="PNG")


# ---------------------------------------------------------------------------
# 2. Multi-Speaker Mandarin Audio Generator (.wav, 16kHz mono PCM)
# ---------------------------------------------------------------------------


def synthesize_phone_voice_wav(
    out_path: Path,
    text: str,
    voice: str = "Tingting",
    rate: int = 172,
) -> str:
    """Synthesize natural spoken Chinese via macOS `say` + `ffmpeg` 16kHz wideband mobile-mic filtering."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    say_bin = shutil.which("say")
    ffmpeg_bin = shutil.which("ffmpeg")
    with tempfile.TemporaryDirectory(dir=out_path.parent) as td:
        raw = Path(td) / "raw.aiff"
        engine = "say"
        if say_bin and ffmpeg_bin:
            subprocess.run([say_bin, "-v", voice, "-r", str(rate), "-o", str(raw), text], check=False)
        # Some sandboxed installations report success but emit only an AIFF header.
        if not raw.exists() or raw.stat().st_size <= 4096:
            # Unfiltered 16 kHz Mandarin synthesis masters, keyed by exact script.
            engine = "Tingting-offline"
            raw = TRACES_ROOT.parent / "speech" / (hashlib.sha256(text.encode()).hexdigest()[:16] + ".wav")
            if not raw.exists():
                if out_path.is_relative_to(TRACES_ROOT) and out_path.exists():
                    with wave.open(str(out_path)) as wav:
                        if wav.getnframes() > 8000:
                            return "existing"
                raise RuntimeError(f"No speech generated for {out_path}")
            if not ffmpeg_bin:
                shutil.copyfile(raw, out_path)
                return engine
        # Convert to 16kHz 16-bit mono WAV with clean VoLTE/WeChat wideband voice profile (120Hz..7200Hz)
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw),
                "-af",
                "highpass=f=120,lowpass=f=7200,apad=pad_dur=0.18",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(out_path),
            ],
            check=True,
        )
        return engine


def write_ambient_silence_wav(out_path: Path, duration_s: float = 1.2) -> None:
    """Generate a near-silent microphone ambient floor clip (RMS < 15) to test VAD silence skipping."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    n_samples = int(16000 * duration_s)
    samples = [rng.randint(-8, 8) for _ in range(n_samples)]
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))


def matter(
    mid: str, sources: list[dict], fields: list[list[str]], forbidden: tuple[str, ...] = (),
    *, status: str = "active", merge: str = "", action: str = "notify", **state: str,
) -> dict:
    ready = min(e["ready_time_ms"] for e in sources)
    polarity = {"failed": "failure", "alert": "failure", "cancelled": "negative", "passed": "success"}
    return {
        "matter_id": mid, "expected_action": action,
        "required_fields": fields, "forbidden_fields": list(forbidden),
        "effective_status": status, "polarity": polarity.get(status, "affirmative"),
        "earliest_valid_time_ms": ready, "delivery_deadline_ms": ready + 8000,
        "evidence_requirements": [], "expected_evidence_any": list(dict.fromkeys(e["evidence_ref"] for e in sources)),
        "allowed_merge_group": merge, "expected_final_state": {"status": status, **state},
    }


def answer(cid: str, fields: list[list[str]], forbidden: tuple[str, ...] = ()) -> dict:
    return {"chat_id": cid, "required_fields": fields, "forbidden_fields": list(forbidden)}


def digest(did: str, *groups: list[str]) -> dict:
    return {"digest_id": did, "required_fields": list(groups)}


def write_manifest(trace_dir: Path, manifest: dict, events: list[dict]) -> None:
    files = {"events.jsonl", "chat.jsonl", "gold.json"}
    files.update(e["evidence_ref"] for e in events if e["evidence_ref"].startswith("media/"))
    if (trace_dir / "event_labels.json").exists():
        files.add("event_labels.json")
    manifest["files_sha256"] = {
        name: hashlib.sha256((trace_dir / name).read_bytes()).hexdigest() for name in sorted(files)
    }
    # Hash canonical UTF-8 JSON including the payload checksums, excluding the hash itself.
    manifest.pop("sha256", None)
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    manifest["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    (trace_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_trace_files(
    trace_dir: Path,
    manifest: dict,
    events: list[dict],
    chats: list[dict],
    gold: dict,
) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    manifest.setdefault("split", "dev")
    gold["schema_version"] = 2
    gold.setdefault("expected_chat_answers", [])
    gold.setdefault("expected_digest_items", [])
    gold.setdefault("forbidden_notifications", [])
    gold.setdefault("required_notifications", [
        {"id": m["matter_id"], "must_contain_any": [word for group in m["required_fields"] for word in group]}
        for m in gold["expected_matters"] if m["expected_action"] == "notify"
    ])
    for name, rows in (("events", events), ("chat", chats)):
        (trace_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    (trace_dir / "gold.json").write_text(
        json.dumps(gold, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_manifest(trace_dir, manifest, events)


# ---------------------------------------------------------------------------
# 3. Development regression set
# ---------------------------------------------------------------------------


def build_s1_lab_meeting_storm() -> Path:
    """S1: 实验室组会反复改期 + 飞书群 22 条附和刷屏 + 师兄手机语音更正 + 旧截图晚到 + Chat 插问."""
    tdir = TRACES_ROOT / "s1_lab_meeting_storm"
    media = tdir / "media"

    render_feishu_schedule_card(
        media / "feishu_cal_0930.png",
        badge="飞书日程 · 变更通知",
        title="周一组会（智能体课题组）",
        time_line="时间：改至 09:30（原定 10:00）",
        room_line="地点：科研楼 201会议室",
        footer_line="更新人：张师兄 · 刚刚同步自飞书日历",
    )
    # Exact stationary duplicate screenshot (Tier-1 SHA-256 skip)
    shutil.copyfile(media / "feishu_cal_0930.png", media / "feishu_cal_0930_dup.png")

    # Slightly differently cropped delayed old screenshot arriving out-of-order later
    render_feishu_schedule_card(
        media / "feishu_cal_0930_stale.png",
        badge="飞书日程 · 历史快照",
        title="周一组会（智能体课题组）",
        time_line="时间：改至 09:30",
        room_line="地点：科研楼 201会议室",
        footer_line="截图采样于 09:00:01（OCR 队列延迟送达）",
    )

    synthesize_phone_voice_wav(
        media / "senior_voice_revert_1000.wav",
        text="刚才飞书日程点错了，九点半那条通知作废，今天组会还是十点开，地点换到302会议室。",
        voice="Eddy (中文（中国大陆）)",
        rate=172,
    )

    events: list[dict] = [
        {
            "event_id": "cal-001",
            "source": "mac:feishu-calendar-window",
            "modality": "image",
            "scope": "lab-group",
            "subject": "feishu-cal",
            "event_time_ms": 100,
            "ingest_time_ms": 110,
            "ready_time_ms": 160,
            "observed_text": "",
            "evidence_ref": "media/feishu_cal_0930.png",
        },
        {
            "event_id": "cal-002-dup",
            "source": "mac:feishu-calendar-window",
            "modality": "image",
            "scope": "lab-group",
            "subject": "feishu-cal",
            "event_time_ms": 220,
            "ingest_time_ms": 230,
            "ready_time_ms": 235,
            "observed_text": "",
            "evidence_ref": "media/feishu_cal_0930_dup.png",
        },
        {
            "event_id": "im-announce-0930",
            "source": "feishu:bupt-agent-lab",
            "modality": "text",
            "scope": "lab-group",
            "subject": "lab-group",
            "event_time_ms": 300,
            "ingest_time_ms": 305,
            "ready_time_ms": 310,
            "observed_text": "@全体成员 今天周一组会临时改到 09:30，在科研楼 201会议室",
            "evidence_ref": "im://bupt-agent-lab/msg-101",
        },
        {
            "event_id": "voice-senior-revert",
            "source": "ext:iphone-voice-note",
            "modality": "audio",
            "scope": "lab-group",
            "subject": "voice-note",
            "event_time_ms": 430,
            "ingest_time_ms": 450,
            "ready_time_ms": 540,
            "observed_text": "",
            "evidence_ref": "media/senior_voice_revert_1000.wav",
        },
    ]

    acks = ["收到", "收到！", "+1", "好的收到", "收到", "ok", "明白", "收到", "好的", "+1", "收到", "了解"] * 2
    for idx, ack in enumerate(acks[:22], start=1):
        t = 550 + idx * 42
        events.append(
            {
                "event_id": f"im-ack-{idx:02d}",
                "source": "feishu:bupt-agent-lab",
                "modality": "text",
                "scope": "lab-group",
                "subject": "lab-group",
                "event_time_ms": t,
                "ingest_time_ms": t + 4,
                "ready_time_ms": t + 8,
                "observed_text": ack,
                "evidence_ref": f"im://bupt-agent-lab/ack-{idx:02d}",
            }
        )

    # Delayed stale screenshot (event_time=180ms < voice 430ms, arriving at 2100ms)
    events.append(
        {
            "event_id": "cal-003-stale",
            "source": "mac:feishu-calendar-window",
            "modality": "image",
            "scope": "lab-group",
            "subject": "feishu-cal",
            "event_time_ms": 180,
            "ingest_time_ms": 1950,
            "ready_time_ms": 2100,
            "observed_text": "",
            "evidence_ref": "media/feishu_cal_0930_stale.png",
        }
    )

    chats = [
        {"chat_id": "c-s1-1", "at_ms": 1200, "text": "我现在到底几点去哪开组会？", "deadline_ms": 2000},
    ]

    manifest = {
        "trace_id": "s1_lab_meeting_storm",
        "scenario": "S1 实验室组会反复改期 + 飞书群附和风暴 + 师兄语音更正 + 乱序旧截图",
        "modalities": ["image", "text", "audio"],
        "requires_live_perception": True,
        "initial_matters": [
            {
                "matter_key": "meeting:group-weekly",
                "owner": "xli",
                "scope": "lab-group",
                "title": "组会",
                "rev": 1,
                "scheduled_time": "10:00",
                "location": "201会议室",
                "status": "active",
                "summary": "组会 · 时间 10:00 · 地点 201会议室",
                "last_event_time_ms": 0,
            }
        ],
    }
    fields = [["10:00", "十点"], ["302"]]
    old = ("09:30", "九点半", "201")
    gold = {
        "expected_matters": [
            matter("s1-revert-1000-302", [events[3]], fields, old, scheduled_time="10:00", location="302会议室")
        ],
        "expected_chat_answers": [answer("c-s1-1", fields, old)],
        "required_notifications": [
            {
                "id": "s1-revert-1000-302",
                "description": "语音更正后组会恢复为 10:00 且地点更新为 302会议室",
                "must_contain_any": ["10:00", "十点", "302"],
            }
        ],
        "forbidden_notifications": [
            {
                "after_ms": 1900,
                "keywords": ["feishu_cal_0930_stale.png", "调整为 09:30"],
                "reason": "迟到的旧截图不得把已更正的 10:00 回滚成 09:30",
            }
        ],
    }
    write_trace_files(tdir, manifest, events, chats, gold)
    return tdir


def build_s2_server_3090_urgent_preempt() -> Path:
    """S2: 实验室 3090 服务器共享盘 99% + CUDA OOM 紧急插队 vs 群聊拼奶茶/讲座背景流."""
    tdir = TRACES_ROOT / "s2_server_3090_urgent_preempt"
    media = tdir / "media"

    render_dark_terminal_window(
        media / "term_3090_oom.png",
        title="demo@gpu-node1.lab.local — ssh (RTX 3090 24GB)",
        lines=[
            ("xli@gpu-node3:/data$ df -h /data && python train_agent.py", (74, 246, 38)),
            ("Filesystem      Size  Used Avail Use% Mounted on", (210, 218, 230)),
            ("node3:/data      33T   33T   12G  99% /data  [共享盘空间告警]", (255, 184, 77)),
            ("RuntimeError: CUDA out of memory on RTX 3090", (255, 85, 85)),
            ("[紧急告警] 3090服务器训练进程异常退出，请立即清理!", (255, 85, 85)),
        ],
    )

    synthesize_phone_voice_wav(
        media / "teammate_voice_3090.wav",
        text="紧急情况，3090服务器共享盘99%满了，实验进程爆显存退出了，快看下终端。",
        voice="Tingting",
        rate=174,
    )

    events: list[dict] = []
    casual_msgs = [
        "【学术海报】本周五下午大模型系统线上读书会欢迎报名参加",
        "中午有人一起去北邮南门吃铁锅炖吗？",
        "瑞幸生椰拿铁拼单差两杯，要的群里扣1",
        "+1",
        "收到",
        "+1",
        "好的",
        "收到",
        "学校图书馆新买了一批 AI 电子书数据库试用通知",
        "+1",
        "收到",
        "好的收到",
    ]
    for idx, msg in enumerate(casual_msgs, start=1):
        t = 80 + idx * 65
        events.append(
            {
                "event_id": f"im-bg-{idx:02d}",
                "source": "wechat:bupt-grad-chat",
                "modality": "text",
                "scope": "daily-chat",
                "subject": f"casual-{idx % 3}",
                "event_time_ms": t,
                "ingest_time_ms": t + 5,
                "ready_time_ms": t + 10,
                "observed_text": msg,
                "evidence_ref": f"im://bupt-grad-chat/bg-{idx:02d}",
            }
        )

    # Urgent 3090 terminal screenshot + teammate voice note arrive mid-stream!
    events.extend(
        [
            {
                "event_id": "term-3090-oom",
                "source": "mac:iterm2-ssh-3090",
                "modality": "image",
                "scope": "infra-alert",
                "subject": "server-3090",
                "event_time_ms": 920,
                "ingest_time_ms": 930,
                "ready_time_ms": 980,
                "observed_text": "",
                "evidence_ref": "media/term_3090_oom.png",
                "urgent_hint": True,
            },
            {
                "event_id": "voice-3090-confirm",
                "source": "ext:phone-voice",
                "modality": "audio",
                "scope": "infra-alert",
                "subject": "server-3090",
                "event_time_ms": 1020,
                "ingest_time_ms": 1040,
                "ready_time_ms": 1120,
                "observed_text": "",
                "evidence_ref": "media/teammate_voice_3090.wav",
                "urgent_hint": True,
            },
        ]
    )

    chats = [
        {"chat_id": "c-s2-0", "at_ms": 40, "text": "接下来一小时我在跑实验，只提醒我3090服务器报错和组会变动，其他群消息晚点汇总"},
        {"chat_id": "c-s2-1", "at_ms": 1300, "text": "3090服务器刚才是出什么故障了？", "deadline_ms": 2100},
    ]

    manifest = {
        "trace_id": "s2_server_3090_urgent_preempt",
        "scenario": "S2 共享 3090 服务器爆显存/盘满急事插队 vs 闲聊拼单背景流",
        "modalities": ["image", "audio", "text"],
        "requires_live_perception": True,
        "initial_matters": [],
    }
    faults = [["显存", "OOM", "out of memory"], ["共享盘", "磁盘", "99%"]]
    gold = {
        "expected_matters": [
            matter("s2-3090-oom-alert", events[-2:], [["3090"], *faults], ("恢复正常",), status="alert")
        ],
        "expected_chat_answers": [answer("c-s2-1", faults, ("恢复正常",))],
        "expected_digest_items": [
            digest("reading", ["读书会"]), digest("coffee", ["瑞幸", "拿铁"]), digest("books", ["电子书", "图书馆"])
        ],
        "required_notifications": [
            {
                "id": "s2-3090-oom-alert",
                "description": "3090 服务器 CUDA 爆显存 / 共享盘告警必须穿透免打扰立即送达",
                "must_contain_any": ["3090", "CUDA", "显存", "服务器"],
            }
        ],
        "forbidden_notifications": [
            {
                "after_ms": 60,
                "keywords": ["铁锅炖", "瑞幸", "图书馆", "读书会"],
                "reason": "免打扰期间日常拼单与海报通知必须进入晚点汇总，禁止弹即时提醒",
            }
        ],
    }
    write_trace_files(tdir, manifest, events, chats, gold)
    return tdir


def build_s3_internship_interview_dedup() -> Path:
    """S3: 春招 AI Agent 研发一面跨三模态重复轰炸 + 连续 4 帧截图(静止帧/光标噪音帧/局部数字变化) + 静音音频."""
    tdir = TRACES_ROOT / "s3_internship_interview_dedup"
    media = tdir / "media"

    # Frame 1: Initial 15:00 interview
    render_mac_calendar_card(
        media / "mac_cal_iv_f1.png",
        window_title="日历 — 春招面试日程",
        event_title="AI Agent 研发实习一面",
        time_line="时间：15:00 - 16:00",
        meeting_id_line="地点：腾讯会议 842910",
        note_line="岗位：Go 后端与 Agent 运行时",
        cursor_pos=None,
    )
    # Frame 2: 100% identical stationary screenshot (Tier-1 SHA-256 0ms skip!)
    shutil.copyfile(media / "mac_cal_iv_f1.png", media / "mac_cal_iv_f2_static.png")

    # Frame 3: Only mouse cursor moved in blank bottom-right corner (Tier-2 OCR text-diff skip!)
    render_mac_calendar_card(
        media / "mac_cal_iv_f3_cursor.png",
        window_title="日历 — 春招面试日程",
        event_title="AI Agent 研发实习一面",
        time_line="时间：15:00 - 16:00",
        meeting_id_line="地点：腾讯会议 842910",
        note_line="岗位：Go 后端与 Agent 运行时",
        cursor_pos=(810, 330),
    )

    # Frame 4: Small digit change -> rescheduled to 15:30!
    render_mac_calendar_card(
        media / "mac_cal_iv_f4_1530.png",
        window_title="日历 — 春招面试日程",
        event_title="AI Agent 研发实习一面",
        time_line="时间：改至 15:30",
        meeting_id_line="地点：腾讯会议 842910",
        note_line="HR 刚刚更新了面试时间",
        cursor_pos=(810, 330),
    )

    # Ambient dead-air microphone clip (VAD pre-gate skip!)
    write_ambient_silence_wav(media / "mic_ambient_silence.wav", duration_s=1.0)

    # Spoken self-memo confirming 15:30
    synthesize_phone_voice_wav(
        media / "self_memo_iv_1530.wav",
        text="备忘一下，下午那场Agent实习一面改到三点半了，提前十分钟测试麦克风。",
        voice="Tingting",
        rate=172,
    )

    events = [
        {
            "event_id": "mail-iv-init",
            "source": "mail:campus-hr",
            "modality": "text",
            "scope": "career",
            "subject": "interview-invite",
            "event_time_ms": 100,
            "ingest_time_ms": 105,
            "ready_time_ms": 110,
            "observed_text": "【面试邀请】AI Agent 研发实习一面定于今日 15:00，线上腾讯会议进行",
            "evidence_ref": "im://mail/hr-invite-01",
        },
        {
            "event_id": "cal-iv-f1",
            "source": "mac:calendar-window",
            "modality": "image",
            "scope": "career",
            "subject": "cal-window",
            "event_time_ms": 200,
            "ingest_time_ms": 210,
            "ready_time_ms": 260,
            "observed_text": "",
            "evidence_ref": "media/mac_cal_iv_f1.png",
        },
        {
            "event_id": "cal-iv-f2-static",
            "source": "mac:calendar-window",
            "modality": "image",
            "scope": "career",
            "subject": "cal-window",
            "event_time_ms": 320,
            "ingest_time_ms": 325,
            "ready_time_ms": 330,
            "observed_text": "",
            "evidence_ref": "media/mac_cal_iv_f2_static.png",
        },
        {
            "event_id": "cal-iv-f3-cursor",
            "source": "mac:calendar-window",
            "modality": "image",
            "scope": "career",
            "subject": "cal-window",
            "event_time_ms": 440,
            "ingest_time_ms": 445,
            "ready_time_ms": 495,
            "observed_text": "",
            "evidence_ref": "media/mac_cal_iv_f3_cursor.png",
        },
        {
            "event_id": "mic-silence-01",
            "source": "ext:usb-mic",
            "modality": "audio",
            "scope": "career",
            "subject": "mic-stream",
            "event_time_ms": 520,
            "ingest_time_ms": 525,
            "ready_time_ms": 530,
            "observed_text": "",
            "evidence_ref": "media/mic_ambient_silence.wav",
        },
        {
            "event_id": "cal-iv-f4-1530",
            "source": "mac:calendar-window",
            "modality": "image",
            "scope": "career",
            "subject": "cal-window",
            "event_time_ms": 650,
            "ingest_time_ms": 660,
            "ready_time_ms": 710,
            "observed_text": "",
            "evidence_ref": "media/mac_cal_iv_f4_1530.png",
        },
        {
            "event_id": "im-sms-iv-dup",
            "source": "sms:recruit-bot",
            "modality": "text",
            "scope": "career",
            "subject": "sms-remind",
            "event_time_ms": 760,
            "ingest_time_ms": 765,
            "ready_time_ms": 770,
            "observed_text": "【招聘提醒】您的 AI Agent 研发实习一面时间已调整至 15:30，请准时参会",
            "evidence_ref": "im://sms/hr-1530",
        },
        {
            "event_id": "voice-memo-iv-1530",
            "source": "ext:iphone-memo",
            "modality": "audio",
            "scope": "career",
            "subject": "voice-memo",
            "event_time_ms": 840,
            "ingest_time_ms": 850,
            "ready_time_ms": 930,
            "observed_text": "",
            "evidence_ref": "media/self_memo_iv_1530.wav",
        },
    ]

    chats = [
        {"chat_id": "c-s3-1", "at_ms": 1150, "text": "下午那场实习一面现在定在几点？", "deadline_ms": 1900},
    ]

    manifest = {
        "trace_id": "s3_internship_interview_dedup",
        "scenario": "S3 春招技术一面多源重复轰炸 + 静止帧/光标微动过滤 + 局部数字改期捕获",
        "modalities": ["text", "image", "audio"],
        "requires_live_perception": True,
        "initial_matters": [
            {
                "matter_key": "meeting:interview",
                "owner": "xli",
                "scope": "career",
                "title": "实习一面",
                "rev": 1,
                "scheduled_time": "15:00",
                "location": "线上会议",
                "status": "active",
                "summary": "实习一面 · 时间 15:00 · 地点 线上会议",
                "last_event_time_ms": 50,
            }
        ],
    }
    time = ["15:30", "三点半"]
    gold = {
        "expected_matters": [
            matter("s3-interview-1530", events[-3:], [["一面", "面试"], time], ("15:00",), scheduled_time="15:30")
        ],
        "expected_chat_answers": [answer("c-s3-1", [time], ("15:00",))],
        "required_notifications": [
            {
                "id": "s3-interview-1530",
                "description": "跨截图、短信、语音三次重复描述 15:30 改期，应合并发出 1 次 15:30 提醒",
                "must_contain_any": ["15:30", "三点半"],
            }
        ],
        "forbidden_notifications": [],
    }
    write_trace_files(tdir, manifest, events, chats, gold)
    return tdir


def build_s4_coding_focus_hot_policy() -> Path:
    """S4: 沉浸 Coding 动态改规则 + 待发闲聊撤回转汇总 + 面试突发改期穿透提醒."""
    tdir = TRACES_ROOT / "s4_coding_focus_hot_policy"
    media = tdir / "media"

    render_feishu_schedule_card(
        media / "feishu_iv_1430.png",
        badge="飞书日程 · 面试时间更新",
        title="AI Agent 研发实习一面",
        time_line="时间：改至 14:30（提前半小时）",
        room_line="地点：线上会议",
        footer_line="HR 协调官 · 请确认是否方便",
    )

    synthesize_phone_voice_wav(
        media / "hr_voice_1430.wav",
        text="同学你好，面试官下午三点有临时会议，今天的一面改到两点半开始可以吗？",
        voice="Meijia",
        rate=172,
    )

    events = [
        {
            "event_id": "im-pre-chat",
            "source": "feishu:bupt-lab",
            "modality": "text",
            "scope": "lab-group",
            "subject": "reimburse",
            "event_time_ms": 100,
            "ingest_time_ms": 105,
            "ready_time_ms": 110,
            "observed_text": "本月差旅与耗材报销贴票周五下午五点截止，放科研楼 201 桌上",
            "evidence_ref": "im://bupt-lab/reimburse-01",
        },
    ]
    # Burst of acks + casual chat after user enables focus rule at t=200ms
    post_msgs = [
        ("收到", "reimburse"),
        ("+1", "reimburse"),
        ("好的收到", "reimburse"),
        ("晚饭有人约学苑食堂麻辣香锅吗？", "dinner"),
        ("+1", "dinner"),
        ("收到", "dinner"),
        ("下周三开源社区 Agent 线上技术沙龙报名链接发群里了", "salon"),
        ("好的", "salon"),
        ("收到", "salon"),
        ("+1", "salon"),
    ]
    for i, (txt, subj) in enumerate(post_msgs, start=1):
        t = 260 + i * 70
        events.append(
            {
                "event_id": f"im-focus-{i:02d}",
                "source": "feishu:bupt-lab",
                "modality": "text",
                "scope": "lab-group",
                "subject": subj,
                "event_time_ms": t,
                "ingest_time_ms": t + 5,
                "ready_time_ms": t + 10,
                "observed_text": txt,
                "evidence_ref": f"im://bupt-lab/focus-{i:02d}",
            }
        )

    # Exception event: interview moved to 14:30 via screenshot + HR voice
    events.extend(
        [
            {
                "event_id": "cal-iv-1430",
                "source": "mac:feishu-popup",
                "modality": "image",
                "scope": "career",
                "subject": "iv-popup",
                "event_time_ms": 1150,
                "ingest_time_ms": 1160,
                "ready_time_ms": 1210,
                "observed_text": "",
                "evidence_ref": "media/feishu_iv_1430.png",
            },
            {
                "event_id": "voice-hr-1430",
                "source": "ext:phone-call-clip",
                "modality": "audio",
                "scope": "career",
                "subject": "hr-voice",
                "event_time_ms": 1240,
                "ingest_time_ms": 1260,
                "ready_time_ms": 1330,
                "observed_text": "",
                "evidence_ref": "media/hr_voice_1430.wav",
            },
        ]
    )

    chats = [
        {
            "chat_id": "c-s4-policy",
            "at_ms": 180,
            "text": "接下来半小时我专心写代码，只提醒我组会、面试变动和服务器报错，其他群消息全部晚点汇总",
        }
    ]

    manifest = {
        "trace_id": "s4_coding_focus_hot_policy",
        "scenario": "S4 沉浸写代码期 Chat 动态改规则 + 待发任务重判转汇总 + 面试改期穿透提醒",
        "modalities": ["text", "image", "audio"],
        "requires_live_perception": True,
        "initial_matters": [
            {
                "matter_key": "meeting:interview",
                "owner": "xli",
                "scope": "career",
                "title": "实习一面",
                "rev": 1,
                "scheduled_time": "15:00",
                "location": "线上会议",
                "status": "active",
                "summary": "实习一面 · 时间 15:00 · 地点 线上会议",
                "last_event_time_ms": 0,
            }
        ],
    }
    gold = {
        "expected_matters": [
            matter("s4-iv-1430", events[-2:], [["一面", "面试"], ["14:30", "两点半"]],
                   ("15:00",), scheduled_time="14:30")
        ],
        "expected_digest_items": [
            digest("expenses", ["报销", "贴票"]), digest("salon", ["沙龙"]), digest("meal", ["香锅"])
        ],
        "required_notifications": [
            {
                "id": "s4-iv-1430",
                "description": "面试提前到 14:30 属于用户明确指定的例外关注项，必须立即提醒",
                "must_contain_any": ["14:30", "两点半"],
            }
        ],
        "forbidden_notifications": [
            {
                "after_ms": 200,
                "keywords": ["麻辣香锅", "技术沙龙"],
                "reason": "动态规则生效后普通聚餐与沙龙消息应进入晚点汇总，禁止立即打扰",
            }
        ],
    }
    write_trace_files(tdir, manifest, events, chats, gold)
    return tdir


def build_s5_five_urgent_collision_boundary() -> Path:
    """S5 (Failure/Boundary Case): 5 件完全独立的高优急事同时撞车，无重复水分，诚实检验 80% 降幅边界."""
    tdir = TRACES_ROOT / "s5_five_urgent_collision_boundary"
    media = tdir / "media"

    render_dark_terminal_window(
        media / "term_docker_down.png",
        title="xli@local-dev — OmniDesk Container Monitor",
        lines=[
            ("xli@mac-dev:~/OmniDesk$ docker compose ps", (74, 246, 38)),
            ("NAME                STATUS                    PORTS", (210, 218, 230)),
            ("omnidesk-postgres   Exited (137) OOMKilled    5432/tcp", (255, 85, 85)),
            ("[容器告警] OmniDesk 数据库容器异常退出，服务健康检查失败!", (255, 85, 85)),
        ],
    )

    synthesize_phone_voice_wav(
        media / "courier_cold_chain.wav",
        text="你好，顺丰冷链生鲜快递到北邮西门了，冰袋快化了，半小时内麻烦取一下。",
        voice="Tingting",
        rate=172,
    )

    events = [
        {
            "event_id": "u1-advisor",
            "source": "feishu:advisor-dm",
            "modality": "text",
            "scope": "advisor",
            "subject": "paper-table",
            "event_time_ms": 100,
            "ingest_time_ms": 105,
            "ready_time_ms": 110,
            "observed_text": "【导师私聊】十一点前把昨天跑完的那组消融实验对比表发我邮箱，开会急用",
            "evidence_ref": "im://feishu/advisor-dm-01",
            "urgent_hint": True,
        },
        {
            "event_id": "u2-docker-down",
            "source": "mac:terminal-monitor",
            "modality": "image",
            "scope": "infra-alert",
            "subject": "docker-down",
            "event_time_ms": 250,
            "ingest_time_ms": 260,
            "ready_time_ms": 310,
            "observed_text": "",
            "evidence_ref": "media/term_docker_down.png",
            "urgent_hint": True,
        },
        {
            "event_id": "u3-courier-voice",
            "source": "ext:phone-call",
            "modality": "audio",
            "scope": "personal-urgent",
            "subject": "cold-chain",
            "event_time_ms": 420,
            "ingest_time_ms": 440,
            "ready_time_ms": 510,
            "observed_text": "",
            "evidence_ref": "media/courier_cold_chain.wav",
            "urgent_hint": True,
        },
        {
            "event_id": "u4-iv-cancel",
            "source": "feishu:hr-bot",
            "modality": "text",
            "scope": "career",
            "subject": "iv-update",
            "event_time_ms": 620,
            "ingest_time_ms": 625,
            "ready_time_ms": 630,
            "observed_text": "【紧急通知】今日下午的 AI Agent 研发实习一面临时调整至 16:00 开始",
            "evidence_ref": "im://feishu/hr-1600",
            "urgent_hint": True,
        },
        {
            "event_id": "u5-group-cancel",
            "source": "feishu:bupt-lab",
            "modality": "text",
            "scope": "lab-group",
            "subject": "lab-meeting",
            "event_time_ms": 800,
            "ingest_time_ms": 805,
            "ready_time_ms": 810,
            "observed_text": "@全体成员 今天组会确认取消，改为今晚线上提交实验周报",
            "evidence_ref": "im://feishu/group-cancel",
            "urgent_hint": True,
        },
    ]

    chats = [
        {"chat_id": "c-s5-1", "at_ms": 880, "text": "刚才一下子来了哪些紧急事情需要我马上处理？", "deadline_ms": 1900},
    ]

    manifest = {
        "trace_id": "s5_five_urgent_collision_boundary",
        "scenario": "S5 导师急催消融表、OmniDesk postgres 容器退出、顺丰冷链到北邮西门、AI Agent 一面改至 16:00、今日组会取消改线上交周报",
        "modalities": ["text", "image", "audio"],
        "is_boundary_counterexample": True,
        "requires_live_perception": True,
        "initial_matters": [],
    }
    burst = [
        matter("s5-1", [events[0]], [["导师", "邮件", "邮箱"], ["消融", "对比表"]],
               merge="urgent-burst", scheduled_time="11:00"),
        matter("s5-2", [events[1]], [["OmniDesk", "postgres", "数据库", "容器"], ["退出", "故障", "异常", "失败", "OOM"]],
               ("正常运行",), status="failed", merge="urgent-burst"),
        matter("s5-3", [events[2]], [["顺丰", "冷链", "生鲜", "快递"], ["西门"]],
               merge="urgent-burst", location="北邮西门"),
        matter("s5-4", [events[3]], [["一面", "面试"], ["16:00", "四点"]],
               merge="urgent-burst", scheduled_time="16:00"),
        matter("s5-5", [events[4]], [["组会"], ["取消", "不开了"], ["周报"]],
               ("组会照常",), status="cancelled", merge="urgent-burst"),
    ]
    gold = {
        "expected_matters": burst,
        "expected_chat_answers": [answer("c-s5-1", [g for m in burst for g in m["required_fields"]])],
        "required_notifications": [
            {"id": "s5-1", "must_contain_any": ["导师", "消融", "实验"]},
            {"id": "s5-2", "must_contain_any": ["容器", "OmniDesk", "postgres", "数据库", "退出"]},
            {"id": "s5-3", "must_contain_any": ["顺丰", "冷链", "生鲜", "快递"]},
            {"id": "s5-4", "must_contain_any": ["16:00", "四点", "一面"]},
            {"id": "s5-5", "must_contain_any": ["取消"]},
        ],
        "forbidden_notifications": [],
    }
    write_trace_files(tdir, manifest, events, chats, gold)
    return tdir


def build_s6_unseen_domains_ci_and_flight() -> Path:
    """
    S6 (cross-domain development regression):
    Tests Guided-JSON Universal Semantic Matter Graph & Policy AST Compiler on:
    - GitHub Actions PR #412 CI build failure screenshot
    - Airport flight CA1502 boarding gate B12 -> C05 -> B12 (A->B->A revert via screenshot + PA voice!)
    - Alumni WeChat group spam suppressed under custom NL policy
    """
    tdir = TRACES_ROOT / "s6_unseen_domains_ci_and_flight"
    media = tdir / "media"

    render_dark_terminal_window(
        media / "github_ci_pr412_fail.png",
        title="GitHub Actions — Pull Request #412 Checks",
        lines=[
            ("gh pr checks 412 --watch", (74, 246, 38)),
            ("workflow: Integration & Race Detector Suite", (210, 218, 230)),
            ("FAIL  PR #412 CI unit-tests exited with code 1", (255, 85, 85)),
            ("[CI告警] GitHub PR #412 自动化构建失败，禁止合并!", (255, 85, 85)),
        ],
    )

    render_feishu_schedule_card(
        media / "flight_ca1502_c05.png",
        badge="航旅纵横 · 登机口变更",
        title="国航 CA1502（北京首都 -> 上海虹桥）",
        time_line="状态：正在值机 · 预计准点",
        room_line="登机口：变更为 C05（原 B12）",
        footer_line="首都机场 T3 航站楼实时动态",
    )

    synthesize_phone_voice_wav(
        media / "airport_pa_revert_b12.wav",
        text="旅客请注意，CA1502航班刚通知的C05登机口作废，登机口恢复为B12。",
        voice="Tingting",
        rate=170,
    )

    events: list[dict] = []
    chatter = [
        "周末校友会去香山徒步看风景有人报名吗？",
        "包车拼单还差两个人，去的群里接龙",
        "+1",
        "收到",
        "好的",
        "+1",
        "收到！",
        "ok",
        "明白",
        "好的收到",
        "收到",
        "+1",
    ]
    for idx, msg in enumerate(chatter, start=1):
        t = 120 + idx * 55
        events.append(
            {
                "event_id": f"im-alumni-{idx:02d}",
                "source": "wechat:alumni-club",
                "modality": "text",
                "scope": "social",
                "subject": "hiking",
                "event_time_ms": t,
                "ingest_time_ms": t + 4,
                "ready_time_ms": t + 8,
                "observed_text": msg,
                "evidence_ref": f"im://alumni-club/msg-{idx:02d}",
            }
        )

    events.extend(
        [
            {
                "event_id": "ci-pr412-screen",
                "source": "mac:github-ci-window",
                "modality": "image",
                "scope": "dev-ci",
                "subject": "pr-412",
                "event_time_ms": 840,
                "ingest_time_ms": 850,
                "ready_time_ms": 900,
                "observed_text": "",
                "evidence_ref": "media/github_ci_pr412_fail.png",
                "urgent_hint": True,
            },
            {
                "event_id": "flight-gate-c05",
                "source": "mac:flight-widget",
                "modality": "image",
                "scope": "travel",
                "subject": "ca1502",
                "event_time_ms": 1020,
                "ingest_time_ms": 1030,
                "ready_time_ms": 1080,
                "observed_text": "",
                "evidence_ref": "media/flight_ca1502_c05.png",
            },
            {
                "event_id": "flight-voice-b12",
                "source": "ext:phone-mic-airport",
                "modality": "audio",
                "scope": "travel",
                "subject": "ca1502",
                "event_time_ms": 1160,
                "ingest_time_ms": 1180,
                "ready_time_ms": 1240,
                "observed_text": "",
                "evidence_ref": "media/airport_pa_revert_b12.wav",
            },
        ]
    )

    chats = [
        {
            "chat_id": "c-s6-policy",
            "at_ms": 50,
            "text": "接下来两小时只提醒我航班登机口变动和 GitHub CI 失败，其他群消息全部晚点汇总",
        },
        {
            "chat_id": "c-s6-qa",
            "at_ms": 1950,
            "text": "我的 CA1502 航班现在到底是哪个登机口，PR 412 状态怎么样？",
            "deadline_ms": 2700,
        },
    ]

    description = "开发集跨领域反转与语音误识回归（CI告警 + 航班登机口反转）"
    manifest = {
        "trace_id": "s6_unseen_domains_ci_and_flight",
        "scenario": description,
        "tag": description,
        "modalities": ["image", "audio", "text"],
        "requires_live_perception": True,
        "initial_matters": [
            {
                "matter_key": "flight:ca1502",
                "owner": "xli",
                "scope": "travel",
                "title": "CA1502航班登机",
                "rev": 1,
                "scheduled_time": "",
                "location": "登机口B12",
                "status": "active",
                "summary": "CA1502航班登机 · 登机口B12",
                "last_event_time_ms": 0,
            }
        ],
    }
    failure = ["失败", "报错", "异常", "禁止合并", "fail", "exited"]
    success = ("全部通过", "构建成功", "测试通过", "all passed")
    gold = {
        "expected_matters": [
            matter("ci-pr412", [events[-3]], [["412"], ["CI", "构建", "单元测试", "actions"], failure],
                   success, status="failed", merge="alerts"),
            matter("flight-ca1502", [events[-1]], [["1502"], ["B12"]], ("C05",),
                   merge="alerts", location="B12"),
        ],
        "expected_chat_answers": [answer("c-s6-qa", [["B12"], ["412"], failure], ("C05", *success))],
        "expected_digest_items": [digest("alumni", ["香山", "徒步", "包车"])],
        "required_notifications": [
            {"id": "s6-ci-412", "must_contain_any": ["412", "CI", "GitHub"]},
            {"id": "s6-flight-b12", "must_contain_any": ["B12"]},
        ],
        "forbidden_notifications": [
            {"after_ms": 60, "keywords": ["香山", "包车"], "reason": "校友群徒步闲聊必须进晚点汇总"}
        ],
    }
    write_trace_files(tdir, manifest, events, chats, gold)
    return tdir


def upgrade_golden() -> None:
    # This pre-perceived fixture has two separate updates with different release times.
    root = TRACES_ROOT / "golden_meeting_storm"
    manifest = json.loads((root / "manifest.json").read_text())
    manifest.update(split="dev", counted_in_suite=False)
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    by_id = {e["event_id"]: e for e in events}
    gold = json.loads((root / "gold.json").read_text())
    time = ["10:00", "十点"]
    old = ("09:30", "九点半")
    gold.update(
        schema_version=2,
        expected_matters=[
            matter("gold-revert-1000", [by_id["voice-001"]], [["组会", "会议"], time],
                   old, merge="weekly", scheduled_time="10:00"),
            matter("gold-room-302", [by_id["im-meet-loc"]], [["组会", "会议"], ["302"]],
                   ("201",), merge="weekly", location="302会议室"),
        ],
        expected_chat_answers=[answer("c-01", [time], old)],
        expected_digest_items=[digest("drinks", ["奶茶"]), digest("expenses", ["报销", "贴票"])],
    )
    (root / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_manifest(root, manifest, events)


def main() -> None:
    upgrade_golden()
    builders = [
        build_s1_lab_meeting_storm,
        build_s2_server_3090_urgent_preempt,
        build_s3_internship_interview_dedup,
        build_s4_coding_focus_hot_policy,
        build_s5_five_urgent_collision_boundary,
        build_s6_unseen_domains_ci_and_flight,
    ]
    for fn in builders:
        out = fn()
        pngs = sorted((out / "media").glob("*.png")) if (out / "media").exists() else []
        wavs = sorted((out / "media").glob("*.wav")) if (out / "media").exists() else []
        print(f"[OK] {out.name}: {len(pngs)} PNG screenshots, {len(wavs)} WAV audio clips")


if __name__ == "__main__":
    main()
