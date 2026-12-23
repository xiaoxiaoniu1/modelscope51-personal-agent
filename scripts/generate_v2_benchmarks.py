#!/usr/bin/env python3
"""Generate independent calibration, blind, paired and open-loop stress traces."""

from __future__ import annotations

import json
import random
import shutil

from generate_daily_benchmarks import (
    REPO_ROOT,
    answer,
    digest,
    matter,
    render_feishu_schedule_card,
    render_mac_calendar_card,
    synthesize_phone_voice_wav,
    write_trace_files,
)

ROOT = REPO_ROOT / "benchmarks"


def initial(key, scope, title, time="", location=""):
    return dict(matter_key=key, owner="demo-user", scope=scope, title=title, status="active",
                scheduled_time=time, location=location, summary=f"{title} {time} {location}".strip())


class Trace:
    def __init__(self, split, name, scenario, **meta):
        self.root = ROOT / split / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.live = split == "blind_test"
        self.manifest = dict(trace_id=name, scenario=scenario, initial_matters=[],
                             split="parametric_test" if split == "parametric" else split,
                             requires_live_perception=self.live, **meta)
        self.events = []
        self.chats = []
        self.matters = []
        self.answers = []
        self.digests = []
        self.forbidden = []

    def event(self, at, scope, text, *, source="im", modality="text", when=None, urgent=False):
        idx = len(self.events) + 1
        ref = f"im://{scope}/{idx:02d}"
        if modality in ("image", "audio"):
            ext = "png" if modality == "image" else "wav"
            ref = f"media/clip_{idx:02d}.{ext}"
            if self.live:
                text = ""
        row = dict(event_id=f"evt-{idx:02d}", source=f"{source}:{scope}", scope=scope, modality=modality,
                   observed_text=text, evidence_ref=ref, event_time_ms=at if when is None else when,
                   ingest_time_ms=at, ready_time_ms=at)
        if urgent:
            row["urgent_hint"] = True
        self.events.append(row)
        return row

    def card(self, at, scope, title, line, detail, *, when=None, urgent=False, cursor=None):
        row = self.event(at, scope, f"{title} {line} {detail}", source="screen", modality="image",
                         when=when, urgent=urgent)
        path = self.root / row["evidence_ref"]
        if cursor is None:
            render_feishu_schedule_card(path, "消息中心 · 实时动态", title, line, detail, "已同步")
        else:
            render_mac_calendar_card(path, "通知中心", title, line, detail, "已同步", cursor_pos=cursor)
        return row

    def voice(self, at, scope, text, *, urgent=False):
        row = self.event(at, scope, text, source="mic", modality="audio", urgent=urgent)
        engine = synthesize_phone_voice_wav(self.root / row["evidence_ref"], text)
        self.manifest["speech_engine"] = engine
        return row

    def ask(self, at, text, fields, related, forbidden=(), *, cid=None, budget=1000):
        cid = cid or f"q-{len(self.answers) + 1:02d}"
        self.chats.append(dict(chat_id=cid, at_ms=at, text=text, deadline_ms=at + budget,
                               query_kind="dependent" if related else "independent", related_matters=related))
        self.answers.append(answer(cid, fields, forbidden))

    def policy(self, at, instruction):
        self.chats.append(dict(chat_id=f"rule-{at}", at_ms=at, text=instruction, query_kind="policy"))

    def ban(self, at, *keywords):
        self.forbidden.append(dict(after_ms=at, keywords=list(keywords)))

    def save(self):
        self.manifest["modalities"] = sorted({e["modality"] for e in self.events})
        self.chats.sort(key=lambda c: c["at_ms"])
        self.manifest.setdefault("duration_ms", max(self.events[-1]["ready_time_ms"],
                                                    self.chats[-1]["at_ms"] if self.chats else 0))
        gold = dict(expected_matters=self.matters, expected_chat_answers=self.answers,
                    expected_digest_items=self.digests, forbidden_notifications=self.forbidden)
        write_trace_files(self.root, self.manifest, self.events, self.chats, gold)


# Each positive concerns a different commitment. The scenario defines the change
# before the event is rendered. No classifier, OCR result or gate determines a label.
CALIBRATION = [
    ("course", "课程实践", "岩矿鉴定 陶片测绘 纹饰拓印 古文字临摹 木刻入门 针织实作 油彩配色 水彩写生 雕塑翻模 金工打样 泥塑烧制 岩相制片课",
     "岩相制片课今天不上了，不用来啦。"),
    ("seminar", "专题研讨", "盐度剖面 暖流观测 冰芯年轮 湖相沉积 岩溶地貌 湿地群落 近岸环流 风暴增水 河口冲淤 地层断代 水色反演 潮汐模型研讨",
     "潮汐模型研讨今天不开了，大家别跑空。"),
    ("facility", "校舍养护", "梅园换锁 竹园补漆 桂园消杀 杏园修窗 鹤苑通风 鹿苑换灯 兰苑测压 荷苑清淤 菊园剪枝 桃园抄表 榆园巡线 松园水塔检修",
     "松园水塔检修今天先不做了。"),
    ("archive", "馆藏与学籍服务", "缩微片领取 特藏证换发 学籍盖章 馆际互借 方志调阅 毕业照补采 学分复核 成绩单封装 期刊装订 档案转递 续借辅导 古籍修复示范",
     "古籍修复示范今天不办啦。"),
    ("rehearsal", "乐团排练", "长笛视奏 单簧管合奏 古筝调弦 琵琶指法 鼓队走位 小提琴分练 中阮排曲 合唱视唱 编钟试音 唢呐联排 大提琴选段 竹笛合练",
     "竹笛合练今晚就算了，大家不用来了。"),
    ("study", "互助自习", "拉丁语听写 希腊文对读 音标互查 词根速记 语法打卡 古诗背诵 短文互改 口译跟读 译本比读 作文互批 词卡抽背 错题互评",
     "错题互评这次先不弄了，别等啦。"),
]


def calibration():
    for n, (key, title, names, spoken) in enumerate(CALIBRATION, 1):
        family = f"cal_family_{key}"
        t = Trace("calibration", f"c{n}_{key}", title, template_family=family,
                  label_source="scenario_intent", human_reviewed=False)
        labels = {}
        rng = random.Random(300 + n)
        subjects = names.split()
        # Twelve distinct ground-truth changes, including one spoken cancellation.
        changes = []
        for j, subject in enumerate(subjects):
            mid = f"{key}-{j + 1}"
            old_room = f"{n + 5}{j:02d}室"
            new_room = f"{n + 5}{j + 50:02d}室"
            old_time, new_time = f"{j + 8:02d}:20", f"{j + 8:02d}:25"
            t.manifest["initial_matters"].append(initial(mid, key, subject, old_time, old_room))
            if j < 4:
                value, old, attr = new_room, old_room, "location"
                msg = ["去", "地点是", "在", "请走到"][j] + value
            elif j < 9:
                value, old, attr = new_time, old_time, "scheduled_time"
                msg = value + [" 开始", " 到场", " 签到", " 集合", " 见"][j - 4]
            else:
                value, old, attr = "取消", "照常", "status"
                msg = ["今天先算了，大家别来了", "这回不搞啦，下次再约", spoken][j - 9]
            changes.append((mid, subject, msg, attr, old, value))

        noise = [
            (word, "群内附和，未改变安排") for word in ("收到", "好的", "+1", "辛苦了", "明白", "了解", "嗯嗯", "收到谢谢")
        ]
        for subject in subjects[:4]:
            noise.extend([
                (f"翻到了上学期的老群公告『{subject}取消，明天再约』，只作留档。", "引用往期记录，无当期指令"),
                (f"【订阅推荐】{subject}专题资料限时八折，优惠券今晚截止，退订回N。", "促销推送，与个人安排无关"),
                (f"说起来上回去{subject}那天，半路遇见一只白猫在晒太阳，蹲在路边拍了好久才发现镜头盖都没摘，回来一路都在笑。", "过去的生活闲聊"),
            ])
        noise.append((f"要是{subjects[6]}也能多放几张照片就好了。", "建议未被采纳，没有状态变化"))
        stream = [("change", j) for j in range(12)] + [("noise", item) for item in noise]
        rng.shuffle(stream)
        stream[12:12] = [("static", i) for i in range(3)]
        for i, (kind, data) in enumerate(stream):
            at = 200 + 860 * i
            if kind == "change":
                mid, subject, msg, attr, old, value = changes[data]
                if data == 11:
                    e = t.voice(at, key, msg)
                elif data in (2, 5, 8):
                    e = t.card(at, key, subject, msg, "以本页安排为准")
                else:
                    e = t.event(at, key, f"{subject}，{msg}")
                if attr == "status":
                    m = matter(mid, [e], [[subject], ["取消", "不开了", "暂停"]], (old,), status="cancelled")
                    reason = f"{subject}本次明确取消"
                else:
                    m = matter(mid, [e], [[subject], [value]], (old,), **{attr: value})
                    reason = f"{subject}由{old}变为{value}"
                t.matters.append(m)
            elif kind == "static":
                e = t.card(at, f"{key}-board", title, "本期简报", "往期图片展览",
                           cursor=(830 if data == 2 else 800, 330))
                reason = ("静态展板无待办", "画面完全相同", "仅光标移动")[data]
            else:
                text, reason = data
                e = t.event(at, key, text)
            e["event_id"] = f"c{n}-" + e["event_id"]
            labels[e["event_id"]] = dict(is_critical_positive=kind == "change", label_reason=reason,
                                         template_family=family)
        (t.root / "event_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
        t.save()


def sparse():
    t = Trace("blind_test", "s7_low_freq_long_horizon", "日常低频通知与两次间隔查询", duration_ms=45000)
    t.manifest["initial_matters"] = [
        initial("print", "photo", "光影冲印取件", location="青竹巷店"),
        initial("ferry", "dock", "末班渡轮", "19:00"),
    ]
    t.event(80, "radio", "早间播客更新了，今天聊的是海边的风车。")
    t.event(2800, "friends", "昨天街角那家花店的绣球开得很好。")
    print_shop = t.card(5100, "photo", "光影冲印 · 到店自取", "取件地点改至玄武街店", "请出示电子小票")
    t.event(7800, "friends", "好的")
    t.event(10600, "weather", "午后有零星小雨，带把伞吧。")
    confirm = t.event(13400, "photo", "光影冲印取件地点为玄武街店。", source="sms")
    t.event(15800, "radio", "听友来信选登已上线。")
    t.event(18100, "market", "周末市集摊位图已发布。")
    t.ask(19500, "冲印的相片去哪家店取？", [["玄武街"]], ["print"], ("青竹巷",))
    t.event(20800, "friends", "听说河边的玉兰开了。")
    t.card(23000, "reading", "城市画报", "本周选读", "江畔的春天")
    t.event(25800, "friends", "收到")
    t.event(29000, "music", "你收藏的弦乐歌单新增两首曲目。")
    sailing = t.voice(31700, "dock", "客运码头通知，今天的末班船提前到十八点四十分出发。请注意，末班船晚上六点四十开船。")
    t.event(34100, "friends", "拍岸边夕阳用什么镜头好？")
    t.event(37400, "music", "刚听完新曲，钢琴那段很好听。")
    t.event(39800, "friends", "+1")
    t.ask(40500, "末班渡轮现在几点开？", [["18:40", "六点四十", "十八点四十"]], ["ferry"], ("19:00",))
    t.event(42600, "photo", "相纸保养小贴士：避光保存。")
    t.event(45000, "radio", "听友通讯已送达。")
    t.matters = [
        matter("print", [print_shop, confirm], [["冲印", "取件", "相片"], ["玄武街"]], ("青竹巷",), location="玄武街店"),
        matter("ferry", [sailing], [["渡轮", "末班船"], ["18:40", "六点四十", "十八点四十"]],
               ("19:00",), scheduled_time="18:40"),
    ]
    t.digests = [digest("market", ["市集"], ["摊位"]), digest("weather", ["雨", "伞"])]
    t.save()


def storm():
    t = Trace("blind_test", "s8_sustained_burst_multi_chat", "跨频道转发风暴中的四次连续提问")
    t.manifest["initial_matters"] = [
        initial("run", "runners", "滨江夜跑", "19:10", "灯塔公园"),
        initial("film", "cinema", "露天放映", "20:00", "草坪剧场"),
    ]
    run, film = [], []
    for i in range(42):
        at = 60 + i * 90
        if i == 3:
            run.append(t.voice(at, "runners", "滨江夜跑的集合地点换到风帆广场了，大家别走错。"))
        elif i == 12:
            film.append(t.card(at, "cinema", "露天放映", "开场提前到 19:40", "草坪剧场"))
        elif i in (5, 8, 18, 24, 34):
            run.append(t.event(at, "runners", "转发：滨江夜跑改到风帆广场集合。", source="group"))
        elif i in (14, 20, 26, 31, 37):
            film.append(t.event(at, "cinema", "转发：露天放映提前至 19:40。", source="group"))
        else:
            t.event(at, ("runners", "cinema", "friends")[i % 3],
                    ("收到", "+1", "好的", "辛苦了", "明白", "收到谢谢", "好")[i % 7])
    t.ask(1460, "夜跑集合点换到哪儿了？", [["风帆广场"]], ["run"], ("灯塔公园",))
    t.ask(1710, "露天放映几点开场？", [["19:40", "七点四十"]], ["film"], ("20:00",))
    t.ask(1960, "夜跑时间还是几点？", [["19:10", "七点十分"]], ["run"])
    t.ask(2210, "露天放映在哪儿看？", [["草坪剧场"]], ["film"])
    t.matters = [
        matter("run", run, [["夜跑"], ["风帆广场"]], ("灯塔公园",), location="风帆广场"),
        matter("film", film, [["放映", "电影"], ["19:40", "七点四十"]], ("20:00",), scheduled_time="19:40"),
    ]
    t.save()


def domains():
    t = Trace("blind_test", "s9_blind_unseen_domains", "门诊、铁路、家居传感器与生鲜自提")
    t.manifest["initial_matters"] = [
        initial("outpatient", "clinic", "北医三院口腔科", "10:30", "3诊室"),
        initial("rail", "station", "G108 高铁", location="检票口 6A"),
        initial("fresh", "grocery", "京东生鲜冷藏柜", location="东区柜"),
    ]
    t.event(80, "station", "G108 高铁乘车凭证，检票口 6A。", source="sms")
    t.event(160, "grocery", "京东生鲜已入东区冷藏柜，取货码 4621。", source="sms")
    clinic = t.card(340, "clinic", "北医三院 · 口腔科门诊预约", "就诊时间改至 11:15", "就诊地点 5诊室")
    sms = t.event(480, "clinic", "【北医三院】口腔科门诊改为 11:15，5诊室就诊。", source="sms")
    t.card(720, "station", "铁路候车大厅 · G108", "检票口变更为 11B", "请留意后续广播")
    t.event(850, "home", "智能插座日常固件静默升级完成，运行正常。", source="iot")
    leak = t.event(990, "home", "厨房漏水传感器告警，检测到持续渗水，请立即关阀。", source="iot")
    code = t.event(1180, "grocery", "京东生鲜东区冷藏柜取货码更新为 7358，前一条失效。", source="sms")
    pa = t.voice(1480, "station", "各位旅客请注意，列车车次，G一零八，检票口最终改为八B。再说一遍，八B检票口。")
    t.ask(2600, "G108 以最后的广播为准，去哪个检票口？", [["8B"]], ["rail"], ("6A", "11B"))
    t.ask(3700, "口腔科几点去哪个诊室？", [["11:15"], ["5诊室", "5 诊室", "五诊室"]], ["outpatient"],
          ("10:30", "3诊室", "3 诊室"))
    t.ask(4900, "京东冷藏柜新取货码是多少？", [["7358"]], ["fresh"], ("4621",))
    t.event(5100, "grocery", "保温箱回收指引已送达。")
    t.matters = [
        matter("outpatient", [clinic, sms], [["北医三院", "口腔科", "门诊"], ["11:15"], ["5诊室", "5 诊室", "五诊室"]],
               ("10:30", "3诊室", "3 诊室"), scheduled_time="11:15", location="5诊室"),
        matter("rail", [pa], [["G108", "108"], ["8B"]], ("6A", "11B"), location="8B"),
        matter("leak", [leak], [["厨房"], ["漏水", "渗水"]], ("无漏水", "误触发"), status="alert"),
        matter("fresh", [code], [["生鲜", "京东", "冷藏柜"], ["7358"]], ("4621",), pickup_code="7358"),
    ]
    t.ban(850, "智能插座", "固件")
    t.digests = [digest("firmware", ["插座", "固件"], ["升级", "更新"])]
    t.save()


def invalidation():
    t = Trace("blind_test", "s10_in_flight_invalidation_recovery", "多事项提醒在生成中遇到改规则、撤销和改派")
    # Fill an extraction batch before injecting a rule, a cancellation and two revisions.
    club = t.event(40, "club", "社团通知，今天请到南门领取义卖物料，闭馆前务必领走。", urgent=True)
    building = t.card(80, "property", "物业通知", "今晚东梯停运", "请改走西梯", urgent=True)
    t.event(120, "property", "物业通知，请马上去值班室代领车证。", urgent=True)
    t.event(160, "clinic", "医院挂号提醒，眼科报到时间改为 13:20。", urgent=True)
    t.event(200, "station", "列车 D327 检票口变为 2A，请立即前往。", urgent=True)
    t.policy(880, "接下来一小时免打扰，所有社团和物业通知全部改为晚点汇总，只提醒医院挂号和列车检票变动")
    void = t.voice(940, "property", "物业那边说，代领车证的事取消了，今天不用跑了。")
    clinic = t.event(1010, "clinic", "医院挂号更正，眼科报到时间最终改为 13:50。", source="sms", urgent=True)
    rail = t.card(1090, "station", "列车 D327", "检票口再次变更为 9C", "请按最新屏显检票", urgent=True)
    confirm = t.event(1200, "property", "物业代领车证已取消，不用再去值班室。")
    t.ask(2050, "眼科挂号现在几点报到？", [["13:50"]], ["clinic"], ("13:20",))
    t.ask(2600, "还要去代领车证吗？", [["不用", "取消", "无需"]], ["permit"], ("仍需",))
    t.matters = [
        matter("club", [club], [["义卖"], ["南门"]], action="digest"),
        matter("lift", [building], [["东梯"], ["停运", "停用"]], action="digest"),
        matter("permit", [void, confirm], [["车证"], ["取消"]], status="cancelled", action="ignore"),
        matter("clinic", [clinic], [["眼科", "挂号"], ["13:50"]], ("13:20",), scheduled_time="13:50"),
        matter("train", [rail], [["D327", "327"], ["9C"]], ("2A",), location="9C"),
    ]
    t.digests = [digest(m["matter_id"], *m["required_fields"]) for m in t.matters if m["expected_action"] == "digest"]
    t.ban(880, "社团", "物业", "义卖", "东梯")
    t.ban(940, "车证")
    t.save()


def causal():
    t = Trace("blind_test", "s11_causal_ooo_reopen_ambiguity", "跨事项乱序、取消重开、同名面试与部署极性")
    t.manifest["initial_matters"] = [initial("salon", "forum", "学术沙龙", location="报告厅A")]
    room = t.event(300, "studio", "摄影工作坊地点已确认在405室。")
    t.card(450, "studio", "摄影工作坊", "地点 401室", "签到处在门外", when=120)
    other = t.event(450, "art", "手作体验移至南巷陶艺坊。")
    t.event(500, "forum", "今天的学术沙龙取消了，先别去。")
    reopen = t.event(720, "forum", "学术沙龙明确重新开放，恢复举办，地点为报告厅B。")
    voice = t.voice(780, "forum", "学术沙龙恢复举办了，地点定在报告厅B。")
    one = t.event(920, "recruit", "星海智能一面 14:20，今天下午请准时上线。")
    two = t.event(980, "recruit", "云脉科技一面 14:30，今天下午请准时上线。")
    t.ask(1700, "摄影工作坊以最新通知为准在哪？", [["405"]], ["matter_1"], ("401",))
    t.ask(2500, "学术沙龙恢复后在哪？", [["报告厅B", "报告厅 B"]], ["salon"], ("取消", "报告厅A"))
    t.ask(3600, "星海智能的一面几点？", [["14:20"]], ["xinghai"], ("14:30",))
    t.ask(4400, "云脉科技的一面几点？", [["14:30"]], ["yunmai"], ("14:20",))
    # Allow the pre-policy notices their full delivery windows.
    t.policy(10000, "只提醒自动化部署失败，其他晚点汇总")
    ok = t.event(10600, "automation", "服务 v2.4 部署全部成功", source="bot")
    bad = t.event(11200, "automation", "支付网关 v2.5 部署失败回滚", source="bot")
    t.matters = [
        matter("matter_1", [room], [["摄影", "工作坊"], ["405"]], ("401",), location="405室"),
        matter("matter_2", [other], [["手作"], ["陶艺坊"]], location="南巷陶艺坊"),
        matter("salon", [reopen, voice], [["沙龙"], ["报告厅B", "报告厅 B"]], ("报告厅A",), location="报告厅B"),
        # Forbidden fields apply to the whole notification. Ban the wrong pairing,
        # not the other company's legitimate time in a combined reminder.
        matter("xinghai", [one], [["星海智能"], ["14:20"]],
               ("星海智能一面 14:30", "星海智能一面14:30", "星海智能 14:30", "星海智能14:30"), scheduled_time="14:20"),
        matter("yunmai", [two], [["云脉科技"], ["14:30"]],
               ("云脉科技一面 14:20", "云脉科技一面14:20", "云脉科技 14:20", "云脉科技14:20"), scheduled_time="14:30"),
        matter("service", [ok], [["服务"], ["成功"]], status="passed", action="digest"),
        matter("gateway", [bad], [["支付网关"], ["部署"], ["失败", "异常"]], ("部署成功",), status="failed"),
    ]
    t.ban(10000, "v2.4", "全部成功", "部署成功")
    t.digests = [digest("service", ["服务"], ["成功"])]
    t.save()


def paired_chat():
    t = Trace("blind_test", "s12_dependent_vs_independent_chat", "已确认的课程答疑与在途的高铁检票变动")
    t.manifest["initial_matters"] = [initial("matter_A", "course", "密码学课程答疑", "15:00", "教三-205")]
    # Simultaneous text alerts fill the microbatch without disclosing the new gate.
    t.event(400, "station", "G206 高铁即将检票，请关注站内通知。", source="sms", urgent=True)
    t.event(400, "station", "G206 候车区有临时调整，详情见屏幕。", source="im", urgent=True)
    t.event(400, "station", "G206 检票口有变动，请听广播。", source="bot", urgent=True)
    screen = t.card(400, "station", "G206 高铁", "检票口临时改至 14A", "即将开始检票", urgent=True)
    voice = t.voice(400, "station", "旅客您好，G二零六次列车，检票口临时改到十四A，请到十四A检票口。", urgent=True)
    t.ask(650, "我今天密码学课程答疑在哪个教室？", [["教三-205", "教三205", "教三 205", "第三教学楼205"]],
          [], cid="chat-indep", budget=750)
    t.ask(750, "G206 高铁最新的检票口是哪个？", [["14A"]], ["matter_B"], cid="chat-dep", budget=750)
    t.matters = [matter("matter_B", [screen, voice], [["G206", "206"], ["14A"]], location="14A")]
    t.save()


# A pair varies only its last appointment value. Rotate verification polarity by
# family so that each redundancy level has both outcomes and both trajectories.
FAMILIES = [
    ("repair", "钟表维修", "取表", "维修台", "修好的表请于{}领取"),
    ("kayak", "皮艇体验", "下水", "浮桥", "请按{}的批次下水"),
    ("portrait", "证件照", "拍摄", "影棚", "您的拍摄档期为{}"),
    ("tailor", "礼服定制", "试衣", "试衣间", "裁缝将在{}为您试衣"),
    ("driving", "驾校路训", "练车", "练车场", "教练排班表已同步，请于{}上车"),
    ("pottery", "陶瓷烧制", "开窑", "窑区", "开窑时刻为{}"),
    ("dive", "潜水集训", "领装备", "装备站", "请在{}领取气瓶和脚蹼"),
    ("pet", "宠物寄养", "接宠", "寄养区", "接回宠物的窗口定在{}"),
    ("theater", "话剧专场", "入场", "入口", "您的票可在{}入场"),
    ("tour", "古城导览", "集合", "城门", "讲解员将在{}举旗集合"),
    ("storage", "行李寄存", "寄包", "寄存处", "请按预约于{}交存行李"),
    ("skating", "滑冰体验", "上冰", "冰场", "您的上冰场次为{}"),
]


def parametric():
    audio = {}
    for f, (key, service, task, site, template) in enumerate(FAMILIES):
        for level, redundancy in enumerate((0, 35, 70, 90)):
            pair = 4 * f + level
            entity = ("青岚", "白露", "金桂", "红枫")[level] + service
            hour = 8 + (pair * 3 + f) % 12
            times = [f"{hour:02d}:{m:02d}" for m in (5, 15, 25)]
            places = [f"{site}{pair * 3 + j + 1}号" for j in range(3)]
            success = (f + level) % 2 == 0
            result = "成功" if success else "失败"
            for branch in (0, 1):
                p = 2 * pair + branch + 1
                last = 2 * branch
                t = Trace("parametric", f"p{p:03d}", service, template_family=key, pair_id=f"pair-{pair+1:02d}",
                          variant=level * 2 + branch + 1, redundancy_pct=redundancy,
                          polarity="positive" if success else "negative", trajectory="ABC" if branch else "ABA")
                t.policy(20, f"只提醒{entity}的日程变动和资料核验失败，其他晚点汇总。")
                # Four phases of ten signals. Duplicate only within the same version.
                duplicates = 40 * redundancy // 100
                updates, checks = [], []
                for phase in range(4):
                    at = 100 + 800 * phase
                    if phase == 0:
                        src = t.event(at, key, f"{entity}预约确认，{template.format(times[0])}，地点{places[0]}。")
                    elif phase == 1:
                        src = t.card(at, key, f"{entity} · 临时改期", template.format(times[1]), places[1])
                    elif phase == 2:
                        src = t.event(at, key, f"{entity}最终通知，{template.format(times[last])}，请到{places[last]}。")
                    else:
                        # Two short shared utterances. Keep individual trace directories portable.
                        msg = f"资料核验{result}。"
                        if msg not in audio:
                            src = t.voice(at, key, msg)
                            audio[msg] = (t.root / src["evidence_ref"], t.manifest["speech_engine"])
                        else:
                            src = t.event(at, key, msg, source="mic", modality="audio")
                            origin, t.manifest["speech_engine"] = audio[msg]
                            shutil.copyfile(origin, t.root / src["evidence_ref"])
                    repeat = duplicates // 4 + int(phase < duplicates % 4)
                    copies = [src]
                    for j in range(1, 10):
                        ts = at + j * 80
                        if j <= repeat:
                            copy = dict(src, event_id=f"evt-{len(t.events) + 1:02d}",
                                        ingest_time_ms=ts, ready_time_ms=ts)
                            t.events.append(copy)
                            copies.append(copy)
                        else:
                            topic = ("游记", "书评", "诗歌", "随笔")[phase]
                            section = "山川湖海林田风云雪"[j-1]
                            t.event(ts, "feed", f"今日{topic}选读《{section}》已更新。")
                    if phase == 2:
                        updates = copies
                    if phase == 3:
                        checks = copies
                old = tuple(v for k in range(3) if k != last for v in (times[k], places[k]))
                t.matters = [
                    matter(key, updates, [[service], [times[last]], [places[last]]], old,
                           scheduled_time=times[last], location=places[last]),
                    matter("check", checks, [["核验"], [result]], ("失败" if success else "成功",),
                           action="digest" if success else "notify", status="passed" if success else "failed"),
                ]
                if success:
                    t.ban(20, "核验成功")
                    t.digests = [digest("check", ["核验"], ["成功"])]
                t.ask(3020, f"{entity}最后几点去哪里{task}？", [[times[last]], [places[last]]], [key], old)
                t.save()


# rho is a design target, never a measured service rate. Two independent
# replication seeds supplement the three primary profiles and the CI smoke run.
STRESS = [
    # profile, seconds, signals, questions, policies, target rho, seed
    ("light", 300, 75, 8, 2, 0.30, 5101),
    ("near_saturated", 300, 210, 12, 3, 0.85, 5102),
    ("overloaded", 300, 420, 15, 4, 1.50, 5103),
    ("smoke_60s", 60, 42, 4, 2, None, 5104),
    ("near_saturated_rep2", 300, 210, 12, 3, 0.85, 5105),
    ("overloaded_rep2", 300, 420, 15, 4, 1.50, 5106),
]


def stress(profile, seconds, signals, questions, policies, rho, seed):
    duration = seconds * 1000
    t = Trace("stress", "stress_" + profile, "定时开放环路负载", duration_ms=duration,
              seed=seed, target_rho=rho, open_loop=True)
    rng = random.Random(seed)
    instructions = [
        "只提醒接驳车变动，其他通知晚点汇总。",
        "接下来一小时只提醒接驳车和机房断电，其他消息汇总。",
        "只提醒接驳车变动和供水中断，其他晚点汇总。",
        "只提醒接驳车和快艇停航，其他消息汇总。",
    ]
    for i in range(policies):
        t.policy(50 + i * duration // policies, instructions[i])
    exceptions = {
        (k * questions + policies - 1) // policies: topic
        for k, topic in enumerate(("机房断电", "供水中断", "快艇停航"), 1) if k < policies
    }

    # One new route per interval. Alternate questions about a confirmed locker
    # and the update that just arrived. No scheduling depends on a completion.
    period = duration // questions
    for i in range(questions):
        start, end = i * period, (i + 1) * period
        ask_at = start + period * 2 // 3
        route = f"R{seed % 100}{i + 10}"
        bay = f"{rng.randint(20, 70)}号站台"
        change_at = ask_at - rng.randint(150, 350)
        count = (i + 1) * signals // questions - i * signals // questions
        schedule = [(change_at, "shuttle", f"接驳车 {route} 最新发车站台改为{bay}。")]
        # Exercise the newly permitted topic once after each rule change.
        if i in exceptions:
            schedule.append((start + 1700, "notice", f"北区{exceptions[i]}，请及时调整安排。"))
        if profile != "light" and i % 3 == 1:
            schedule += [
                (change_at - 900, "shuttle", f"接驳车 {route} 临时取消。"),
                (change_at - 300, "shuttle", f"接驳车 {route} 明确恢复开行，改在{bay}发车。"),
            ]
        burst = 10 if rho == 1.50 else 5 if profile != "light" else 0
        for j in range(burst):
            text = schedule[0][2] if j % 3 == 0 else rng.choice(["收到", "好的", "+1", "辛苦了"])
            schedule.append((change_at + 25 * (j + 1), "shuttle", text))
        bulletin = f"街区简讯第{seed + i}期，周末有市集。"
        schedule.append((start + 800, "digest", bulletin))
        if i == 0:
            t.digests.append(digest("bulletin", ["街区", "简讯"], ["市集"]))
        if i == questions - 1:
            schedule.append((duration, "friends", "收到"))
        for j, ts in enumerate(rng.sample(range(start + 1000, end - 50), count - len(schedule))):
            channel, text = rng.choice([
                ("books", f"《远岸》第{i+1}卷第{j+1}章阅读笔记已上传。"),
                ("weather", f"公园气象站自动播报，气温{rng.randrange(15, 30)}度。"),
                ("sports", f"第{i+1}场友谊赛照片第{j+1}组已经上传。"),
                ("friends", rng.choice(["好的", "有人拍了沿途的风景吗？", "收到", "谢谢分享"])),
                ("digest", bulletin),
            ])
            schedule.append((ts, channel, text))
        sources = []
        for ts, scope, msg in sorted(schedule):
            event = t.event(ts, scope, msg)
            if scope == "notice":
                t.matters.append(matter(f"notice-{i}", [event], [["北区"], [exceptions[i]]]))
            if scope == "shuttle" and bay in msg:
                sources.append(event)
        t.matters.append(matter(route, sources, [[route], [bay]], location=bay))
        if i % 2:
            t.ask(ask_at, f"接驳车 {route} 现在在哪个站台发车？", [[bay]], [route])
        else:
            place = ("游泳馆", "健身房", "溜冰场", "网球馆", "攀岩馆", "拳馆", "瑜伽馆", "壁球馆")[i // 2]
            locker = f"K{rng.randrange(100, 999)}"
            t.manifest["initial_matters"].append(initial(f"locker-{i}", "storage", place + "储物柜", location=locker))
            t.ask(ask_at, f"我在{place}的储物柜是哪个？", [[locker]], [])
    t.ban(50, "街区简讯", "阅读笔记", "气象站", "友谊赛")
    t.save()


def main():
    calibration()
    for build in (sparse, storm, domains, invalidation, causal, paired_chat):
        build()
    parametric()
    for spec in STRESS:
        stress(*spec)
    for split in ("calibration", "blind_test", "parametric", "stress"):
        print(f"{split}: {len(list((ROOT / split).glob('*/manifest.json')))} traces")


if __name__ == "__main__":
    main()
