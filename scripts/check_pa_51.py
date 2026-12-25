"""针对 xiaoxiaoniu1/modelscope51-personal-agent @ 1132ea8 的离线诊断。

在已安装原项目依赖的 Python 3.11+ 环境运行
    python scripts/check_pa_51.py /path/to/modelscope51-personal-agent
可在仓库顶层省略路径。读取项目代码和 JSON，用内存数据库和一次性临时目录进行检查。
不调用外部模型或媒体引擎。语义测试注入固定的候选操作以隔离状态归并逻辑。
触发反例时退出码为 1，接口变更或依赖缺失会产生异常。请仅对信任的代码运行。
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".", type=Path)
    root = parser.parse_args().root.resolve()
    if not (root / "src/pa/replay.py").is_file():
        parser.error("请传入项目根目录，目录下应有 src/pa/replay.py")
    sys.path.insert(0, str(root / "src"))
    from pa.replay import _evaluate_run, run_replay
    from pa.scheduler import PersonalAgentRuntime, RuntimeMetrics
    from pa.schema import (ActionRoute, ChangeKind, MatterState, Modality,
                           PolicyRule, SignalEnvelope, MatterDelta, ChatTurn, UsageRecord)
    from pa.policy import PolicyEngine
    from pa.semantic import extract_universal_matter_ops
    from pa.store import SQLiteStore
    from pa.wake_gate import ConformalWakeGate

    bad = []

    def observe(label, triggered, details):
        if triggered:
            bad.append(label)
        print(f"[{'触发反例' if triggered else '未触发'}] {label} | {details}")

    # 只改变候选输出，直接复用原评分器和原样本 gold。
    def score(case, texts):
        directory, = (root / "benchmarks/traces").glob(case + "_*")
        gold = json.loads((directory / "gold.json").read_text(encoding="utf-8"))
        items = [dict(delivery_id=f"out-{i}", status="delivered", route="notify",
                      matter_key="unknown", matter_rev=1, policy_rev=1, owner="demo-user",
                      trigger_ready_ms=2200, created_ms=2300, delivered_ms=3000,
                      evidence_refs=[], content=s) for i, s in enumerate(texts)]
        return _evaluate_run(
            trace_id=case, policy_mode="matter", concurrency=1, model_id="diagnostic",
            runtime=SimpleNamespace(metrics=RuntimeMetrics(policy_name="matter", concurrency=1)),
            gateway=SimpleNamespace(stats=SimpleNamespace(preemptions_triggered=0)),
            usages=[], outbox=items, gold=gold, perception_results=[])

    for case, texts in [
        ("s1", ["组会改到 09:30，在 302 会议室。"]),
        ("s6", ["PR 412 的 CI 全部通过。", "B12 已作废，请到 C05 登机。"]),
    ]:
        r = score(case, texts)
        observe(case + " 错误事实仍获满分", r.critical_recall == 1 and r.false_interruptions == 0,
                f"输入 {texts}，召回 {r.critical_recall:.0%}，误扰 {r.false_interruptions}")

    combined = ["导师要求十一点前邮件交消融实验对比表。OmniDesk 的 postgres 容器已退出。"
                "顺丰冷链到北邮西门，半小时内取。一面改至 16:00。组会取消，今晚线上交实验周报。"]
    r = score("s5", combined)
    observe("一条通知写全五件事却只能认领一项", r.critical_recall < 1,
            f"只测合并计数，不判断是否允许合并，原评分器召回 {r.critical_recall:.0%}")

    # 这是反例分数构造，并非用来估计真实失误概率。
    cal = ConformalWakeGate().calibrate_from_labeled_scores([(0.01, True)], alpha=0.03)
    observe("正例很少时阈值下限误杀", cal.empirical_fnr > cal.alpha,
            f"一个分数 0.01 的正例，阈值 {cal.tau_alpha}，样本内漏报 {cal.empirical_fnr:.0%}")
    engine = PolicyEngine()
    engine.apply_chat_customization("只提醒我 GitHub CI 失败，其他群消息晚点汇总", now_ms=10)
    delta = MatterDelta(event_id="c", matter_key="ci:pr-202", rev=1,
                        change_kind=ChangeKind.CREATED, changed_fields={}, previous_summary="",
                        new_summary="GitHub PR 202 的 CI 全部通过。", evidence_ref="c", event_time_ms=20,
                        ready_time_ms=20, scope="team", kind_tag="topic.ast")
    route, _ = engine.decide_route(delta, 30)
    observe("只提醒失败却提醒成功", route == ActionRoute.NOTIFY, f"规则解析默认路径，实际动作 {route.value}")

    class Fixed:
        concurrency = 1

        def __init__(self, ops=()):
            self.ops = list(ops)
            self.prompt = None

        async def execute(self, req, **kwargs):
            self.prompt = req.user_prompt
            u = UsageRecord("probe", req.request_id, 1, req.purpose, req.lane, "stub", 0, 0, 0, 0, 1, 2)
            return SimpleNamespace(text=json.dumps({"operations": self.ops}), usage=u)

    def env(eid, text, t):
        return SignalEnvelope(eid, "office", Modality.TEXT, text, t, 300, 310, evidence_ref=eid)

    def op(kind, loc, title="排练", key="task:one"):
        return dict(op=kind, title=title, location=loc, scheduled_time="", matter_key=key,
                    urgency="normal", notify_text=title + ("取消" if kind == "cancel" else "地点 " + loc))

    async def exercise():
        # 用同一初始事项和提问，捕获实际发送给模型的用户提示。
        prompts, taus = {}, {}
        for mode, alpha in [("direct", 0.03), ("window", 0.03), ("matter", 0.03), ("matter", 0.20)]:
            store = SQLiteStore(":memory:")
            try:
                stub = Fixed()
                initial = MatterState("meeting:one", "demo-user", "office", "排练",
                                      location="J731", summary="排练地点 J731")
                runtime = PersonalAgentRuntime(
                    policy_mode=mode, gateway=stub, store=store, now_ms_fn=lambda: 0,
                    initial_matters=[initial], conformal_alpha=alpha)
                if mode == "matter":
                    taus[alpha] = runtime.wake_gate.tau_alpha
                await runtime.handle_chat(ChatTurn("q", 0, "排练地点在哪里？"))
                prompts[mode] = "J731" in stub.prompt
            finally:
                store.close()
        observe("基线问答缺少同一初始事实", len(set(prompts.values())) > 1,
                f"提示携带 J731 的情况 {prompts}")
        observe("仅更改 alpha 未改变初始门槛", len(set(taus.values())) == 1,
                f"alpha 对应初始门槛 {taus}，正式实验需另核是否加载校准产物")

        async def apply(batch, ops):
            m = MatterState("task:one", "demo-user", "office", "排练", location="A",
                            summary="排练地点 A", last_event_time_ms=150)
            await extract_universal_matter_ops(gateway=Fixed(ops), trace_id="probe", req_id="1",
                batch=batch, matters={m.matter_key: m}, active_rule=PolicyRule(1))
            return m

        a = await apply([env("old", "排练地点为 B", 100), env("other", "晚餐地点为 C", 200)],
                        [op("upsert", "B"), op("upsert", "C", "晚餐", "task:other")])
        observe("同批无关新事件让旧地点覆盖较新状态", a.location != "A",
                f"原 A@150，输入 B@100 和无关 C@200，得到 {a.location}@{a.last_event_time_ms}")
        b = await apply([env("cancel", "排练取消", 200), env("new", "重新确认排练在 D", 250)],
                        [op("cancel", ""), op("upsert", "D")])
        observe("同一事项取消后明确重开，取消仍覆盖重开",
                b.status != "active" or b.location != "D", f"预期 active D，得到 {b.status} {b.location}")

        # 固定 SQLite 输出路径，模拟用户重复跑同一条评测。用 mock 调用计数识别历史账单。
        from unittest.mock import patch
        from pa.model import MockLowConcurrencyBackend
        original = MockLowConcurrencyBackend.generate
        calls = []

        async def counted(self, *args, **kwargs):
            calls.append(1)
            return await original(self, *args, **kwargs)

        with TemporaryDirectory() as td, patch.object(MockLowConcurrencyBackend, "generate", counted):
            async def replay_once():
                calls.clear()
                batch = [env("fixed", "【导师私聊】十一点前把消融实验对比表发我邮箱，开会急用", 100)]
                report = await run_replay(
                    trace_dir=td, policy_mode="matter", speedup=50, backend_kind="mock",
                    db_path=str(Path(td) / "probe.sqlite3"),
                    preloaded_bundle=({"trace_id": "repeat-check"}, batch, [], {}, []))
                return len(calls), report.llm_calls_total, report.delivered_notify_count
            first = await replay_once()
            second = await replay_once()
            observe("复用数据库后旧账进入本轮统计", second[0] != second[1],
                    f"格式为（模型实际调用、报告调用、报告提醒），首轮 {first}，第二轮 {second}")

    asyncio.run(exercise())
    print(f"触发 {len(bad)} 项。结果只说明上述构造与实现的行为，不代表真实模型的错误率。")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
