"""Regression tests for CRC, routing and versioned matter updates, independent of replay data."""

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from pa import wake_gate
from pa.perception import _clean_asr_text
from pa.policy import PolicyEngine
from pa.reducer import MatterReducer, extract_location, extract_times, select_effective_time
from pa.schema import ActionRoute, ChangeKind, MatterDelta, MatterState, Modality, PolicyRule, SignalEnvelope
from pa.semantic import compile_policy_ast_via_llm, extract_universal_matter_ops
from pa.wake_gate import ConformalWakeGate, WakeAction


def env(eid, text, t, **kwargs):
    return SignalEnvelope(eid, "office", Modality.TEXT, text, t, t, t + 10, evidence_ref=eid, **kwargs)


def test_asr_script_and_ascii_code_boundaries():
    raw = "麻煩將選項轉為Y-78號，檢驗碼為T-007，風聲與鈴聲 [音樂] XY-78 Y-7890 Y-78A"
    assert _clean_asr_text(raw) == "麻烦将选项转为Y78号，检验码为T007，风声与铃声  XY-78 Y-7890 Y-78A"


def test_spoken_and_numeric_times_use_preceding_period():
    assert extract_times("六点四十，十八點四十五分，下午六点四十") == ["06:40", "18:45", "18:40"]
    assert extract_times("上午2:30，下午02:30，晚上七点零五分，上午九点半") == [
        "02:30", "14:30", "19:05", "09:30",
    ]
    assert extract_times("记录09:30:12，PM 1:05，12:00，晚上8点半") == ["13:05", "12:00", "20:30"]
    assert select_effective_time("下午两点改到 2:30") == "14:30"


@pytest.mark.parametrize(("text", "location"), [
    ("请前往 87 诊室", "87诊室"), ("走到 709 室", "709室"),
    ("站台已变更为 T8", "T8"), ("检票口最终改为R70", "R70"), ("登机口恢复为Y45", "Y45"),
    ("取件门店迁至水岸西路店，凭证办理", "水岸西路店"), ("地点确认在星光A座", "星光A座"),
    ("移至河滨广场集合", "河滨广场"), ("改到秋山馆举行", "秋山馆"),
    ("改到14:30", None), ("改至下午", None), ("位置定在下午六点四十", None),
    ("改到明天下午", None), ("地点改至文体楼405室", "文体楼405室"),
])
def test_spatial_values_exclude_times(text, location):
    assert extract_location(text) == location


def test_structural_binding_verbs_in_gate():
    for verb in ("移至", "迁至", "确认在", "定在", "定于", "设在", "更新为"):
        assert ConformalWakeGate(tau_alpha=0).extract_features(env("a", verb, 1), {}).polarity_shift > 0


@pytest.mark.parametrize("scores", [[], [(0.0, False)], [(0.01, True)]])
def test_crc_insufficient_positives_pass_all(scores):
    gate = ConformalWakeGate()
    result = gate.calibrate_from_labeled_scores(scores, alpha=0.03)
    assert result.tau_alpha == gate.tau_drop == result.empirical_fnr == 0.0
    assert result.pass_all_fallback and not result.theoretical_bound_valid
    assert result.overall_wake_suppression_rate == 0.0


def test_crc_strict_threshold_rates_and_artifact(tmp_path, monkeypatch):
    scores = [(i / 100, True) for i in range(1, 61)] + [(0.01, False), (0.03, False)]
    gate = ConformalWakeGate()
    result = gate.calibrate_from_labeled_scores(scores, 0.05, "data", "cfg")
    assert result.theoretical_bound_valid and not result.pass_all_fallback
    assert result.tau_alpha == gate.tau_drop == 0.03
    assert result.empirical_fnr == result.permanent_drop_fnr == 2 / 60
    assert result.true_negative_filter_rate == 0.5
    assert result.empirical_suppression_rate == result.overall_wake_suppression_rate == 3 / 62
    assert (result.dataset_hash, result.config_hash) == ("data", "cfg")
    tied = gate.calibrate_from_labeled_scores([(0.03, True)] * 60, 0.05)
    assert tied.tau_alpha == 0.03 and tied.permanent_drop_fnr == 0
    with pytest.raises(ValueError):
        gate.calibrate_from_labeled_scores(scores, 1.0)

    path = tmp_path / "calibration.json"
    wake_gate.save_calibration_artifact(path, scores, (0.05,), "data", {"config_hash": "cfg"})
    artifact = wake_gate.load_calibration_artifact(path)
    assert artifact["dataset_hash"] == "data"
    assert list(map(tuple, artifact["labeled_scores"])) == scores
    loaded = ConformalWakeGate.from_artifact_or_default(alpha=0.1, artifact_path=path)
    assert loaded.tau_drop == 0.06
    assert loaded.calibration_source.startswith("artifact:")
    monkeypatch.setattr(wake_gate, "DEFAULT_CALIBRATION_ARTIFACT", path)
    assert ConformalWakeGate(alpha=0.2).tau_alpha == 0.12
    assert ConformalWakeGate(tau_alpha=0.4).calibration_source == "fixed_manual"


def test_alpha_affects_builtin_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(wake_gate, "DEFAULT_CALIBRATION_ARTIFACT", tmp_path / "absent.json")
    low = ConformalWakeGate(alpha=0.03)
    high = ConformalWakeGate(alpha=0.20)
    assert low.calibration_source == "builtin_reference"
    assert low.tau_alpha < high.tau_alpha


def test_deferral_is_independent_of_drop_and_urgent_hints(monkeypatch):
    gate = ConformalWakeGate(tau_alpha=0.25)
    monkeypatch.setattr(gate, "score_features", lambda _: 0.25)
    item = env("item", "普通消息", 1)
    idle = gate.decide(item, {}, utilization_rho=0.1)
    busy = gate.decide(item, {}, utilization_rho=1.8)
    assert idle.tau_alpha == busy.tau_alpha == gate.tau_drop == 0.25
    assert idle.action == WakeAction.WAKE_NOW
    assert busy.action == WakeAction.DEFER_DIGEST
    assert busy.tau_effective == pytest.approx(0.25 + 0.28 * (1.8 - 0.75))
    for text in ("紧急告警", "改到明天"):
        assert gate.decide(env("critical", text, 2), {}, 1.8).action == WakeAction.WAKE_NOW
    item.urgent_hint = True
    assert gate.decide(item, {}, 1.8).action == WakeAction.WAKE_NOW
    assert gate.decide(item, {}, 1.8, use_urgent_hint=False).action == WakeAction.DEFER_DIGEST
    gate.use_urgent_hint = False
    assert gate.extract_features(item, {}).alert_severity == 0
    assert gate.decide(item, {}, 1.8).action == WakeAction.DEFER_DIGEST
    gate.enable_load_modulation = False
    assert gate.decide(item, {}, 1.8).action == WakeAction.WAKE_NOW
    monkeypatch.setattr(gate, "score_features", lambda _: 0.24)
    assert gate.decide(item, {}, 1.8).action == WakeAction.DROP_NOISE


def route(engine, summary, kind=ChangeKind.CREATED, tag="topic.ast"):
    delta = MatterDelta("c", "ci:pr-202", 1, kind, {}, "", summary, "c", 20, 20, "team", tag)
    return engine.decide_route(delta, 30)[0]


def test_default_routing_and_compound_topics():
    engine = PolicyEngine()
    assert route(engine, "周末读物", tag="chat.general") == ActionRoute.DIGEST
    for tag in ("meeting.created", "urgent.task", "incident.alert"):
        assert route(engine, "新事项", tag=tag) == ActionRoute.NOTIFY
    assert route(PolicyEngine(PolicyRule(1, default_action=ActionRoute.IGNORE)), "新事项",
                 tag="meeting.created") == ActionRoute.IGNORE
    engine.apply_chat_customization("只提醒我社区市集变动", 10)
    assert route(engine, "市集地点已确定") == ActionRoute.NOTIFY
    engine.apply_chat_customization("只提醒我批量归档失败", 10)
    assert route(engine, "归档任务失败") == ActionRoute.NOTIFY
    assert route(engine, "归档任务成功") == ActionRoute.DIGEST
    assert route(engine, "批量程序失败") == ActionRoute.DIGEST
    engine.apply_chat_customization("只提醒我社区市集", 10)
    assert route(engine, "社区新开市集") == ActionRoute.NOTIFY
    assert route(engine, "市集开张") == ActionRoute.DIGEST


def test_tracked_identifiers_and_titles_take_precedence_without_cross_binding():
    items = [
        MatterState("trip:xq791", "user", "a", "晨间行程"),
        MatterState("task:parcel", "user", "a", "书画工坊取件提醒"),
        MatterState("task:desk", "user", "a", "书画工坊前台"),
    ]
    reducer = MatterReducer(items)
    first = reducer.apply(env("a", "请留意XQ791站台改为W67", 1))
    assert first.matter_key == "trip:xq791" and items[0].location == "W67"
    assert reducer.resolve_matter(env("b", "晨间行程XQ791和XQ792都要调整", 2))[0] != first.matter_key
    delta = reducer.apply(env("c", "消息中心 • 实时动态 | 书画工坊 | 取件门店移至长乐街店", 3))
    assert delta.matter_key == "task:parcel" and delta.kind_tag.startswith("meeting.")
    assert items[1].location == "长乐街店"
    assert reducer.apply(env("d", "书画工坊取件更正，地点定在青山路店", 4)).matter_key == delta.matter_key
    assert items[1].location == "青山路店"


def test_conflicting_and_ambiguous_codes_do_not_back_reference_an_unrelated_schedule():
    original = MatterState("meeting:wx751", "user", "work", "WX751班次")
    reducer = MatterReducer([original])
    for text in ("WX752取消", "WX751与WX7510都取消", "AWX751B地点改为东门"):
        assert reducer.resolve_matter(env("a", text, 1))[0] != original.matter_key
    other = MatterState("trip:next", "user", "work", "候补WX751")
    reducer = MatterReducer([original, other])
    assert reducer.apply(env("b", "WX751取消", 2)).needs_model_disambiguation
    assert original.status == other.status == "active"
    reducer = MatterReducer()
    first = reducer.apply(env("c", "HJ673列车 10:30", 3))
    mixed = reducer.apply(env("d", "HJ673列车和HJ674列车都取消", 4))
    assert mixed.change_kind == ChangeKind.CONFLICT
    assert reducer.matters[first.matter_key].status == "active"


def test_only_explicit_time_change_can_back_reference_the_single_meeting():
    reducer = MatterReducer()
    first = reducer.apply(env("a", "讨论会时间定在下午一点半", 1))
    unrelated = reducer.apply(env("b", "读者来稿截止到下午五点", 2))
    assert unrelated.kind_tag == "chat.general"
    assert reducer.apply(env("c", "从13:30改到下午2:10", 3)).matter_key == first.matter_key
    assert reducer.matters[first.matter_key].scheduled_time == "14:10"


def test_generic_schedule_reference_scoped_and_distinct_prefixes():
    reducer = MatterReducer()
    frame = env("a", "消息中心 • 实时动态 | 松林设计一面提醒 13:00", 1, scope="work")
    frame.modality = Modality.IMAGE
    first = reducer.apply(frame)
    second = reducer.apply(env("b", "橙子贸易一面 10:30", 2, scope="other"))
    assert first.matter_key != second.matter_key
    assert reducer.matters[first.matter_key].title == "松林设计一面"
    voice = env("c", "您的面试推迟到下午一点四十", 3, scope="work")
    voice.modality = Modality.AUDIO
    assert reducer.apply(voice).matter_key == first.matter_key
    assert reducer.matters[first.matter_key].scheduled_time == "13:40"
    assert reducer.matters[second.matter_key].scheduled_time == "10:30"


def test_new_assignments_and_cancellation_instructions():
    reducer = MatterReducer()
    move = reducer.apply(env("a", "读书小队移至西湖亭集合", 1))
    assert move.kind_tag == "meeting.created" and reducer.matters[move.matter_key].location == "西湖亭"
    new = reducer.apply(env("b", "写作工作坊定于晚上七点", 2))
    assert reducer.matters[new.matter_key].scheduled_time == "19:00"
    cancel = reducer.apply(env("c", "写作工作坊已取消，请在线办理退款", 3))
    assert cancel.change_kind == ChangeKind.CANCELLED and "办理退款" in cancel.new_summary
    assert reducer.matters[new.matter_key].summary == cancel.new_summary
    assert reducer.apply(env("d", "务必尽快提交收据", 4)).kind_tag == "urgent.task"


def test_cancellation_followup_and_tracked_urgent_instructions():
    task = MatterState("task:lease", "user", "office", "借用登记")
    reducer = MatterReducer([task])
    urgent = reducer.apply(env("a", "借用登记请半小时内出示凭据", 1))
    assert urgent.urgent and "出示凭据" in task.summary
    reducer.apply(env("b", "取消", 2, metadata={"matter_key": task.matter_key}))
    assert task.summary == "借用登记 已取消"
    followup = reducer.apply(env("c", "借用登记取消，请凭原单退费", 3))
    assert "原单退费" in followup.new_summary and task.status == "cancelled"
    assert reducer.apply(env("d", "借用登记取消", 4)).change_kind == ChangeKind.UNCHANGED
    assert "原单退费" in task.summary


def test_only_failure_matches_even_with_focus():
    engine = PolicyEngine()
    rule = engine.apply_chat_customization("只提醒我 GitHub CI 失败，其他群消息晚点汇总", now_ms=10)
    assert rule.exceptions[0].required_polarity == "failure"
    assert route(engine, "GitHub PR 202 的 CI 全部通过。") == ActionRoute.DIGEST
    assert route(engine, "GitHub PR 412 的 CI 构建失败。") == ActionRoute.NOTIFY
    assert route(engine, "CI 无异常", tag="urgent.semantic") == ActionRoute.DIGEST
    assert route(engine, "CI 未失败") == ActionRoute.DIGEST
    assert route(engine, "CI 未全部通过，仍有错误") == ActionRoute.NOTIFY


@pytest.mark.parametrize(("instruction", "yes", "no"), [
    ("构建成功时提醒我", "构建成功", "构建失败"),
    ("会议取消时提醒", "会议取消了", "会议改期"),
    ("只提醒服务器报错/故障/异常", "服务器出现错误", "服务器已恢复正常"),
    ("忽略香山徒步，保留航班", "航班有变化", "香山徒步"),
    ("不要提醒拼单", None, "拼单加急"),
])
def test_conditions_and_exclusions(instruction, yes, no):
    engine = PolicyEngine()
    engine.apply_chat_customization(instruction, 10)
    if yes:
        assert route(engine, yes) == ActionRoute.NOTIFY
    assert route(engine, no) in (ActionRoute.IGNORE, ActionRoute.DIGEST)


class Fixed:
    def __init__(self, response):
        self.text = response if isinstance(response, str) else json.dumps(response)

    async def execute(self, req, **kwargs):
        return SimpleNamespace(text=self.text)


def test_policy_ast_keeps_condition_and_exclusions():
    gateway = Fixed(dict(default_route="digest", notify_topics=["GitHub CI"], ttl_minutes=30,
                         condition_polarity="failure", excluded_topics=["归档"], allow_critical_override=True))
    rule = asyncio.run(compile_policy_ast_via_llm(gateway, "trace", "req", "只提醒我 GitHub CI 失败", 2, 10))
    engine = PolicyEngine(rule)
    assert rule.exceptions[0].required_polarity == "failure"
    assert route(engine, "CI 全部通过") == ActionRoute.DIGEST
    assert route(engine, "CI error") == ActionRoute.NOTIFY
    assert route(engine, "归档 CI error") != ActionRoute.NOTIFY


def op(kind, loc, title="排练", key="task:one", **kwargs):
    return dict(op=kind, title=title, location=loc, scheduled_time="", matter_key=key,
                urgency="normal", notify_text=title + ("取消" if kind == "cancel" else "地点 " + loc), **kwargs)


def initial():
    state = MatterState("task:one", "demo-user", "office", "排练", location="A",
                        summary="排练地点 A", last_event_time_ms=150)
    return {state.matter_key: state}


def extract(batch, ops, matters, stats=None):
    gateway = Fixed({"operations": ops}) if isinstance(ops, list) else ops
    result = asyncio.run(extract_universal_matter_ops(
        gateway, "probe", "request", batch, matters, PolicyRule(1), stats_out=stats
    ))
    return [d for d, _ in result]


def test_independent_watermarks_without_source_ids():
    matters = initial()
    stats = {}
    batch = [env("old", "排练地点为 B", 100), env("other", "晚餐地点为 C", 200)]
    deltas = extract(batch, [op("upsert", "B"), op("upsert", "C", "晚餐", "task:other")], matters, stats)
    assert deltas[0].change_kind == ChangeKind.STALE_IGNORED and stats["stale_ignored"] == 1
    assert [(d.event_time_ms, d.ready_time_ms, d.evidence_refs) for d in deltas] == [
        (100, 110, ["old"]), (200, 210, ["other"])]
    assert (matters["task:one"].location, matters["task:one"].last_event_time_ms) == ("A", 150)
    assert (matters["task:other"].location, matters["task:other"].last_event_time_ms) == ("C", 200)


def test_cancel_then_reopen_without_source_ids():
    matters = initial()
    batch = [env("cancel", "排练取消", 200), env("new", "重新确认排练在 D", 250)]
    deltas = extract(batch, [op("cancel", ""), op("upsert", "D")], matters)
    assert [d.change_kind for d in deltas] == [ChangeKind.CANCELLED, ChangeKind.REOPENED]
    state = matters["task:one"]
    assert (state.status, state.location, state.rev, state.last_event_time_ms) == ("active", "D", 3, 250)
    reducer = MatterReducer(list(initial().values()))
    assert reducer.apply(batch[0]).change_kind == ChangeKind.CANCELLED
    assert reducer.apply(batch[1]).change_kind == ChangeKind.REOPENED
    assert reducer.matters["task:one"].location == "D"


def test_explicit_sources_drive_chronology_and_history():
    matters = initial()
    batch = [env("new", "恢复原地", 250), env("old", "临时变更", 200)]
    ops = [op("upsert", "A", source_event_ids=["ev#001"]), op("upsert", "B", source_event_ids=["old"])]
    deltas = extract(batch, ops, matters)
    assert [(d.rev, d.change_kind, d.source_event_ids) for d in deltas] == [
        (2, ChangeKind.UPDATED, ["old"]), (3, ChangeKind.REVERTED, ["new"])]
    assert matters["task:one"].location == "A"
    assert not matters["task:one"].history_times


def test_five_independent_signals_are_sliced():
    sizes = []

    class Echo:
        async def execute(self, req, **kwargs):
            ids = re.findall(r"id=(ev#\d+).*?事项(\d+)", req.user_prompt)
            sizes.append(len(ids))
            ops = [op("upsert", "", f"事项{i}", f"task:{i}", source_event_ids=[alias]) for alias, i in ids]
            return SimpleNamespace(text=json.dumps({"operations": ops}))

    batch = [env(f"raw-{i}", f"事项{i}", 100) for i in range(5)]
    matters = {}
    deltas = extract(batch, Echo(), matters)
    assert sizes == [3, 2]
    assert [d.source_event_ids for d in deltas] == [[e.event_id] for e in batch]
    assert set(matters) == {f"task:{i}" for i in range(5)}


@pytest.mark.parametrize(("response", "reason"), [
    ("not json", "parse_error"), ('{"operations":[{"op":', "truncated_json"),
    ({"operations": [{"op": "noop"}]}, "explicit_noop"),
    ({"operations": [op("upsert", "A")]}, "unchanged"),
])
def test_diagnostics(response, reason):
    stats = {}
    extract([env("one", "排练地点 A", 200)], Fixed(response), initial(), stats)
    assert stats[reason] == 1


def test_qualified_interviews_do_not_collide():
    reducer = MatterReducer()
    a = reducer.apply(env("a", "星海科技一面 10:00", 1))
    b = reducer.apply(env("b", "云智科技一面 10:00", 1))
    assert a.matter_key != b.matter_key
    assert reducer.apply(env("c", "星海科技一面改到 11:00", 2)).matter_key == a.matter_key
    assert reducer.matters[b.matter_key].scheduled_time == "10:00"
    assert reducer.apply(env("d", "一面改期到 12:00", 3)).needs_model_disambiguation
    assert reducer.matters[a.matter_key].scheduled_time == "11:00"


def test_equal_timestamps_follow_batch_then_operation_order():
    matters = initial()
    batch = [env("a", "排练取消", 200), env("b", "排练恢复", 200)]
    ops = [
        op("reopen", "D", source_event_ids=["ev#002"]),
        op("upsert", "E", source_event_ids=["ev#002"]),
        op("cancel", "", source_event_ids=["ev#001"]),
    ]
    deltas = extract(batch, ops, matters)
    assert [d.change_kind for d in deltas] == [ChangeKind.CANCELLED, ChangeKind.REOPENED, ChangeKind.UPDATED]
    assert [d.rev for d in deltas] == [2, 3, 4]
    assert matters["task:one"].location == "E"


def test_unresolved_sources_and_conflicts_do_not_guess_or_notify():
    stats = {}
    matters = initial()
    batch = [env("one", "排练", 200), env("two", "排练", 210)]
    ops = [op("upsert", "B"), op("upsert", "C", source_event_ids=["ev#404"]),
           op("conflict", "", source_event_ids=["ev#001", "ev#002"])]
    [delta] = extract(batch, ops, matters, stats)
    assert stats["unresolved_source"] == 2
    assert delta.needs_model_disambiguation and delta.change_kind == ChangeKind.CONFLICT
    assert (matters["task:one"].rev, matters["task:one"].location) == (1, "A")
    assert PolicyEngine().decide_route(delta, 300)[0] != ActionRoute.NOTIFY


def test_retracted_location_is_not_a_new_value_for_earlier_operation():
    matters = initial()
    batch = [env("one", "排练地点为 B", 200), env("two", "排练地点 B 作废，恢复为 A", 250)]
    deltas = extract(batch, [op("revert", "A"), op("upsert", "B")], matters)
    assert [(d.event_id, d.change_kind) for d in deltas] == [
        ("one", ChangeKind.UPDATED), ("two", ChangeKind.REVERTED)]
    assert matters["task:one"].rev == 3


def test_explicit_key_and_new_location_can_reopen_a_cancelled_task():
    reducer = MatterReducer(list(initial().values()))
    metadata = {"matter_key": "task:one"}
    reducer.apply(env("cancel", "取消", 200, metadata=metadata))
    delta = reducer.apply(env("new", "地点为 D", 250, metadata=metadata))
    assert delta.change_kind == ChangeKind.REOPENED
    assert reducer.matters["task:one"].location == "D"
    assert reducer.apply(env("late", "取消", 210, metadata=metadata)).change_kind == ChangeKind.STALE_IGNORED


def test_alert_subjects_and_custom_aliases():
    reducer = MatterReducer(domain_aliases=[("meeting:custom", "演出", ("专场",))])
    a = reducer.apply(env("a", "process exited", 100, subject="Service alpha"))
    b = reducer.apply(env("b", "process exited", 100, subject="Service beta"))
    assert a.matter_key.startswith("incident:") and a.matter_key != b.matter_key
    assert reducer.apply(env("c", "材料加急", 120)).matter_key.startswith("urgent:")
    assert reducer.apply(env("d", "专场改到 15:00", 130)).matter_key == "meeting:custom"


def test_schedule_revert_preserves_history_and_ttl():
    meeting = MatterState("meeting:one", "user", "team", "组会", scheduled_time="10:00")
    reducer = MatterReducer([meeting])
    engine = PolicyEngine()
    rule = engine.apply_chat_customization("接下来半小时，只提醒我组会变动，其他群消息晚点汇总", 0)
    delta = reducer.apply(env("a", "周一组会改到 09:30", 100))
    assert delta.change_kind == ChangeKind.UPDATED and delta.matter_key == meeting.matter_key
    assert engine.decide_route(delta, 200)[0] == ActionRoute.NOTIFY
    assert engine.active_rule(1_800_001).policy_rev < rule.policy_rev
    assert reducer.apply(env("b", "今天组会改到 09:30", 200)).change_kind == ChangeKind.UNCHANGED
    assert reducer.apply(env("c", "刚才九点半那条通知作废，上午那个会还是十点开", 500)).change_kind == ChangeKind.REVERTED
    assert meeting.rev == 3 and meeting.scheduled_time == "10:00"


def test_gate_real_feature_ablation_keeps_severity():
    gate = ConformalWakeGate(tau_alpha=0.30, use_urgent_hint=False)
    item = env("marginal", "普通", 10, urgent_hint=True)
    idle = gate.decide(item, {}, 0.1)
    gate.reset_stream_state()
    busy = gate.decide(item, {}, 1.8)
    assert idle.score == busy.score
    assert idle.action == WakeAction.WAKE_NOW and busy.action == WakeAction.DEFER_DIGEST
    assert busy.features.alert_severity == 0 and busy.tau_alpha <= busy.score < busy.tau_defer
    alert = gate.decide(env("alert", "紧急告警", 11), {}, 1.8)
    assert alert.action == WakeAction.WAKE_NOW and alert.features.alert_severity >= 0.55


def test_excluded_topics_override_urgent_but_allow_specific_exception():
    engine = PolicyEngine()
    rule = engine.apply_chat_customization("忽略拼单，保留拼单退款", 10)
    assert rule.excluded_keywords == ["拼单"]
    assert route(engine, "拼单提醒", tag="urgent.task") == ActionRoute.IGNORE
    assert route(engine, "拼单退款提醒") == ActionRoute.NOTIFY
    rule = engine.apply_chat_customization("不要提醒拼单", 20)
    assert rule.excluded_keywords == ["拼单"]
    assert route(engine, "拼单", tag="urgent.task") == ActionRoute.IGNORE


def test_malformed_operation_does_not_mask_valid_sibling():
    stats = {}
    malformed = op("upsert", "B")
    malformed["location"] = 42
    batch = [env("one", "排练在 D", 300)]
    [delta] = extract(batch, [malformed, op("upsert", "D")], initial(), stats)
    assert stats["parse_error"] == 1
    assert delta.changed_fields["location"] == ("A", "D")


@pytest.mark.parametrize("duration,minutes", [("12小时", 720), ("21小时", 1260), ("130分钟", 130)])
def test_policy_uses_entire_numeric_duration(duration, minutes):
    from pa.policy import parse_policy_instruction

    assert parse_policy_instruction("免打扰" + duration, 1, 5).expires_at_ms == 5 + minutes * 60000


def test_location_after_day_period_and_spoken_time():
    assert extract_location("改到明天下午三点图书馆") == "图书馆"


@pytest.mark.parametrize("key,tag", [("incident:svc", "incident.alert"), ("urgent:svc", "urgent.task")])
def test_alert_updates_preserve_policy_kind(key, tag):
    reducer = MatterReducer()
    for t, text in enumerate(["进程异常", "正在重启"], 1):
        delta = reducer.apply(env(str(t), text, t, metadata={"matter_key": key}))
        assert delta.kind_tag == tag


@pytest.mark.parametrize("other,reason", [
    ({"op": "upsert", "title": "排练", "source_event_ids": ["ev#099"]}, "unresolved_source"),
    ({"op": "invalid", "source_event_ids": ["ev#002"]}, "parse_error"),
])
def test_semantic_noop_only_suppresses_its_own_fallback(other, reason):
    from pa.scheduler import PersonalAgentRuntime

    routed, reasons = [], {}
    noop = {"op": "noop", "source_event_ids": ["ev#001"]}
    runtime = SimpleNamespace(
        execute=Fixed({"operations": [noop, other]}).execute,
        reducer=MatterReducer(), policy_engine=PolicyEngine(),
        store=SimpleNamespace(run_id="test"), metrics=SimpleNamespace(semantic_graph_calls=0),
        _next_req_id=lambda _: "req", now_ms=lambda: 10, _route=routed.append,
        _record=lambda eid, phase, value: reasons.update({eid: value}),
    )
    batch = [env("a", "不用了", 1), env("b", "排练改到明天下午三点", 2)]
    asyncio.run(PersonalAgentRuntime._run_semantic_microbatch(runtime, batch))
    assert reasons == {"a": "explicit_noop", "b": reason}
    assert [delta.event_id for delta in routed] == ["b"]
