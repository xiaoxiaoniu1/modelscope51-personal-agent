"""Regression tests for CRC, routing and versioned matter updates, independent of replay data."""

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from pa import wake_gate
from pa.policy import PolicyEngine
from pa.reducer import MatterReducer
from pa.schema import ActionRoute, ChangeKind, MatterDelta, MatterState, Modality, PolicyRule, SignalEnvelope
from pa.semantic import compile_policy_ast_via_llm, extract_universal_matter_ops
from pa.wake_gate import ConformalWakeGate, WakeAction


def env(eid, text, t, **kwargs):
    return SignalEnvelope(eid, "office", Modality.TEXT, text, t, t, t + 10, evidence_ref=eid, **kwargs)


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
