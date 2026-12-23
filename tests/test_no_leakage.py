"""Check production prompts and the boundary between visible aliases and local evidence."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pa import perception, semantic
from pa.reducer import MatterReducer
from pa.schema import Modality, PolicyRule, SignalEnvelope


def test_no_benchmark_literals():
    assert perception.WHISPER_INITIAL_PROMPT == ""
    root = Path(__file__).resolve().parents[1] / "src" / "pa"
    banned = ("CA1502", "C05", "B12", "pr-412", "PR #412", "omnidesk-postgres",
              "顺丰冷链", "gpu-node3", "3090", "302会议室", "201会议室", "消融实验对比表")
    for module in ("perception", "wake_gate", "policy", "reducer", "semantic"):
        source = (root / f"{module}.py").read_text().lower()
        assert not [word for word in banned if word.lower() in source], module
    prompts = semantic.SEMANTIC_EXTRACTOR_SYSTEM_PROMPT + semantic.POLICY_COMPILER_SYSTEM_PROMPT
    for word in ("CI", "GitHub", "航班", "登机口", "组会", "面试", "服务器"):
        assert word not in prompts


@pytest.mark.parametrize("prompt", ["", "   ", "自选词"])
def test_whisper_prompt_is_opt_in(monkeypatch, prompt):
    run = Mock(return_value=SimpleNamespace(stdout="语音"))
    monkeypatch.setattr(perception, "compute_wav_rms", lambda _: 100)
    monkeypatch.setattr(perception.shutil, "which", lambda _: "whisper-cli")
    monkeypatch.setattr(perception.subprocess, "run", run)
    path = Path(__file__)
    pipeline = perception.MultimodalPerceptionPipeline(whisper_model_path=path, whisper_prompt=prompt)
    env = SignalEnvelope("sound", "mic", Modality.AUDIO, "", 0, 0, 0, evidence_ref=path.name)
    pipeline.process_envelope(env, path.parent)
    args = run.call_args.args[0]
    if prompt.strip():
        assert args[-2:] == ["--prompt", prompt]
    else:
        assert "--prompt" not in args


def test_semantic_aliases_round_trip_without_leaking_evidence():
    batch = [
        SignalEnvelope("raw-secret-one", "chat", Modality.TEXT, "确认日期", 30, 35, 40,
                       evidence_ref="media/private.png"),
        SignalEnvelope("raw-secret-two", "mic", Modality.AUDIO, "确认地点", 25, 35, 50,
                       evidence_ref="media/private.wav", metadata={"opaque_event_id": "ev#105"}),
    ]

    class Capture:
        async def execute(self, req, **kwargs):
            assert "ev#001" in req.user_prompt and "ev#105" in req.user_prompt
            assert "确认日期" in req.user_prompt
            for e in batch:
                assert e.event_id not in req.user_prompt
                assert Path(e.evidence_ref).name not in req.user_prompt
            op = dict(op="upsert", matter_key="task:one", title="活动",
                      source_event_ids=["ev#001", "ev#105"])
            return SimpleNamespace(text=json.dumps({"operations": [op]}))

    reducer = MatterReducer()
    [(delta, _)] = asyncio.run(semantic.extract_universal_matter_ops(
        Capture(), "trace", "request", batch, reducer.matters, PolicyRule(1)
    ))
    assert delta.source_event_ids == [e.event_id for e in batch]
    assert delta.evidence_refs == [e.evidence_ref for e in batch]
    assert (delta.event_time_ms, delta.ready_time_ms) == (30, 50)
    assert reducer.matters[delta.matter_key].evidence_refs == delta.evidence_refs
    assert "media/" not in reducer.active_working_set_summary()
