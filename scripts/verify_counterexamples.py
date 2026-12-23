#!/usr/bin/env python3
"""Fail closed on the original external probe and independent v2 regressions."""

from pathlib import Path
import subprocess
import sys

from pa.wake_gate import ConformalWakeGate, DEFAULT_CALIBRATION_ARTIFACT, load_calibration_artifact

ROOT = Path(__file__).resolve().parents[1]
PROBE = Path("/Users/xx/Downloads/check_pa_51.py")


def main():
    probe = subprocess.run([sys.executable, str(PROBE), "."], cwd=ROOT, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(probe.stdout, flush=True)
    if (probe.returncode or probe.stdout.count("[未触发]") != 10
            or "[触发反例]" in probe.stdout or "触发 0 项" not in probe.stdout):
        return 1

    artifact = load_calibration_artifact(DEFAULT_CALIBRATION_ARTIFACT)
    for alpha in (0.03, 0.2):
        gate = ConformalWakeGate(alpha=alpha)
        if (gate.calibration_source != "artifact:" + artifact["dataset_hash"]
                or gate.tau_drop != artifact["thresholds"][str(alpha)]
                or artifact["num_positives"] != 72):
            raise RuntimeError("Calibration mismatch. Run pa calibrate.")
    # Include the paired positive/negative tests for scoring, CRC, polarity,
    # causal history, isolation, redaction and recovery, plus real S12.
    checks = [
        "tests/test_store_and_evaluator.py", "tests/test_gate_state_policy.py", "tests/test_no_leakage.py",
        "tests/test_runtime.py::test_fair_context_aliases_digest_and_isolation",
        "tests/test_runtime.py::test_physical_gold_isolation",
        "tests/test_runtime.py::test_calibration_labels_held_out_and_required",
        "tests/test_runtime.py::test_prompt_privacy_and_real_gateway_reroute",
        "tests/test_runtime.py::test_window_exact_dedup_and_model_requested_digest",
        "tests/test_runtime.py::test_unrelated_chat_preempts_without_waiting_for_guided_extraction",
        "tests/test_runtime.py::test_s12_dependent_vs_independent_chat",
        "tests/test_runtime.py::test_version_aware_recovery_decisions_and_digest",
        "tests/test_runtime.py::test_runtime_recovery_never_publishes_partial",
        "tests/test_runtime.py::test_single_slot_stream_preemption_and_prefix_cache_resume",
    ]
    return subprocess.run([sys.executable, "-m", "pytest", "-q", *checks], cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
