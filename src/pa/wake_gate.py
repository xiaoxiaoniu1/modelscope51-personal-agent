"""
Split-Conformal Risk-Controlled Adaptive Wake Gate (Upgrade 1).

Replaces brittle domain-keyword gates with a <0.5ms domain-agnostic structural & entity-graph
utility scorer calibrated via finite-sample Split Conformal Risk Control (CRC) and coupled
with real-time single-slot utilization `rho_t`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import deque
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from pa.schema import MatterState, Modality, SignalEnvelope

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CALIBRATION_ARTIFACT = REPO_ROOT / "benchmarks" / "calibration" / "wake_gate_calibration.json"
# Synthetic reference quantiles for offline use only. They carry no population risk guarantee.
_BUILTIN_REFERENCE = [(i / 100, True) for i in range(1, 100)]

_SHORT_ACK_RE = re.compile(
    r"^\s*(收到|好的|好滴|明白|了解|ok|okay|ack|thx|thanks|\+1|1+|👌|👍|收到谢谢|好的收到)[！!。.~～\s]*$",
    re.IGNORECASE,
)
_TEMPORAL_STRUCT_RE = re.compile(
    r"(\d{1,2}[:：]\d{2}|[八九十两三四五六七一二]{1,2}点半?|\d+\s*(分钟|小时|min|hr)|明天|今天|下午|上午|今晚|截止|deadline)",
    re.IGNORECASE,
)
_POLARITY_SHIFT_RE = re.compile(
    r"(改至|改到|改为|调整|推迟|提前|取消|作废|恢复|还是|换到|变更|移至|迁至|确认在|定在|定于|设在|更新为"
    r"|resched|cancel|revert|abort|fail|exited|oom|error|异常|故障|失败|重开)",
    re.IGNORECASE,
)
_ALERT_STRUCT_RE = re.compile(
    r"(紧急|告警|报错|警告|urgent|critical|error|failed|killed|9[0-9]%|100%|[!！]{1,}|【[^】]{2,8}】)",
    re.IGNORECASE,
)


class WakeAction(StrEnum):
    WAKE_NOW = "wake_now"          # Crosses effective threshold -> invoke semantic matter extractor / LLM
    DEFER_DIGEST = "defer_digest"  # Marginal utility during high slot load -> batch into deferred digest
    DROP_NOISE = "drop_noise"      # Below conformal risk threshold -> fold at 0 LLM token cost


@dataclass(slots=True)
class WakeFeatures:
    lexical_novelty: float
    length_norm: float
    temporal_density: float
    polarity_shift: float
    alert_severity: float
    active_graph_overlap: float
    ack_template_flag: float
    channel_authority: float

    def to_vector(self) -> tuple[float, ...]:
        return (
            self.lexical_novelty,
            self.length_norm,
            self.temporal_density,
            self.polarity_shift,
            self.alert_severity,
            self.active_graph_overlap,
            self.ack_template_flag,
            self.channel_authority,
        )


@dataclass(slots=True)
class ConformalCalibrationResult:
    alpha: float
    num_calibration: int
    num_positives: int
    tau_alpha: float
    empirical_fnr: float
    empirical_suppression_rate: float
    permanent_drop_fnr: float = 0.0
    true_negative_filter_rate: float = 0.0
    overall_wake_suppression_rate: float = 0.0
    pass_all_fallback: bool = False
    theoretical_bound_valid: bool = False
    dataset_hash: str = ""
    config_hash: str = ""


@dataclass(slots=True)
class WakeDecision:
    action: WakeAction
    score: float
    tau_alpha: float
    tau_effective: float
    utilization_rho: float
    features: WakeFeatures

    @property
    def tau_defer(self) -> float:
        return self.tau_effective


def _char_bigrams(text: str) -> set[str]:
    s = re.sub(r"\s+", "", text.lower())
    if not s:
        return set()
    if len(s) == 1:
        return {s}
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


class ConformalWakeGate:
    """CRC fixes the permanent drop threshold. Load only affects deferral."""

    # Calibrated feature weights (bias + 8 domain-agnostic structural/graph features)
    DEFAULT_BIAS = -2.15
    DEFAULT_WEIGHTS = (
        1.35,   # lexical_novelty
        1.40,   # length_norm
        1.85,   # temporal_density
        2.45,   # polarity_shift
        2.30,   # alert_severity
        1.65,   # active_graph_overlap
        -4.20,  # ack_template_flag (strong negative suppression for conversational acks)
        0.75,   # channel_authority
    )

    def __init__(
        self,
        alpha: float = 0.03,
        tau_alpha: float | None = None,
        rho_knee: float = 0.75,
        load_gamma: float = 0.28,
        window_size: int = 16,
        use_urgent_hint: bool = True,
        enable_load_modulation: bool = True,
        artifact_path: Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.use_urgent_hint = use_urgent_hint
        self.enable_load_modulation = enable_load_modulation
        if tau_alpha is not None:
            self.alpha = alpha
            self.tau_alpha = tau_alpha
            self.calibration_source = "fixed_manual"
        else:
            path = artifact_path or DEFAULT_CALIBRATION_ARTIFACT
            if path.is_file():
                artifact = load_calibration_artifact(path)
                dataset_hash = artifact.get("dataset_hash") or hashlib.sha256(
                    json.dumps(artifact["labeled_scores"]).encode()
                ).hexdigest()
                self.calibrate_from_labeled_scores(
                    artifact["labeled_scores"], alpha, dataset_hash, artifact.get("config_hash", ""),
                )
                self.calibration_source = f"artifact:{dataset_hash}"
            else:
                self.calibrate_from_labeled_scores(_BUILTIN_REFERENCE, alpha)
                self.calibration_source = "builtin_reference"
        self.rho_knee = rho_knee
        self.load_gamma = load_gamma
        self._recent_bigrams: deque[set[str]] = deque(maxlen=window_size)
        self.bias = self.DEFAULT_BIAS
        self.weights = self.DEFAULT_WEIGHTS

    @property
    def tau_drop(self) -> float:
        return self.tau_alpha

    @classmethod
    def from_artifact_or_default(
        cls, alpha: float = 0.03, artifact_path: Path | None = None, enabled: bool = True
    ) -> ConformalWakeGate:
        return cls(alpha=alpha, artifact_path=artifact_path, enabled=enabled)

    def reset_stream_state(self) -> None:
        self._recent_bigrams.clear()

    def extract_features(
        self,
        env: SignalEnvelope,
        active_matters: dict[str, MatterState],
        use_urgent_hint: bool = True,
    ) -> WakeFeatures:
        text = env.observed_text.strip()
        grams = _char_bigrams(text)

        if not text:
            return WakeFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)

        max_sim = max((_jaccard(grams, prev) for prev in self._recent_bigrams), default=0.0)
        novelty = max(0.0, 1.0 - max_sim)
        self._recent_bigrams.append(grams)

        length_norm = min(1.0, math.log1p(len(text)) / math.log1p(64.0))
        temporal_hits = len(_TEMPORAL_STRUCT_RE.findall(text))
        temporal_density = min(1.0, temporal_hits * 0.55)

        polarity_hits = len(_POLARITY_SHIFT_RE.findall(text))
        polarity_shift = min(1.0, polarity_hits * 0.65)

        alert_hits = len(_ALERT_STRUCT_RE.findall(text))
        hinted = self.use_urgent_hint and use_urgent_hint and env.urgent_hint
        alert_severity = min(1.0, (0.75 if hinted else 0.0) + alert_hits * 0.45)

        # Entity overlap against active Matter Graph nodes (completely domain-agnostic!)
        graph_overlap = 0.0
        if active_matters and grams:
            for m in active_matters.values():
                # Keep free-form instructions from diluting structured identity and state matches.
                summary = m.summary
                if m.status == "cancelled" or m.scheduled_time not in summary or m.location not in summary:
                    summary = ""
                m_grams = _char_bigrams(f"{m.title} {m.scheduled_time} {m.location} {summary}")
                graph_overlap = max(graph_overlap, min(1.0, _jaccard(grams, m_grams) * 3.2))

        is_ack = 1.0 if _SHORT_ACK_RE.match(text) else 0.0

        authority = 0.35
        if env.modality in (Modality.AUDIO, Modality.IMAGE, Modality.SYSTEM):
            authority = 0.85
        elif any(tag in env.source.lower() for tag in ("dm", "advisor", "hr", "mail", "ci", "bot", "alert")):
            authority = 0.80

        return WakeFeatures(
            lexical_novelty=novelty,
            length_norm=length_norm,
            temporal_density=temporal_density,
            polarity_shift=polarity_shift,
            alert_severity=alert_severity,
            active_graph_overlap=graph_overlap,
            ack_template_flag=is_ack,
            channel_authority=authority,
        )

    def score_features(self, feat: WakeFeatures) -> float:
        vec = feat.to_vector()
        z = self.bias + sum(w * x for w, x in zip(self.weights, vec))
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    def decide(
        self,
        env: SignalEnvelope,
        active_matters: dict[str, MatterState],
        utilization_rho: float = 0.0,
        use_urgent_hint: bool = True,
    ) -> WakeDecision:
        feat = self.extract_features(env, active_matters, use_urgent_hint)
        s = self.score_features(feat)
        tau_defer = self.tau_drop
        if self.enable_load_modulation:
            tau_defer = min(0.90, self.tau_drop + self.load_gamma * max(0.0, utilization_rho - self.rho_knee))

        critical = (
            feat.alert_severity >= 0.55 or feat.polarity_shift >= 0.60
            or (self.use_urgent_hint and use_urgent_hint and env.urgent_hint)
        )
        if self.enabled and s < self.tau_drop:
            action = WakeAction.DROP_NOISE
        elif self.enabled and s < tau_defer and not critical:
            action = WakeAction.DEFER_DIGEST
        else:
            action = WakeAction.WAKE_NOW

        return WakeDecision(
            action=action,
            score=s,
            tau_alpha=self.tau_alpha,
            tau_effective=tau_defer,
            utilization_rho=utilization_rho,
            features=feat,
        )

    def calibrate_from_labeled_scores(
        self,
        labeled_scores: list[tuple[float, bool]],
        alpha: float,
        dataset_hash: str = "",
        config_hash: str = "",
    ) -> ConformalCalibrationResult:
        """CRC Eq. (4), with loss 1{score < tau} on exchangeable positives and B=1."""
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        positives = sorted(s for s, is_pos in labeled_scores if is_pos)
        negatives = [s for s, is_pos in labeled_scores if not is_pos]
        m = len(positives)
        k_max = math.floor(alpha * (m + 1) - 1.0 + 1e-12)
        fallback = m == 0 or k_max < 0
        tau = 0.0 if fallback else positives[min(m - 1, k_max)]
        self.alpha = alpha
        self.tau_alpha = tau
        self.calibration_source = "labeled_scores"

        missed_pos = sum(s < tau for s in positives)
        dropped_neg = sum(s < tau for s in negatives)
        fnr = missed_pos / m if m else 0.0
        suppression = (missed_pos + dropped_neg) / len(labeled_scores) if labeled_scores else 0.0
        return ConformalCalibrationResult(
            alpha=alpha,
            num_calibration=len(labeled_scores),
            num_positives=m,
            tau_alpha=tau,
            empirical_fnr=fnr,
            empirical_suppression_rate=suppression,
            permanent_drop_fnr=fnr,
            true_negative_filter_rate=dropped_neg / len(negatives) if negatives else 0.0,
            overall_wake_suppression_rate=suppression,
            pass_all_fallback=fallback,
            theoretical_bound_valid=not fallback,
            dataset_hash=dataset_hash,
            config_hash=config_hash,
        )


def save_calibration_artifact(
    path: Path, labeled_scores: list[tuple[float, bool]], alphas: tuple[float, ...],
    dataset_hash: str, metadata: dict,
) -> None:
    """Store scores for exact recalibration, plus precomputed results for inspection."""
    config_hash = metadata.get("config_hash") or hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode()
    ).hexdigest()
    gate = ConformalWakeGate(tau_alpha=0.0)
    results = [gate.calibrate_from_labeled_scores(labeled_scores, a, dataset_hash, config_hash) for a in alphas]
    artifact = {
        "dataset_hash": dataset_hash, "config_hash": config_hash, "metadata": metadata,
        "labeled_scores": labeled_scores,
        "thresholds": {str(r.alpha): r.tau_alpha for r in results},
        "results": [asdict(r) for r in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")


def load_calibration_artifact(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
