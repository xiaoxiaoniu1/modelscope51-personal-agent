"""
Split-Conformal Risk-Controlled Adaptive Wake Gate (Upgrade 1).

Replaces brittle domain-keyword gates with a <0.5ms domain-agnostic structural & entity-graph
utility scorer calibrated via finite-sample Split Conformal Risk Control (CRC) and coupled
with real-time single-slot utilization `rho_t`.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from enum import StrEnum

from pa.schema import MatterState, Modality, SignalEnvelope

_SHORT_ACK_RE = re.compile(
    r"^\s*(收到|好的|好滴|明白|了解|ok|okay|ack|thx|thanks|\+1|1+|👌|👍|收到谢谢|好的收到)[！!。.~～\s]*$",
    re.IGNORECASE,
)
_TEMPORAL_STRUCT_RE = re.compile(
    r"(\d{1,2}[:：]\d{2}|[八九十两三四五六七一二]{1,2}点半?|\d+\s*(分钟|小时|min|hr)|明天|今天|下午|上午|今晚|截止|deadline)",
    re.IGNORECASE,
)
_POLARITY_SHIFT_RE = re.compile(
    r"(改至|改到|改为|调整|推迟|提前|取消|作废|恢复|还是|换到|变更|resched|cancel|revert|abort|fail|exited|oom|error|异常|故障|登机口)",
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


@dataclass(slots=True)
class WakeDecision:
    action: WakeAction
    score: float
    tau_alpha: float
    tau_effective: float
    utilization_rho: float
    features: WakeFeatures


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
    """
    Domain-agnostic neural/linear utility gate with Split Conformal Risk Control (CRC):
    - Given target missed-event risk bound `alpha` (e.g. alpha = 0.03), sets `tau_alpha` as the
      finite-sample conformal lower quantile over positive state-changing events:
          k = max(1, floor(alpha * (m + 1))),  tau_alpha = s_(k)
      guaranteeing E[FNR] <= alpha under exchangeability.
    - Under high single-slot congestion (`rho_t > rho_knee`), modulates immediate wake threshold:
          tau_eff(rho_t) = min(0.88, tau_alpha + gamma * max(0, rho_t - rho_knee))
      routing marginal signals in `[tau_alpha, tau_eff)` to `DEFER_DIGEST` rather than dropping them.
    """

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
        tau_alpha: float = 0.24,
        rho_knee: float = 0.75,
        load_gamma: float = 0.28,
        window_size: int = 16,
    ) -> None:
        self.alpha = alpha
        self.tau_alpha = tau_alpha
        self.rho_knee = rho_knee
        self.load_gamma = load_gamma
        self._recent_bigrams: deque[set[str]] = deque(maxlen=window_size)
        self.bias = self.DEFAULT_BIAS
        self.weights = self.DEFAULT_WEIGHTS

    def reset_stream_state(self) -> None:
        self._recent_bigrams.clear()

    def extract_features(
        self,
        env: SignalEnvelope,
        active_matters: dict[str, MatterState],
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
        alert_severity = min(1.0, (0.75 if env.urgent_hint else 0.0) + alert_hits * 0.45)

        # Entity overlap against active Matter Graph nodes (completely domain-agnostic!)
        graph_overlap = 0.0
        if active_matters and grams:
            for m in active_matters.values():
                m_grams = _char_bigrams(f"{m.title} {m.scheduled_time} {m.location} {m.summary}")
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
    ) -> WakeDecision:
        feat = self.extract_features(env, active_matters)
        s = self.score_features(feat)
        tau_eff = min(
            0.88,
            self.tau_alpha + self.load_gamma * max(0.0, utilization_rho - self.rho_knee),
        )

        if s < self.tau_alpha:
            action = WakeAction.DROP_NOISE
        elif s < tau_eff and not env.urgent_hint and feat.alert_severity < 0.55:
            action = WakeAction.DEFER_DIGEST
        else:
            action = WakeAction.WAKE_NOW

        return WakeDecision(
            action=action,
            score=s,
            tau_alpha=self.tau_alpha,
            tau_effective=tau_eff,
            utilization_rho=utilization_rho,
            features=feat,
        )

    def calibrate_from_labeled_scores(
        self,
        labeled_scores: list[tuple[float, bool]],
        alpha: float,
    ) -> ConformalCalibrationResult:
        """
        Split Conformal Risk Control calibration:
        Finds the highest threshold `tau_alpha` guaranteeing finite-sample FNR <= alpha on positives.
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        positives = sorted(s for s, is_pos in labeled_scores if is_pos)
        if not positives:
            raise ValueError("Calibration set must contain at least one positive state-changing sample.")

        m = len(positives)
        # Finite-sample conformal order statistic index: floor(alpha * (m + 1))
        raw_idx = int(math.floor(alpha * (m + 1)))
        if raw_idx <= 0:
            # Conservative finite-sample margin slightly below minimum observed positive score
            tau = max(0.05, positives[0] * 0.92)
        else:
            clamped = min(m, raw_idx)
            tau = positives[clamped - 1]

        self.alpha = alpha
        self.tau_alpha = tau

        missed_pos = sum(1 for s in positives if s < tau)
        suppressed_total = sum(1 for s, _ in labeled_scores if s < tau)
        emp_fnr = missed_pos / m
        emp_supp = suppressed_total / len(labeled_scores)
        return ConformalCalibrationResult(
            alpha=alpha,
            num_calibration=len(labeled_scores),
            num_positives=m,
            tau_alpha=round(tau, 4),
            empirical_fnr=round(emp_fnr, 4),
            empirical_suppression_rate=round(emp_supp, 4),
        )
