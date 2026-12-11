"""Confidence fusion and the auto-accept / human-review policy.

This module is the heart of the project (see README "Why this is L4-level").
Working, tested pure-Python core; the isotonic calibration fit is the Week 3
extension behind the same interface.

Signals per field (schemas.FieldScoreComponents):
  ocr_conf   - mean word confidence over the source region
  validator  - hard gate: 1.0 iff the value passes its format validator
  agreement  - cross-engine normalized agreement (OCR value vs VLM value)
  quality    - page quality gate (blur/ink heuristic from preprocess)

Composite: weighted sum with a penalty when the VLM voter is absent, then
(optionally) a calibrated mapping score -> P(correct). The accept decision
requires BOTH threshold and hard gates; there is no auto-reject path.
"""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import Decision, FieldCandidate, FieldDecision, FieldScoreComponents, Tier

# Initial weights; Week 3 recalibrates on the golden set. TARGET artifact.
WEIGHTS = {"ocr_conf": 0.30, "validator": 0.30, "agreement": 0.25, "quality": 0.15}
VOTER_ABSENT_PENALTY = 0.10  # applied to raw score when no second engine exists


def _edit_distance(a: str, b: str) -> int:
    """Two-row Levenshtein (kept local so the policy module has no deps beyond schemas)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@dataclass(frozen=True)
class PolicyConfig:
    tau_accept_critical: float = 0.93
    tau_accept_secondary: float = 0.80
    tau_review: float = 0.55
    quality_gate: float = 0.25

    def tau_accept(self, tier: Tier) -> float:
        return self.tau_accept_critical if tier is Tier.CRITICAL else self.tau_accept_secondary


def normalized_agreement(a: str | None, b: str | None) -> float:
    """1.0 identical, 0.0 fully divergent, -1.0 sentinel meaning no second voter.

    Works on normalized values (fields.normalize_for_match) so format drift
    (slashes vs dashes in dates) does not masquerade as disagreement.
    """
    if a is None or b is None:
        return -1.0
    if a == b:
        return 1.0
    dist = _edit_distance(a.lower(), b.lower())
    return max(0.0, 1.0 - dist / max(len(a), len(b), 1))


def fuse(
    *,
    ocr_conf: float,
    validator_pass: bool,
    agreement: float,
    quality: float,
    weights: dict[str, float] | None = None,
) -> FieldScoreComponents:
    """Combine signals into raw components; calibrated left at raw for now."""
    w = weights or WEIGHTS
    agree_sig = 0.5 if agreement < 0 else agreement  # absent voter: neutral, then penalize
    raw = (
        w["ocr_conf"] * ocr_conf
        + w["validator"] * (1.0 if validator_pass else 0.0)
        + w["agreement"] * agree_sig
        + w["quality"] * quality
    )
    if agreement < 0:
        raw -= VOTER_ABSENT_PENALTY
    raw = min(max(raw, 0.0), 1.0)
    return FieldScoreComponents(
        ocr_conf=ocr_conf,
        validator=1.0 if validator_pass else 0.0,
        agreement=agree_sig,
        quality=quality,
        raw=round(raw, 4),
        calibrated=round(raw, 4),  # identity until calibration artifact loads
    )


def decide(components: FieldScoreComponents, tier: Tier, cfg: PolicyConfig) -> Decision:
    """The policy: auto-accept needs score >= tau AND every hard gate passed.

    No value is ever auto-rejected; below tau_review it routes to deep_review,
    which is a queue priority, not an outcome for the customer.
    """
    if components.validator < 1.0 or components.quality < cfg.quality_gate:
        return Decision.DEEP_REVIEW if components.raw < cfg.tau_review else Decision.REVIEW
    if components.calibrated >= cfg.tau_accept(tier):
        return Decision.AUTO_ACCEPT
    if components.calibrated >= cfg.tau_review:
        return Decision.REVIEW
    return Decision.DEEP_REVIEW


def risk_coverage_curve(
    scores: list[float], correct: list[bool]
) -> list[tuple[float, float, float]]:
    """Sweep tau over observed scores -> [(tau, coverage, risk)].

    coverage = fraction accepted at tau; risk = 1 - precision among accepted.
    Monotone coverage by construction; the plot of this list IS the product
    artifact from which tau_accept is chosen at the precision floor.
    """
    if len(scores) != len(correct) or not scores:
        return []
    order = sorted(zip(scores, correct), key=lambda p: -p[0])
    n = len(order)
    curve: list[tuple[float, float, float]] = []
    hits = 0
    for k, (tau, ok) in enumerate(order, start=1):
        hits += int(ok)
        coverage = k / n
        risk = 1.0 - hits / k
        curve.append((round(float(tau), 4), round(coverage, 4), round(risk, 4)))
    return curve


def aurc(curve: list[tuple[float, float, float]]) -> float:
    """Area under the risk-coverage curve as the mean of prefix risks.

    Discrete form: average risk over coverage steps, so a perfect ranking
    (risk 0 at every prefix) scores 0.0 and the worst case approaches 1.0.
    """
    if not curve:
        return 0.0
    return round(sum(risk for _, _, risk in curve) / len(curve), 4)


def choose_threshold(
    curve: list[tuple[float, float, float]], max_risk: float
) -> tuple[float, float]:
    """Highest coverage whose observed risk stays <= max_risk on the whole prefix.

    Returns (tau, coverage); (1.01, 0.0) means no operating point meets the
    floor - the honest signal to fix extraction, not to lower the floor.
    """
    best: tuple[float, float] = (1.01, 0.0)
    for tau, cov, risk in curve:
        if risk <= max_risk:
            best = (tau, cov)
        else:
            break  # curve sorted by descending tau; prefix property ends here
    return best


def score_candidate(
    ocr_cand: FieldCandidate,
    vlm_value: str | None,
    quality: float,
    tier: Tier,
    cfg: PolicyConfig,
) -> FieldDecision:
    """End-to-end per-field decision used by the API/pipeline."""
    from .fields import normalize_for_match

    ocr_norm = normalize_for_match(ocr_cand.field_name, ocr_cand.value) or None
    vlm_norm = normalize_for_match(ocr_cand.field_name, vlm_value) or vlm_value
    agreement = normalized_agreement(ocr_norm, vlm_norm)
    components = fuse(
        ocr_conf=ocr_cand.word_conf,
        validator_pass=ocr_cand.validator_pass,
        agreement=agreement,
        quality=quality,
    )
    return FieldDecision(
        doc_id=ocr_cand.doc_id,
        field_name=ocr_cand.field_name,
        tier=tier,
        value=ocr_cand.value,
        decision=decide(components, tier, cfg),
        components=components,
        engine=ocr_cand.engine,
    )
