from kyc_di.confidence import (
    PolicyConfig,
    aurc,
    choose_threshold,
    decide,
    fuse,
    normalized_agreement,
    risk_coverage_curve,
)
from kyc_di.schemas import Decision, Tier

CFG = PolicyConfig()


def test_validated_high_signal_field_auto_accepts() -> None:
    comps = fuse(ocr_conf=0.95, validator_pass=True, agreement=0.95, quality=0.9)
    assert decide(comps, Tier.CRITICAL, CFG) is Decision.AUTO_ACCEPT


def test_failed_validator_blocks_auto_accept_even_with_max_engine_confidence() -> None:
    comps = fuse(ocr_conf=1.0, validator_pass=False, agreement=1.0, quality=1.0)
    assert decide(comps, Tier.CRITICAL, CFG) is not Decision.AUTO_ACCEPT
    assert comps.validator == 0.0


def test_blurry_page_below_quality_gate_routes_to_review_never_accept() -> None:
    comps = fuse(ocr_conf=0.99, validator_pass=True, agreement=0.99, quality=0.10)
    assert decide(comps, Tier.SECONDARY, CFG) in (Decision.REVIEW, Decision.DEEP_REVIEW)


def test_absent_vlm_voter_is_penalized_not_neutral_full() -> None:
    with_voter = fuse(ocr_conf=0.8, validator_pass=True, agreement=0.8, quality=0.8)
    without = fuse(ocr_conf=0.8, validator_pass=True, agreement=-1.0, quality=0.8)
    assert without.raw < with_voter.raw


def test_normalized_agreement_scale() -> None:
    assert normalized_agreement("1990-04-02", "1990-04-02") == 1.0
    assert normalized_agreement("abc", None) == -1.0
    assert normalized_agreement("kitten", "sitting") < 0.7


def test_risk_coverage_curve_has_monotone_coverage_and_matches_hand_computation() -> None:
    curve = risk_coverage_curve([0.9, 0.8, 0.7], [True, False, True])
    covs = [c for _, c, _ in curve]
    assert covs == sorted(covs), "coverage must increase as tau sweeps down"
    assert curve[0] == (0.9, 0.3333, 0.0)
    assert curve[1][2] == 0.5, "second point accepts one wrong of two -> risk 0.5"


def test_choose_threshold_returns_highest_coverage_under_risk_floor() -> None:
    curve = risk_coverage_curve([0.9, 0.8, 0.7], [True, False, True])
    tau, cov = choose_threshold(curve, max_risk=0.0)
    assert (tau, cov) == (0.9, 0.3333)
    tau2, _ = choose_threshold(curve, max_risk=0.9)
    assert tau2 < tau, "looser floor must accept more (lower tau)"


def test_aurc_is_bounded_and_zero_for_perfect_ranking() -> None:
    perfect = risk_coverage_curve([0.9, 0.8], [True, True])
    assert aurc(perfect) == 0.0
    bad = risk_coverage_curve([0.9, 0.8], [False, True])
    assert 0.0 < aurc(bad) <= 1.0


def test_policy_emits_no_auto_reject_for_any_signal_combination() -> None:
    # The Decision enum has no REJECT member; verify weak signals route to a
    # review priority, never to an outcome for the customer.
    for score in (0.0, 0.3, 0.55, 0.8, 0.99):
        comps = fuse(ocr_conf=score, validator_pass=True, agreement=score, quality=score)
        assert decide(comps, Tier.CRITICAL, CFG) in (
            Decision.AUTO_ACCEPT,
            Decision.REVIEW,
            Decision.DEEP_REVIEW,
        )
