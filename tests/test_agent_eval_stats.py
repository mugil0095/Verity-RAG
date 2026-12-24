"""Hand-computed checks for the statistics the agent evals report.

Every expected value here was worked out on paper, so a wrong formula in
verityrag.agent_eval.stats fails loudly instead of producing a plausible number.
"""
import math

import numpy as np
import pytest

from verityrag.agent_eval import stats


# --- intervals ---------------------------------------------------------------

def test_proportion_ci_zero_successes_has_a_floor_of_zero():
    value, lo, hi = stats.proportion_ci(0, 10)
    assert value == 0.0
    assert lo == 0.0                      # never a negative bound
    assert hi == pytest.approx(0.2775, abs=1e-3)


def test_proportion_ci_all_successes_has_a_ceiling_of_one():
    value, lo, hi = stats.proportion_ci(10, 10)
    assert value == 1.0 and hi == 1.0
    assert lo == pytest.approx(0.7225, abs=1e-3)


def test_proportion_ci_half():
    _, lo, hi = stats.proportion_ci(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-3)


def test_proportion_ci_empty_sample_has_no_value():
    assert stats.proportion_ci(0, 0) == (None, None, None)


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    samples = [0, 1] * 50
    a = stats.bootstrap_ci(samples, seed=3)
    assert a == stats.bootstrap_ci(samples, seed=3)
    assert 0.35 < a[0] < 0.5 < a[1] < 0.65


def test_bootstrap_ci_of_a_constant_is_that_constant():
    assert stats.bootstrap_ci([0.25] * 20) == (0.25, 0.25)


def test_bootstrap_paired_skips_one_class_resamples():
    scores, labels = [0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]
    assert stats.bootstrap_paired(scores, labels, stats.auroc, n_boot=200) == (1.0, 1.0)


# --- ranking and calibration -------------------------------------------------

def test_auroc_separable_reversed_and_tied():
    assert stats.auroc([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 0]) == 1.0
    assert stats.auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert stats.auroc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == 0.5


def test_auroc_matches_the_textbook_example():
    # y_true=[0,0,1,1], y_score=[0.1,0.4,0.35,0.8] is the scikit-learn documentation example: 0.75
    assert stats.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)


def test_auroc_needs_both_classes():
    assert stats.auroc([0.1, 0.2], [1, 1]) is None
    assert stats.auroc([0.1, 0.2], [0, 0]) is None


def test_brier_score():
    assert stats.brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert stats.brier_score([0.5, 0.5], [1, 0]) == 0.25


def test_ece_is_the_gap_between_stated_and_observed_frequency():
    # ten answers stated at 0.9, eight right: off by 0.1
    assert stats.expected_calibration_error([0.9] * 10, [1] * 8 + [0] * 2) == pytest.approx(0.1)
    # ten answers stated at 0.1, five right: off by 0.4
    assert stats.expected_calibration_error([0.1] * 10, [1] * 5 + [0] * 5) == pytest.approx(0.4)


def test_ece_of_a_probability_of_exactly_one_lands_in_the_last_bin():
    assert stats.expected_calibration_error([1.0, 1.0], [1, 1]) == 0.0


# --- risk and coverage -------------------------------------------------------

CONF = [0.9, 0.8, 0.7, 0.6]
ERR = [0, 0, 1, 1]


def test_risk_coverage_curve():
    cov, risk = stats.risk_coverage(CONF, ERR)
    assert cov == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert risk == pytest.approx([0.0, 0.0, 1 / 3, 0.5])


def test_risk_coverage_does_not_depend_on_input_order():
    rng = np.random.default_rng(0)
    order = rng.permutation(4)
    a = stats.risk_coverage(CONF, ERR)
    b = stats.risk_coverage(np.array(CONF)[order], np.array(ERR)[order])
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_tied_confidence_enters_as_one_step():
    cov, risk = stats.risk_coverage([0.5] * 4, [0, 1, 1, 0])
    assert cov.tolist() == [1.0] and risk.tolist() == [0.5]


def test_aurc_and_its_oracle():
    cov, risk = stats.risk_coverage(CONF, ERR)
    assert stats.aurc(cov, risk) == pytest.approx(0.145833, abs=1e-5)
    assert stats.oracle_aurc(ERR) == pytest.approx(0.125)


def test_aurc_of_accepting_everything_is_the_error_rate():
    cov, risk = stats.risk_coverage([0.5] * 4, [0, 1, 1, 0])
    assert stats.aurc(cov, risk) == pytest.approx(0.5)


def test_operating_point_lookups():
    cov, risk = stats.risk_coverage(CONF, ERR)
    assert stats.risk_at_coverage(cov, risk, 0.5) == 0.0
    assert stats.risk_at_coverage(cov, risk, 0.6) == pytest.approx(1 / 3)
    assert stats.risk_at_coverage(cov, risk, 1.5) is None
    assert stats.coverage_at_risk(cov, risk, 0.2) == 0.5
    assert stats.coverage_at_risk(cov, risk, -1.0) == 0.0


# --- paired tests and trials -------------------------------------------------

def test_paired_comparison_counts_and_p_value():
    out = stats.paired_comparison([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    assert (out["only_a"], out["only_b"], out["both"], out["neither"]) == (2, 1, 1, 1)
    assert out["p_value"] == pytest.approx(1.0)


def test_paired_comparison_one_sided_sweep_is_significant():
    out = stats.paired_comparison([1] * 10, [0] * 10)
    assert out["only_a"] == 10 and out["only_b"] == 0
    assert out["p_value"] == pytest.approx(2 * 0.5 ** 10)


def test_trial_metrics_pass_at_and_pass_hat():
    out = stats.trial_metrics([[True, True], [True, False], [False, False]])
    assert out["k"] == 2
    assert out["pass_at_1"] == pytest.approx(0.5)      # mean of 1, 0.5, 0
    assert out["pass_at_k"] == pytest.approx(2 / 3)    # solved at least once
    assert out["pass_hat_k"] == pytest.approx(1 / 3)   # solved every time


def test_trial_metrics_pass_hat_never_exceeds_pass_at():
    rng = np.random.default_rng(1)
    rows = (rng.random((40, 4)) < 0.7).tolist()
    out = stats.trial_metrics(rows)
    assert out["pass_hat_k"] <= out["pass_at_1"] <= out["pass_at_k"]


def test_trial_metrics_with_no_tasks():
    assert stats.trial_metrics([]) == {"pass_at_1": None, "pass_at_k": None, "pass_hat_k": None, "k": 0}


def test_wilson_and_mcnemar_are_the_compound_eval_functions():
    from verityrag import compound_eval
    assert stats.wilson is compound_eval.wilson
    assert stats.mcnemar_exact is compound_eval.mcnemar_exact
    assert not math.isnan(stats.mcnemar_exact(3, 1))
