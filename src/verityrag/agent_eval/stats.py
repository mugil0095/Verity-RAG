"""
Statistics for the agent evals: intervals, a paired test, and the ranking
and calibration metrics used on the sufficiency gate and the grounding score.

Plain numpy and scipy on plain lists, so every function can be checked against
a hand-computed value (tests/test_agent_eval_stats.py). Wilson intervals and
the exact McNemar test are the ones compound_eval.py already uses; they are
imported, not copied, so the two evals cannot drift apart.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.stats import rankdata

from ..compound_eval import mcnemar_exact, wilson

__all__ = [
    "wilson", "mcnemar_exact", "proportion_ci", "bootstrap_ci", "bootstrap_paired",
    "auroc", "brier_score", "expected_calibration_error", "risk_coverage", "aurc",
    "oracle_aurc", "risk_at_coverage", "coverage_at_risk", "paired_comparison",
    "trial_metrics",
]


def proportion_ci(k: int, n: int) -> tuple[float | None, float | None, float | None]:
    """(value, low, high) for k successes out of n, with a 95% Wilson interval."""
    if n == 0:
        return None, None, None
    lo, hi = wilson(k, n)
    return k / n, max(0.0, lo), min(1.0, hi)


def bootstrap_ci(samples: Sequence[float], stat: Callable[[np.ndarray], float] | None = None,
                 n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval for stat(samples); the mean when stat is None."""
    arr = np.asarray(samples, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, arr.size, size=(n_boot, arr.size))
    draws = arr[idx].mean(axis=1) if stat is None else np.array([stat(arr[row]) for row in idx])
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def bootstrap_paired(a: Sequence[float], b: Sequence[float],
                     fn: Callable[[np.ndarray, np.ndarray], float | None],
                     n_boot: int = 1000, seed: int = 0,
                     alpha: float = 0.05) -> tuple[float, float]:
    """Bootstrap interval for fn(a, b) where a and b are resampled together
    (scores with their labels). Resamples where fn returns None, such as a
    draw with one class only, are skipped."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, x.size, size=(n_boot, x.size))
    draws = [v for v in (fn(x[row], y[row]) for row in idx) if v is not None]
    if not draws:
        return float("nan"), float("nan")
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Probability that a random positive outscores a random negative (ties
    count half). None when one class is missing."""
    s, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(s)  # average ranks for ties
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    p, y = np.asarray(probs, dtype=float), np.asarray(labels, dtype=float)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Mean gap between predicted probability and observed frequency over
    equal-width bins, weighted by bin size. Noisy below a few hundred items."""
    p, y = np.asarray(probs, dtype=float), np.asarray(labels, dtype=float)
    if p.size == 0:
        return float("nan")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def risk_coverage(confidence: Sequence[float], errors: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Accept items from most to least confident. Returns (coverage, risk) at
    each distinct confidence value: coverage is the accepted share of all
    items, risk the error rate among the accepted. Tied confidences enter
    together, so the curve does not depend on input order."""
    c, e = np.asarray(confidence, dtype=float), np.asarray(errors, dtype=float)
    order = np.argsort(-c, kind="mergesort")
    c, e = c[order], e[order]
    n = len(c)
    ends = np.r_[np.nonzero(np.diff(c))[0], n - 1]
    cum = np.cumsum(e)
    return (ends + 1) / n, cum[ends] / (ends + 1)


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def aurc(coverage: np.ndarray, risk: np.ndarray) -> float:
    """Area under the risk-coverage curve, extended flat back to coverage 0.
    Lower is better; accepting everything gives the plain error rate."""
    return _trapezoid(np.r_[risk[0], risk], np.r_[0.0, coverage])


def oracle_aurc(errors: Sequence[int]) -> float:
    """AURC of a perfect ranker: every correct item is accepted before any error."""
    e = np.asarray(errors, dtype=float)
    cov, risk = risk_coverage(-e, e)
    return aurc(cov, risk)


def risk_at_coverage(coverage: np.ndarray, risk: np.ndarray, target: float) -> float | None:
    """Risk at the first threshold that accepts at least `target` of the items."""
    hit = np.nonzero(coverage >= target - 1e-12)[0]
    return float(risk[hit[0]]) if hit.size else None


def coverage_at_risk(coverage: np.ndarray, risk: np.ndarray, max_risk: float) -> float:
    """Largest coverage whose risk stays at or under max_risk (0.0 if none does)."""
    ok = np.nonzero(risk <= max_risk + 1e-12)[0]
    return float(coverage[ok].max()) if ok.size else 0.0


def paired_comparison(a: Sequence[bool], b: Sequence[bool]) -> dict:
    """Same tasks, two systems: discordant counts and the exact McNemar p-value."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    both = sum(1 for x, y in zip(a, b) if x and y)
    return {"only_a": only_a, "only_b": only_b, "both": both,
            "neither": len(a) - only_a - only_b - both,
            "p_value": mcnemar_exact(only_a, only_b)}


def trial_metrics(outcomes: Sequence[Sequence[bool]]) -> dict:
    """One row of trial outcomes per task. pass@1 is the mean success rate,
    pass@k the share of tasks solved at least once, pass^k the share solved
    on every trial (the reliability number: it falls as k grows)."""
    rows = [list(r) for r in outcomes if len(r)]
    if not rows:
        return {"pass_at_1": None, "pass_at_k": None, "pass_hat_k": None, "k": 0}
    return {"pass_at_1": float(np.mean([np.mean(r) for r in rows])),
            "pass_at_k": float(np.mean([any(r) for r in rows])),
            "pass_hat_k": float(np.mean([all(r) for r in rows])),
            "k": len(rows[0])}
