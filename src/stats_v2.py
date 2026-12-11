"""Statistical testing for the v2 repaired pipeline.

Implements:
  * Nadeau-Bengio (2003) corrected resampled paired t-test + 95% CI.
  * Exact / continuity-corrected McNemar's test on paired error transitions.
  * Seed-averaged fold dispersion (fold SD, seed SD, total SD).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import stats


@dataclass
class PairedContrastResult:
    label: str
    n_folds: int
    n_seeds: int
    mean_delta_pp: float
    sd_delta_pp: float
    sd_total_pp: float
    t_stat: float
    p_value: float
    ci_lower_pp: float
    ci_upper_pp: float
    fold_wins: int
    fold_losses: int
    fold_ties: int


@dataclass
class McNemarResult:
    comparison: str
    condition: str
    n: int
    n_corrected: int
    n_introduced: int
    n_both_correct: int
    n_both_wrong: int
    net_correct: int
    correctness_change_pp: float
    mcnemar_stat: float
    p_value: float
    exact: bool
    correction_used: str


def nadeau_bengio_corrected_ttest(
    deltas: np.ndarray,
    n_train: int,
    n_test: int,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Nadeau-Bengio (2003) corrected resampled paired t-test.

    Variance estimator:
        sigma^2_corrected = (1 / K + n_test / n_train) * s_d^2
    where s_d^2 is the sample variance (ddof=1) of the K fold differences.
    For 5-fold CV (80/20 split), 1/K + n_test/n_train = 0.20 + 0.25 = 0.45.

    Returns (t_stat, p_value, ci_lower, ci_upper).
    """
    deltas = np.asarray(deltas, dtype=np.float64)
    n = len(deltas)
    if n < 2:
        mean_d = float(np.mean(deltas)) if n == 1 else float("nan")
        return float("nan"), float("nan"), mean_d, mean_d
    if n_train <= 0 or n_test <= 0:
        raise ValueError("n_train and n_test must be positive integers.")

    mean_d = float(np.mean(deltas))
    sd_d = float(np.std(deltas, ddof=1))

    correction = (1.0 / n) + (float(n_test) / float(n_train))
    se_corrected = sd_d * math.sqrt(correction)

    if se_corrected == 0.0:
        if mean_d == 0.0:
            return 0.0, 1.0, 0.0, 0.0
        sign = 1.0 if mean_d > 0 else -1.0
        return sign * float("inf"), 0.0, mean_d, mean_d

    t_stat = mean_d / se_corrected
    df = n - 1
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=df))

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    ci_lower = mean_d - t_crit * se_corrected
    ci_upper = mean_d + t_crit * se_corrected

    return float(t_stat), float(p_value), float(ci_lower), float(ci_upper)


def paired_error_transitions(
    y_true: np.ndarray,
    pred_ref: np.ndarray,
    pred_cmp: np.ndarray,
) -> dict[str, int]:
    """Count paired correctness transitions between reference and compared models."""
    y_true_arr = np.asarray(y_true)
    ref_ok = np.asarray(pred_ref) == y_true_arr
    cmp_ok = np.asarray(pred_cmp) == y_true_arr
    return {
        "n": int(len(y_true_arr)),
        "n_corrected": int(np.sum((~ref_ok) & cmp_ok)),
        "n_introduced": int(np.sum(ref_ok & (~cmp_ok))),
        "n_both_correct": int(np.sum(ref_ok & cmp_ok)),
        "n_both_wrong": int(np.sum((~ref_ok) & (~cmp_ok))),
    }


def mcnemar_test(
    n_corrected: int,
    n_introduced: int,
    correction: str = "continuity",
    exact: bool = False,
) -> tuple[float, float, bool]:
    """McNemar's test for paired error transitions (b=corrected, c=introduced).

    Returns (statistic, p_value, used_exact).
    """
    b = int(n_corrected)
    c = int(n_introduced)
    n_discordant = b + c

    if n_discordant == 0:
        return 0.0, 1.0, True

    if exact or n_discordant < 25:
        p_value = float(stats.binomtest(min(b, c), n_discordant, 0.5, alternative="two-sided").pvalue)
        stat = float(abs(b - c))
        return stat, min(p_value, 1.0), True

    if correction == "continuity":
        diff = max(0.0, abs(b - c) - 1.0)
        stat = float((diff ** 2) / n_discordant)
    else:
        stat = float(((b - c) ** 2) / n_discordant)

    p_value = float(stats.chi2.sf(stat, df=1))
    return stat, p_value, False


def compute_fold_dispersion(
    fold_scores: dict[int, dict[int, float]],
) -> dict[str, float]:
    """Compute seed-averaged fold dispersion metrics."""
    fold_means = {}
    fold_sds = {}
    all_values = []
    for fold_id, seed_scores in sorted(fold_scores.items()):
        vals = [float(v) for v in seed_scores.values()]
        fold_means[fold_id] = float(np.mean(vals))
        fold_sds[fold_id] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        all_values.extend(vals)

    mean_overall = float(np.mean(list(fold_means.values())))
    sd_fold = float(np.std(list(fold_means.values()), ddof=1)) if len(fold_means) > 1 else 0.0
    sd_seed_avg = float(np.mean(list(fold_sds.values()))) if fold_sds else 0.0
    sd_total = float(np.std(all_values, ddof=1)) if len(all_values) > 1 else 0.0

    return {
        "mean": mean_overall,
        "sd_fold": sd_fold,
        "sd_seed_avg": sd_seed_avg,
        "sd_total": sd_total,
        "min": float(min(all_values)),
        "max": float(max(all_values)),
        "fold_means": {str(k): v for k, v in fold_means.items()},
        "n_folds": len(fold_means),
        "n_seeds_per_fold": len(next(iter(fold_scores.values()))) if fold_scores else 0,
    }
