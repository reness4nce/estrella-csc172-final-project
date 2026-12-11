"""Unit tests for v2 statistical tests (Nadeau-Bengio, McNemar) and extended baselines."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines_v2 import HistGBMWithPCA, StackedLateFusionModel  # noqa: E402
from src.stats_v2 import (  # noqa: E402
    compute_fold_dispersion,
    mcnemar_test,
    nadeau_bengio_corrected_ttest,
    paired_error_transitions,
)


def test_nadeau_bengio_formula():
    """Verify exact Nadeau-Bengio (2003) variance factor 1/K + n_test/n_train = 0.45 for 5-fold CV."""
    deltas = np.array([1.0, 2.0, 1.5, 0.5, 2.5], dtype=np.float64)
    t_stat, p_val, ci_lo, ci_hi = nadeau_bengio_corrected_ttest(deltas, n_train=800, n_test=200)
    expected_se = float(np.std(deltas, ddof=1)) * math.sqrt(1.0 / 5.0 + 200.0 / 800.0)
    expected_t = float(np.mean(deltas)) / expected_se
    assert abs(t_stat - expected_t) < 1e-9, f"Expected t={expected_t}, got {t_stat}"
    assert 0.0 < p_val < 1.0
    assert ci_lo < float(np.mean(deltas)) < ci_hi


def test_mcnemar_and_transitions():
    """Verify exact/continuity McNemar and edge cases (equal b=c, zero discordant)."""
    stat_eq, p_eq, _ = mcnemar_test(50, 50, correction="continuity")
    assert stat_eq == 0.0 and p_eq == 1.0

    stat_sig, p_sig, used_exact = mcnemar_test(80, 20, correction="continuity")
    assert not used_exact
    assert abs(stat_sig - ((59.0 ** 2) / 100.0)) < 1e-9
    assert p_sig < 1e-6

    _, p_small, used_exact_small = mcnemar_test(10, 2)
    assert used_exact_small and 0.0 < p_small < 0.05

    trans = paired_error_transitions(
        np.array(["a", "b", "c", "a"]),
        np.array(["a", "a", "c", "b"]),
        np.array(["a", "b", "a", "b"]),
    )
    assert trans == {"n": 4, "n_corrected": 1, "n_introduced": 1, "n_both_correct": 1, "n_both_wrong": 1}


def test_e7_and_e8_models():
    """Verify E7 late-fusion stacking and E8 PCA+HistGBM train and predict on held-out shapes."""
    rng = np.random.RandomState(42)
    n_tr, n_te, n_cls = 120, 30, 5
    y_tr = np.repeat(np.arange(n_cls), n_tr // n_cls)
    p1_tr = rng.dirichlet(np.ones(n_cls), size=n_tr)
    p2_tr = rng.dirichlet(np.ones(n_cls), size=n_tr)
    p1_te = rng.dirichlet(np.ones(n_cls), size=n_te)
    p2_te = rng.dirichlet(np.ones(n_cls), size=n_te)

    e7 = StackedLateFusionModel(C=1.0, seed=42).fit_from_probs(p1_tr, p2_tr, y_tr)
    probs7 = e7.predict_proba(p1_te, p2_te)
    assert probs7.shape == (n_te, n_cls)

    X_vis_tr = rng.randn(n_tr, 60)
    X_meta_tr = rng.randn(n_tr, 4)
    X_vis_te = rng.randn(n_te, 60)
    X_meta_te = rng.randn(n_te, 4)
    e8 = HistGBMWithPCA(n_pca_components=20, seed=42).fit(X_vis_tr, X_meta_tr, y_tr)
    preds8 = e8.predict(X_vis_te, X_meta_te)
    assert preds8.shape == (n_te,)


def test_yaml_configs_valid():
    """Verify both experiment.yaml and experiment_v2.yaml parse cleanly."""
    for name in ("experiment.yaml", "experiment_v2.yaml"):
        cfg = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        assert cfg["schema_version"] == 2
        assert len(cfg["dataset"]["class_order"]) == 10
        assert cfg["models"]["mlp"]["max_epochs"] == 500
        assert cfg["models"]["mlp"]["n_iter_no_change"] == 25
