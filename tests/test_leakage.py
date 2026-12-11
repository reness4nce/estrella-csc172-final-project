"""Leakage-prevention test: scalers/imputers/encoders fit ONLY on training rows."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v2 import build_synthetic_cohort, prepare_synthetic_blocks  # noqa: E402


def test_no_leakage():
    """Verify every learned transform's n_samples_seen_ equals n_train (never n_total)."""
    cohort = build_synthetic_cohort(n_per_class=40, n_classes=10, n_folds=5, seed=42)
    n_total = len(cohort["image_ids"])

    for fold_id in range(1, 6):
        prepared = prepare_synthetic_blocks(cohort, fold_id, {})
        n_train = len(prepared["train_ids"])
        n_valid = len(prepared["valid_ids"])
        assert n_train + n_valid == n_total
        assert n_valid > 0 and n_train > 0
        assert not (set(prepared["train_ids"]) & set(prepared["valid_ids"]))

        tf = prepared["transforms"]
        assert int(tf["visual"].n_samples_seen_) == n_train
        assert int(tf["handcrafted"].n_samples_seen_) == n_train
        assert int(tf["age"].named_steps["standardscaler"].n_samples_seen_) == n_train

    print("test_leakage: PASSED (all transforms fit strictly on training rows)")


if __name__ == "__main__":
    test_no_leakage()
