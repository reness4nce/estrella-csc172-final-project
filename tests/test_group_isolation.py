"""Group-isolation test: no pHash connected component crosses train/val boundary."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v2 import build_synthetic_cohort, prepare_synthetic_blocks  # noqa: E402


def test_group_isolation():
    """No similarity group appears in both training and validation for any fold."""
    cohort = build_synthetic_cohort(n_per_class=40, n_classes=10, n_folds=5, seed=42)
    for fold_id in range(1, 6):
        prepared = prepare_synthetic_blocks(cohort, fold_id, {})
        train_groups = set(prepared["train_groups"].tolist())
        val_groups = set(prepared["valid_groups"].tolist())
        assert len(train_groups) > 0 and len(val_groups) > 0
        assert not (train_groups & val_groups), f"Fold {fold_id}: group leakage detected"

    # Also verify canonical manifests/folds.csv directly
    folds_csv = ROOT / "manifests" / "folds.csv"
    if folds_csv.is_file():
        group_to_fold: dict[str, str] = {}
        with folds_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                g, f = row["similarity_group"], row["fold"]
                if g in group_to_fold:
                    assert group_to_fold[g] == f, f"Canonical folds.csv splits group {g}"
                else:
                    group_to_fold[g] = f
        assert len(group_to_fold) == 7278

    print("test_group_isolation: PASSED (zero train/val group overlap)")


if __name__ == "__main__":
    test_group_isolation()
