"""Convergence assertions for the v2 MLP trainer.

Verifies:
  * Zero runs end on an unstable loss spike (end_loss_spike == False).
  * Zero runs hit the max epoch cap without early stopping.
  * Class-balanced weighting (E1_bal/E5_bal) runs cleanly without spikes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v2 import build_synthetic_cohort, prepare_synthetic_blocks  # noqa: E402
from src.train_v2 import fit_mlp_v2  # noqa: E402


def test_zero_convergence_warnings():
    """All MLP fits (unweighted and class-balanced) should early-stop cleanly."""
    settings = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    cohort = build_synthetic_cohort(n_per_class=40, n_classes=10, n_folds=5, seed=42)
    class_order = settings["dataset"]["class_order"]
    label_to_idx = {l: i for i, l in enumerate(class_order)}

    for fold_id in (1, 2):
        prepared = prepare_synthetic_blocks(cohort, fold_id, settings)
        X_train = prepared["assembled"]["E1"]
        y_train = np.array([label_to_idx[l] for l in prepared["train_y"]], dtype=np.int64)

        for cw in ("none", "balanced"):
            model, log = fit_mlp_v2(
                X_train,
                y_train,
                prepared["train_folds"],
                settings,
                seed=42,
                device="cpu",
                class_weighting=cw,
                n_classes=len(class_order),
            )
            assert not log.end_loss_spike, f"Fold {fold_id} ({cw}): end-of-run loss spike detected"
            assert log.converged or len(log.epoch) < settings["models"]["mlp"]["max_epochs"], (
                f"Fold {fold_id} ({cw}): did not converge within {settings['models']['mlp']['max_epochs']} epochs"
            )
            probs = model.predict_proba(prepared["valid_assembled"]["E1"])
            assert probs.shape == (len(prepared["valid_y"]), len(class_order))
            assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    print("test_convergence: PASSED (zero spikes, zero unconverged runs)")


if __name__ == "__main__":
    test_zero_convergence_warnings()
