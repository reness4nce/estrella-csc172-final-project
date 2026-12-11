"""Shortcut & confounding diagnostics for the v2 pipeline.

Implements:
  * Leave-One-Cultivar-Out (LOCO) training & evaluation on ADT45 and major cultivars.
  * Test-time metadata perturbation audit (variety masked -> unknown,
    age -> training median, variety randomly permuted).
"""

from __future__ import annotations

from typing import Callable, Sequence
import warnings

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score

from src.metadata_features import fit_transforms, metadata_columns
from src.train_v2 import fit_mlp_v2


def loco_evaluation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    varieties: np.ndarray,
    heldout_variety: str,
    class_order: Sequence[str],
) -> dict:
    """Score predictions on a held-out cultivar subset."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    varieties = np.asarray(varieties)
    mask = varieties == heldout_variety
    if int(mask.sum()) == 0:
        return {
            "variety": heldout_variety,
            "n_test": 0,
            "present_classes": 0,
            "ba": None,
            "accuracy": None,
            "per_class_recall": {},
            "per_class_support": {},
        }

    y_true_ho = y_true[mask]
    y_pred_ho = y_pred[mask]

    per_class_recall: dict[str, float | None] = {}
    per_class_support: dict[str, int] = {}
    recalls_present: list[float] = []
    for label in class_order:
        cls_mask = y_true_ho == label
        sup = int(cls_mask.sum())
        per_class_support[label] = sup
        if sup > 0:
            rec = float(np.mean(y_pred_ho[cls_mask] == label))
            per_class_recall[label] = rec
            recalls_present.append(rec)
        else:
            per_class_recall[label] = None

    ba = float(np.mean(recalls_present)) if recalls_present else None
    acc = float(accuracy_score(y_true_ho, y_pred_ho))
    return {
        "variety": heldout_variety,
        "n_test": int(mask.sum()),
        "present_classes": len(recalls_present),
        "ba": ba,
        "accuracy": acc,
        "per_class_recall": per_class_recall,
        "per_class_support": per_class_support,
    }


def run_loco_suite(
    cohort,
    cache_matrices: dict[str, np.ndarray],
    settings: dict,
    heldout_varieties: Sequence[str] = ("ADT45", "KarnatakaPonni", "Ponni", "AtchayaPonni"),
    seeds: Sequence[int] = (42, 102, 202),
    device: str = "cpu",
) -> dict:
    """Train E1 (visual-only) and E5 (visual+age+variety) under Leave-One-Cultivar-Out.

    All scalers, imputers, and OneHotEncoder are fit strictly on the training
    varieties, so the held-out cultivar maps automatically to the all-zero
    unknown variety encoding at test time. Internal early-stopping validation
    uses group-isolated fold IDs from the training rows.
    """
    photos = cohort.photos
    class_order = list(settings["dataset"]["class_order"])
    label_to_idx = {l: i for i, l in enumerate(class_order)}
    n_classes = len(class_order)

    labels = np.asarray([p.label for p in photos])
    y_idx = np.asarray([label_to_idx[p.label] for p in photos], dtype=np.int64)
    varieties = np.asarray([p.variety for p in photos], dtype=object)
    folds = np.asarray([p.fold for p in photos], dtype=np.int64)

    blocks = {
        "visual": np.asarray(cache_matrices["mobilenet"], dtype=np.float64),
        "handcrafted": np.asarray(cache_matrices["handcrafted"], dtype=np.float64),
    }
    blocks.update(metadata_columns(photos))

    results: dict[str, dict] = {}
    for variety in heldout_varieties:
        test_idx = np.flatnonzero(varieties == variety)
        train_idx = np.flatnonzero(varieties != variety)
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue

        transforms = fit_transforms(blocks, train_idx, settings["preprocessing"])
        tr_vis = transforms["visual"].transform(blocks["visual"][train_idx])
        te_vis = transforms["visual"].transform(blocks["visual"][test_idx])
        tr_age = transforms["age"].transform(blocks["age"][train_idx])
        te_age = transforms["age"].transform(blocks["age"][test_idx])
        tr_var = transforms["variety"].transform(blocks["variety"][train_idx])
        te_var = transforms["variety"].transform(blocks["variety"][test_idx])

        # Verify held-out variety maps strictly to all zeros in te_var
        assert np.all(te_var == 0.0), f"LOCO leakage: held-out variety {variety} encoded non-zero"

        X_tr_e1, X_te_e1 = tr_vis, te_vis
        X_tr_e5 = np.concatenate([tr_vis, tr_age, tr_var], axis=1)
        X_te_e5 = np.concatenate([te_vis, te_age, te_var], axis=1)

        seed_runs = {"E1": [], "E5": []}
        for seed in seeds:
            for exp_name, X_tr, X_te in (("E1", X_tr_e1, X_te_e1), ("E5", X_tr_e5, X_te_e5)):
                model, log = fit_mlp_v2(
                    X_tr,
                    y_idx[train_idx],
                    folds[train_idx],
                    settings,
                    seed=seed,
                    device=device,
                    class_weighting="none",
                    n_classes=n_classes,
                )
                preds_idx = model.predict(X_te)
                preds_lbl = np.asarray([class_order[i] for i in preds_idx])
                ev = loco_evaluation(labels[test_idx], preds_lbl, varieties[test_idx], variety, class_order)
                ev["seed"] = int(seed)
                ev["n_iter"] = len(log.epoch)
                ev["converged"] = log.converged
                seed_runs[exp_name].append(ev)

        summary_by_exp = {}
        for exp_name in ("E1", "E5"):
            runs = seed_runs[exp_name]
            bas = [r["ba"] for r in runs if r["ba"] is not None]
            accs = [r["accuracy"] for r in runs if r["accuracy"] is not None]
            per_cls_mean = {}
            for cls in class_order:
                vals = [r["per_class_recall"][cls] for r in runs if r["per_class_recall"].get(cls) is not None]
                per_cls_mean[cls] = float(np.mean(vals)) if vals else None
            summary_by_exp[exp_name] = {
                "mean_ba": float(np.mean(bas)) if bas else None,
                "sd_ba": float(np.std(bas, ddof=1)) if len(bas) > 1 else 0.0,
                "mean_accuracy": float(np.mean(accs)) if accs else None,
                "per_class_recall_mean": per_cls_mean,
                "seed_runs": runs,
            }

        e1_ba = summary_by_exp["E1"]["mean_ba"]
        e5_ba = summary_by_exp["E5"]["mean_ba"]
        results[variety] = {
            "variety": variety,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "cohort_share_pct": float(100.0 * len(test_idx) / len(photos)),
            "present_classes": int(seed_runs["E1"][0]["present_classes"]),
            "per_class_support": seed_runs["E1"][0]["per_class_support"],
            "E1": summary_by_exp["E1"],
            "E5": summary_by_exp["E5"],
            "delta_e5_minus_e1_pp": float((e5_ba - e1_ba) * 100.0) if (e1_ba is not None and e5_ba is not None) else None,
        }

    return results


def metadata_perturbation_audit(
    model_predict: Callable[[np.ndarray, dict], np.ndarray],
    X_clean: np.ndarray,
    y_true: np.ndarray,
    metadata: dict,
    class_order: Sequence[str],
    train_median_age: float,
    seed: int = 42,
) -> dict:
    """Test-time metadata perturbation audit on clean held-out rows.

    Evaluates a trained model when:
      (a) variety is masked to unknown ("__UNKNOWN__"),
      (b) age is replaced with training-fold median,
      (c) variety is randomly permuted across test samples,
      (d) both variety masked and age replaced with median.
    """
    n = len(y_true)
    rng = np.random.RandomState(seed)

    def _score(preds) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return float(balanced_accuracy_score(y_true, preds))

    md_clean = {
        "variety": np.asarray(metadata["variety"], dtype=object).copy(),
        "age": np.asarray(metadata["age"], dtype=np.float64).copy(),
    }
    ba_clean = _score(model_predict(X_clean, md_clean))

    md_masked = {
        "variety": np.array(["__UNKNOWN__"] * n, dtype=object),
        "age": md_clean["age"].copy(),
    }
    ba_masked = _score(model_predict(X_clean, md_masked))

    md_median_age = {
        "variety": md_clean["variety"].copy(),
        "age": np.full(n, float(train_median_age), dtype=np.float64),
    }
    ba_median = _score(model_predict(X_clean, md_median_age))

    perm_idx = rng.permutation(n)
    md_permuted = {
        "variety": md_clean["variety"][perm_idx],
        "age": md_clean["age"].copy(),
    }
    ba_permuted = _score(model_predict(X_clean, md_permuted))

    md_both = {
        "variety": np.array(["__UNKNOWN__"] * n, dtype=object),
        "age": np.full(n, float(train_median_age), dtype=np.float64),
    }
    ba_both = _score(model_predict(X_clean, md_both))

    return {
        "ba_clean": ba_clean,
        "ba_variety_masked": ba_masked,
        "ba_age_median": ba_median,
        "ba_variety_permuted": ba_permuted,
        "ba_both_masked": ba_both,
        "drop_variety_masked_pp": float((ba_clean - ba_masked) * 100.0),
        "drop_age_median_pp": float((ba_clean - ba_median) * 100.0),
        "drop_variety_permuted_pp": float((ba_clean - ba_permuted) * 100.0),
        "drop_both_masked_pp": float((ba_clean - ba_both) * 100.0),
    }
