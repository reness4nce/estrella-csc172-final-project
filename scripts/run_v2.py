"""CLI entry point for the v2 repaired experimental pipeline.

Usage:
  python scripts/run_v2.py --smoke-test
  python scripts/run_v2.py --folds 1 2 3 4 5 --seeds 42 102 202 302 402
  python scripts/run_v2.py --folds 1 2 3 4 5 --seeds 42 102 202 302 402 --run-extended
  python scripts/run_v2.py --artifacts-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines_v2 import HistGBMWithPCA, StackedLateFusionModel  # noqa: E402
from src.dataset import load_cohort, read_settings  # noqa: E402
from src.degradation_v2 import (  # noqa: E402
    build_or_load_feature_cache,
    evaluate_degradation_suite,
    save_degradation_summary,
)
from src.diagnostics_v2 import metadata_perturbation_audit, run_loco_suite  # noqa: E402
from src.feature_assembly import prepare_fold  # noqa: E402
from src.figures_v2 import fig1_degradation  # noqa: E402
from src.image_features import feature_names  # noqa: E402
from src.primary_metrics import evaluate  # noqa: E402
from src.report_v2 import generate_report  # noqa: E402
from src.stats_v2 import (  # noqa: E402
    compute_fold_dispersion,
    mcnemar_test,
    nadeau_bengio_corrected_ttest,
    paired_error_transitions,
)
from src.tables_v2 import generate_tables  # noqa: E402
from src.train_v2 import fit_mlp_v2  # noqa: E402

CLASS_ORDER = (
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro",
)

EXPERIMENTS_MLP_PRIMARY = ("E1", "E2", "E3", "E4", "E5")
EXPERIMENTS_MLP_BAL = ("E1_bal", "E5_bal")
ALL_MLP_EXPERIMENTS = EXPERIMENTS_MLP_PRIMARY + EXPERIMENTS_MLP_BAL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="v2 repaired Paddy Doctor pipeline")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run Fold 1, seed 42 on synthetic data only.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="Outer folds to run (default: 1 2 3 4 5).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 102, 202, 302, 402],
        help="MLP random seeds (default: 42 102 202 302 402).",
    )
    parser.add_argument(
        "--run-extended",
        action="store_true",
        help="Include E7/E8 baselines, LOCO, metadata perturbation, and 6-condition degradation.",
    )
    parser.add_argument(
        "--artifacts-only",
        action="store_true",
        help="Regenerate figures, tables, and report from existing results_v2/metrics/.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device (cpu/cuda).")
    parser.add_argument("--workers", type=int, default=4, help="Thread workers for image extraction.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Synthetic smoke-test helpers (also used by unit tests)
# ---------------------------------------------------------------------------

def build_synthetic_cohort(
    n_per_class: int = 40,
    n_classes: int = 10,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """Build a small group-isolated synthetic cohort mirroring the real schema."""
    rng = np.random.RandomState(seed)
    class_labels = list(CLASS_ORDER[:n_classes])

    image_ids, labels, groups, fold_ids, ages, varieties = [], [], [], [], [], []
    visual_list, handcrafted_list = [], []

    for ci, label in enumerate(class_labels):
        for si in range(n_per_class):
            image_id = f"syn_{label}_{si:04d}.jpg"
            # Assign each sample to one of 10 groups per class so every fold has every class
            group_id = ci * (n_folds * 2) + (si % (n_folds * 2))
            fold = (group_id % n_folds) + 1
            age = int(rng.randint(45, 83))
            variety = f"VAR{rng.randint(1, 11):03d}"
            visual = rng.normal(loc=ci * 0.4, scale=1.0, size=576).astype(np.float64)
            handcrafted = rng.dirichlet(np.ones(50) + (ci == np.arange(50) % n_classes) * 2.0).astype(
                np.float64
            )
            image_ids.append(image_id)
            labels.append(label)
            groups.append(group_id)
            fold_ids.append(fold)
            ages.append(age)
            varieties.append(variety)
            visual_list.append(visual)
            handcrafted_list.append(handcrafted)

    return {
        "image_ids": np.array(image_ids),
        "labels": np.array(labels),
        "groups": np.array(groups),
        "fold_ids": np.array(fold_ids),
        "ages": np.array(ages, dtype=np.float64),
        "varieties": np.array(varieties, dtype=object),
        "visual": np.stack(visual_list),
        "handcrafted": np.stack(handcrafted_list),
        "class_labels": class_labels,
    }


def prepare_synthetic_blocks(cohort: dict, fold_id: int, settings: dict) -> dict:
    """Prepare train/val blocks for a synthetic fold, fitting transforms strictly on train."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    ids = cohort["image_ids"]
    labels = cohort["labels"]
    groups = cohort["groups"]
    folds = cohort["fold_ids"]

    training = np.flatnonzero(folds != fold_id)
    validation = np.flatnonzero(folds == fold_id)

    train_groups = set(groups[training].tolist())
    val_groups = set(groups[validation].tolist())
    assert not (train_groups & val_groups), "Group leakage across train/val"

    blocks = {
        "visual": cohort["visual"].astype(np.float64),
        "handcrafted": cohort["handcrafted"].astype(np.float64),
        "age": cohort["ages"].reshape(-1, 1),
        "variety": cohort["varieties"].reshape(-1, 1),
    }

    transforms = {
        "visual": StandardScaler().fit(blocks["visual"][training]),
        "handcrafted": StandardScaler().fit(blocks["handcrafted"][training]),
        "age": make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(
            blocks["age"][training]
        ),
        "variety": make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False),
        ).fit(blocks["variety"][training]),
    }

    def transform_block(name, idx):
        return transforms[name].transform(blocks[name][idx])

    exp_blocks = {
        "E1": ["visual"],
        "E2": ["age", "variety"],
        "E3": ["visual", "age"],
        "E4": ["visual", "variety"],
        "E5": ["visual", "age", "variety"],
        "E6": ["handcrafted"],
        "E1_bal": ["visual"],
        "E5_bal": ["visual", "age", "variety"],
    }

    train_assembled = {}
    valid_assembled = {}
    for exp, block_names in exp_blocks.items():
        train_assembled[exp] = np.concatenate([transform_block(bn, training) for bn in block_names], axis=1)
        valid_assembled[exp] = np.concatenate([transform_block(bn, validation) for bn in block_names], axis=1)

    return {
        "train_ids": ids[training],
        "valid_ids": ids[validation],
        "train_y": labels[training],
        "valid_y": labels[validation],
        "train_groups": groups[training],
        "valid_groups": groups[validation],
        "train_folds": folds[training],
        "transforms": transforms,
        "assembled": train_assembled,
        "valid_assembled": valid_assembled,
    }


def _build_svm(settings: dict) -> SVC:
    svm = settings["models"]["svm"]
    return SVC(
        kernel=svm["kernel"],
        C=float(svm["C"]),
        gamma=svm["gamma"],
        probability=bool(svm["probability"]),
        class_weight=svm["class_weight"],
        tol=float(svm["tol"]),
        shrinking=bool(svm["shrinking"]),
        cache_size=float(svm["cache_size_mib"]),
        max_iter=int(svm["max_iter"]),
    )


def run_smoke_test(settings: dict, results_dir: Path, device: str) -> bool:
    """Fast smoke test: Fold 1, seed 42, synthetic data covering MLP, SVM, E7, E8."""
    print("=" * 60)
    print("SMOKE TEST — Fold 1, seed 42, synthetic data")
    print("=" * 60)

    cohort = build_synthetic_cohort(n_per_class=40, n_classes=10, n_folds=5, seed=42)
    prepared = prepare_synthetic_blocks(cohort, 1, settings)
    class_labels = list(settings["dataset"]["class_order"])
    label_to_idx = {l: i for i, l in enumerate(class_labels)}
    y_train_idx = np.array([label_to_idx[l] for l in prepared["train_y"]], dtype=np.int64)

    res = {}
    fitted = {}
    for exp in ALL_MLP_EXPERIMENTS:
        cw = settings["experiments"][exp].get("class_weighting", "none")
        model, log = fit_mlp_v2(
            prepared["assembled"][exp],
            y_train_idx,
            prepared["train_folds"],
            settings,
            seed=42,
            device=device,
            class_weighting=cw,
            n_classes=len(class_labels),
        )
        assert not log.end_loss_spike, f"Smoke test: end-of-run loss spike in {exp}"
        assert log.converged or len(log.epoch) < settings["models"]["mlp"]["max_epochs"], (
            f"Smoke test: {exp} did not converge"
        )
        probs = model.predict_proba(prepared["valid_assembled"][exp])
        preds = [class_labels[i] for i in probs.argmax(axis=1)]
        m = evaluate(list(prepared["valid_y"]), preds, class_labels)
        fitted[exp] = model
        res[exp] = {
            "balanced_accuracy": m["overall"]["balanced_accuracy"],
            "n_iter": len(log.epoch),
            "best_epoch": log.best_epoch,
            "converged": log.converged,
            "end_loss_spike": log.end_loss_spike,
        }
        print(
            f"  {exp:6s}: BA={m['overall']['balanced_accuracy']:.4f}, "
            f"epochs={len(log.epoch):3d}, best={log.best_epoch:3d}, "
            f"converged={log.converged}, spike={log.end_loss_spike}"
        )

    # E6 SVM
    svm = _build_svm(settings)
    svm.fit(prepared["assembled"]["E6"], prepared["train_y"])
    preds_e6 = list(svm.predict(prepared["valid_assembled"]["E6"]))
    m6 = evaluate(list(prepared["valid_y"]), preds_e6, class_labels)
    res["E6"] = {"balanced_accuracy": m6["overall"]["balanced_accuracy"]}
    print(f"  {'E6':6s}: BA={m6['overall']['balanced_accuracy']:.4f} (RBF SVM)")

    # E7 Late-fusion stacking
    e7 = StackedLateFusionModel(C=1.0, seed=42)
    e7, e7_info = e7.fit_oof(
        prepared["assembled"]["E1"],
        prepared["assembled"]["E2"],
        y_train_idx,
        prepared["train_folds"],
        settings,
        seed=42,
        device=device,
        n_classes=len(class_labels),
    )
    p1 = fitted["E1"].predict_proba(prepared["valid_assembled"]["E1"])
    p2 = fitted["E2"].predict_proba(prepared["valid_assembled"]["E2"])
    preds_e7 = [class_labels[i] for i in e7.predict(p1, p2)]
    m7 = evaluate(list(prepared["valid_y"]), preds_e7, class_labels)
    res["E7"] = {
        "balanced_accuracy": m7["overall"]["balanced_accuracy"],
        "n_trainable_params": e7_info["n_trainable_params"],
    }
    print(f"  {'E7':6s}: BA={m7['overall']['balanced_accuracy']:.4f} (params={e7_info['n_trainable_params']})")

    # E8 HistGBM + train-only PCA
    e8 = HistGBMWithPCA(n_pca_components=50, seed=42)
    e8.fit(prepared["assembled"]["E1"], prepared["assembled"]["E2"], y_train_idx)
    preds_e8 = [class_labels[i] for i in e8.predict(prepared["valid_assembled"]["E1"], prepared["valid_assembled"]["E2"])]
    m8 = evaluate(list(prepared["valid_y"]), preds_e8, class_labels)
    res["E8"] = {"balanced_accuracy": m8["overall"]["balanced_accuracy"]}
    print(f"  {'E8':6s}: BA={m8['overall']['balanced_accuracy']:.4f} (PCA50 + HistGBM)")

    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "smoke_test_results.json").open("w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("\nAll smoke-test assertions passed.")
    return True


# ---------------------------------------------------------------------------
# Full real-data v2 pipeline
# ---------------------------------------------------------------------------

def aggregate_and_test(
    exp_records: dict,
    pooled_preds: dict,
    folds: list[int],
    seeds: list[int],
    settings: dict,
    n_samples: int,
    n_varieties: int,
    varieties_list: list[str],
    runtimes: dict,
) -> tuple[dict, list[dict]]:
    """Aggregate fold x seed metrics and run Nadeau-Bengio + McNemar tests."""
    exp_summary: dict[str, dict] = {}
    fold_ba_map: dict[str, dict[int, dict[int, float]]] = {}

    for exp, recs in exp_records.items():
        ba_fs: dict[int, dict[int, float]] = {f: {} for f in folds}
        acc_fs: dict[int, dict[int, float]] = {f: {} for f in folds}
        f1_fs: dict[int, dict[int, float]] = {f: {} for f in folds}
        prec_fs: dict[int, dict[int, float]] = {f: {} for f in folds}
        epochs_list, best_list = [], []
        n_conv = 0
        n_spikes = 0
        input_dim = None

        for (fold_id, seed), r in recs.items():
            ba_fs[fold_id][seed] = r["balanced_accuracy"]
            acc_fs[fold_id][seed] = r["accuracy"]
            f1_fs[fold_id][seed] = r["macro_f1"]
            prec_fs[fold_id][seed] = r["macro_precision"]
            input_dim = r.get("input_dim", input_dim)
            if "n_iter" in r:
                epochs_list.append(r["n_iter"])
                best_list.append(r["best_epoch"])
                n_conv += int(bool(r["converged"]))
                n_spikes += int(bool(r["end_loss_spike"]))

        fold_ba_map[exp] = ba_fs
        exp_summary[exp] = {
            "input_dim": input_dim,
            "ba": compute_fold_dispersion(ba_fs),
            "accuracy": compute_fold_dispersion(acc_fs),
            "macro_f1": compute_fold_dispersion(f1_fs),
            "macro_precision": compute_fold_dispersion(prec_fs),
            "n_fits": len(recs),
            "n_converged": n_conv if epochs_list else None,
            "n_spikes": n_spikes if epochs_list else 0,
            "mean_epochs": float(np.mean(epochs_list)) if epochs_list else None,
            "mean_best_epoch": float(np.mean(best_list)) if best_list else None,
        }

    # Build contrast list (6 primary + balanced + extended)
    contrast_specs = list(settings["evaluation"]["paired_contrasts"])
    for extra in (
        {"add": ["E5_bal"], "subtract": ["E1_bal"], "label": "E5_bal - E1_bal"},
        {"add": ["E7"], "subtract": ["E1"], "label": "E7 - E1"},
        {"add": ["E8"], "subtract": ["E1"], "label": "E8 - E1"},
    ):
        if extra["add"][0] in fold_ba_map and extra["subtract"][0] in fold_ba_map:
            contrast_specs.append(extra)

    n_train_per_fold = int(round(n_samples * 0.8))
    n_test_per_fold = n_samples - n_train_per_fold
    canonical_seed = seeds[0]

    contrast_results: list[dict] = []
    for ct in contrast_specs:
        add_exp = ct["add"][0]
        ref_exp = ct["subtract"][0]
        if add_exp not in fold_ba_map or ref_exp not in fold_ba_map:
            continue

        fold_deltas = []
        wins = losses = ties = 0
        for f in folds:
            add_mean = float(np.mean(list(fold_ba_map[add_exp][f].values())))
            ref_mean = float(np.mean(list(fold_ba_map[ref_exp][f].values())))
            delta = (add_mean - ref_mean) * 100.0
            fold_deltas.append(delta)
            if delta > 0:
                wins += 1
            elif delta < 0:
                losses += 1
            else:
                ties += 1

        t_stat, p_val, ci_lo, ci_hi = nadeau_bengio_corrected_ttest(
            np.asarray(fold_deltas, dtype=np.float64),
            n_train_per_fold,
            n_test_per_fold,
        )

        # Pooled McNemar on canonical seed (seed 42) across all outer folds
        mc_entry = None
        if canonical_seed in pooled_preds.get(add_exp, {}) and canonical_seed in pooled_preds.get(ref_exp, {}):
            y_true, pred_add = pooled_preds[add_exp][canonical_seed]
            _, pred_ref = pooled_preds[ref_exp][canonical_seed]
            trans = paired_error_transitions(y_true, pred_ref, pred_add)
            mc_stat, mc_p, mc_exact = mcnemar_test(
                trans["n_corrected"],
                trans["n_introduced"],
                correction=settings["evaluation"].get("mcnemar_correction", "continuity"),
            )
            net_c = trans["n_corrected"] - trans["n_introduced"]
            mc_entry = {
                **trans,
                "net_correct": int(net_c),
                "correctness_change_pp": float(100.0 * net_c / max(trans["n"], 1)),
                "stat": mc_stat,
                "p_value": mc_p,
                "exact": mc_exact,
                "correction_used": "exact" if mc_exact else settings["evaluation"].get("mcnemar_correction", "continuity"),
                "seed": canonical_seed,
            }

        contrast_results.append(
            {
                "label": ct["label"],
                "add": add_exp,
                "subtract": ref_exp,
                "n_folds": len(folds),
                "n_seeds": len(seeds),
                "mean_delta_pp": float(np.mean(fold_deltas)),
                "sd_delta_pp": float(np.std(fold_deltas, ddof=1)) if len(fold_deltas) > 1 else 0.0,
                "fold_deltas_pp": {str(f): float(d) for f, d in zip(folds, fold_deltas)},
                "t_stat": t_stat,
                "p_value": p_val,
                "ci_lower_pp": ci_lo,
                "ci_upper_pp": ci_hi,
                "fold_wins": wins,
                "fold_losses": losses,
                "fold_ties": ties,
                "mcnemar": mc_entry,
            }
        )

    summary_payload = {
        "schema_version": 2,
        "n_samples": n_samples,
        "n_varieties": n_varieties,
        "varieties": varieties_list,
        "folds": folds,
        "seeds": seeds,
        "experiments": exp_summary,
        "runtimes": runtimes,
    }
    return summary_payload, contrast_results


def run_full_pipeline(args: argparse.Namespace, settings: dict, results_dir: Path) -> None:
    """Execute the full v2 pipeline on the verified Paddy Doctor cohort."""
    folds = list(args.folds)
    seeds = list(args.seeds)
    class_order = list(settings["dataset"]["class_order"])
    label_to_idx = {l: i for i, l in enumerate(class_order)}
    n_classes = len(class_order)

    metrics_dir = results_dir / "metrics"
    logs_dir = results_dir / "logs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Running v2 pipeline: folds={folds}, seeds={seeds}, "
        f"extended={args.run_extended}, device={args.device}",
        flush=True,
    )
    cohort = load_cohort(settings, root=ROOT)
    varieties_all = sorted({p.variety for p in cohort.photos})
    n_varieties = len(varieties_all)
    print(
        f"Verified cohort: {len(cohort.photos):,} retained images, "
        f"{n_classes} classes, {n_varieties} unique varieties ({', '.join(varieties_all)})",
        flush=True,
    )

    caches, extract_timings = build_or_load_feature_cache(
        cohort,
        settings,
        ROOT,
        include_degraded=args.run_extended,
        num_workers=args.workers,
    )
    clean_cache = caches["clean"]
    names = feature_names(settings)

    runtimes = {
        "clean_extraction_seconds": extract_timings.get("clean_extraction_seconds", 0.0),
        "degraded_extraction_seconds": extract_timings.get("degraded_extraction_seconds", 0.0),
        "primary_training_seconds": 0.0,
        "extended_baselines_seconds": 0.0,
        "diagnostics_seconds": 0.0,
        "degradation_eval_seconds": 0.0,
        "artifacts_seconds": 0.0,
    }

    exp_records: dict[str, dict] = {exp: {} for exp in (*ALL_MLP_EXPERIMENTS, "E6")}
    if args.run_extended:
        exp_records["E7"] = {}
        exp_records["E8"] = {}
    pooled_preds: dict[str, dict[int, tuple[list[str], list[str]]]] = {
        exp: {s: ([], []) for s in seeds} for exp in exp_records
    }
    train_logs_out: dict[str, dict] = {}
    fold_models: dict[tuple[int, int], dict] = {}
    fold_transforms: dict[int, dict] = {}

    photo_folds = np.asarray([p.fold for p in cohort.photos], dtype=np.int64)
    photo_ages = np.asarray([p.age for p in cohort.photos], dtype=np.float64)
    photo_varieties = np.asarray([p.variety for p in cohort.photos], dtype=object)

    # ---- Stage 1: Primary MLP (E1-E5, E1_bal, E5_bal) + E6 SVM ----
    t_prim = time.perf_counter()
    for fold_id in folds:
        pf = prepare_fold(cohort, clean_cache, fold_id, settings, names)
        tr_idx = pf.training_indices
        val_idx = pf.validation_indices
        train_fold_ids = photo_folds[tr_idx]

        fold_transforms[fold_id] = {
            "train_idx": tr_idx,
            "val_idx": val_idx,
            "valid_y": pf.labels[val_idx],
            "transforms": pf.transforms,
            "valid_blocks": pf.validation_blocks,
            "train_median_age": float(np.median(photo_ages[tr_idx])),
            "valid_raw_age": photo_ages[val_idx],
            "valid_raw_variety": photo_varieties[val_idx],
        }

        # E6 RBF SVM (deterministic per fold)
        e6_in = pf.assemble("E6")
        svm = _build_svm(settings)
        svm.fit(e6_in.train_x, e6_in.train_y)
        preds_e6 = list(svm.predict(e6_in.valid_x))
        m6 = evaluate(list(e6_in.valid_y), preds_e6, class_order)
        for seed in seeds:
            fold_models.setdefault((fold_id, seed), {})["E6"] = svm
            exp_records["E6"][(fold_id, seed)] = {
                **m6["overall"],
                "input_dim": int(e6_in.train_x.shape[1]),
            }
            pooled_preds["E6"][seed][0].extend(list(e6_in.valid_y))
            pooled_preds["E6"][seed][1].extend(preds_e6)

        # MLPs across all seeds
        assembled_cache = {exp: pf.assemble(exp) for exp in ALL_MLP_EXPERIMENTS}
        y_train_idx = np.asarray([label_to_idx[l] for l in assembled_cache["E1"].train_y], dtype=np.int64)

        for seed in seeds:
            models_fs = fold_models.setdefault((fold_id, seed), {})
            for exp in ALL_MLP_EXPERIMENTS:
                inp = assembled_cache[exp]
                cw = settings["experiments"][exp].get("class_weighting", "none")
                model, log = fit_mlp_v2(
                    inp.train_x,
                    y_train_idx,
                    train_fold_ids,
                    settings,
                    seed=seed,
                    device=args.device,
                    class_weighting=cw,
                    n_classes=n_classes,
                )
                assert not log.end_loss_spike, f"Loss spike detected: {exp} fold {fold_id} seed {seed}"
                probs = model.predict_proba(inp.valid_x)
                preds_lbl = [class_order[i] for i in probs.argmax(axis=1)]
                m = evaluate(list(inp.valid_y), preds_lbl, class_order)

                models_fs[exp] = model
                exp_records[exp][(fold_id, seed)] = {
                    **m["overall"],
                    "input_dim": int(inp.train_x.shape[1]),
                    "n_iter": len(log.epoch),
                    "best_epoch": log.best_epoch,
                    "best_val_ba": log.best_val_ba,
                    "converged": log.converged,
                    "end_loss_spike": log.end_loss_spike,
                    "inner_val_fold": log.inner_val_fold,
                }
                pooled_preds[exp][seed][0].extend(list(inp.valid_y))
                pooled_preds[exp][seed][1].extend(preds_lbl)
                train_logs_out[f"{exp}_fold{fold_id}_seed{seed}"] = {
                    "best_epoch": log.best_epoch,
                    "n_epochs": len(log.epoch),
                    "best_val_ba": log.best_val_ba,
                    "best_val_loss": log.best_val_loss,
                    "converged": log.converged,
                    "end_loss_spike": log.end_loss_spike,
                    "inner_val_fold": log.inner_val_fold,
                    "final_lr": log.lr[-1] if log.lr else None,
                }

        e1_f = float(np.mean([exp_records["E1"][(fold_id, s)]["balanced_accuracy"] for s in seeds]))
        e3_f = float(np.mean([exp_records["E3"][(fold_id, s)]["balanced_accuracy"] for s in seeds]))
        e5_f = float(np.mean([exp_records["E5"][(fold_id, s)]["balanced_accuracy"] for s in seeds]))
        print(
            f"  Fold {fold_id} complete: E1={e1_f*100:.2f}%, E3={e3_f*100:.2f}%, "
            f"E5={e5_f*100:.2f}%, E6={m6['overall']['balanced_accuracy']*100:.2f}%",
            flush=True,
        )

    runtimes["primary_training_seconds"] = time.perf_counter() - t_prim

    # ---- Stage 2: Extended Baselines (E7, E8) ----
    if args.run_extended:
        t_ext = time.perf_counter()
        print("Running extended baselines (E7 late-fusion stacking, E8 PCA+HistGBM) ...", flush=True)
        for fold_id in folds:
            pf = prepare_fold(cohort, clean_cache, fold_id, settings, names)
            tr_idx = pf.training_indices
            train_fold_ids = photo_folds[tr_idx]
            e1_in = pf.assemble("E1")
            e2_in = pf.assemble("E2")
            y_train_idx = np.asarray([label_to_idx[l] for l in e1_in.train_y], dtype=np.int64)

            for seed in seeds:
                models_fs = fold_models[(fold_id, seed)]
                # E7: group-aware inner-OOF stacking
                e7 = StackedLateFusionModel(C=1.0, seed=seed)
                e7, e7_info = e7.fit_oof(
                    e1_in.train_x,
                    e2_in.train_x,
                    y_train_idx,
                    train_fold_ids,
                    settings,
                    seed=seed,
                    device=args.device,
                    n_classes=n_classes,
                )
                p1_val = models_fs["E1"].predict_proba(e1_in.valid_x)
                p2_val = models_fs["E2"].predict_proba(e2_in.valid_x)
                preds_e7 = [class_order[i] for i in e7.predict(p1_val, p2_val)]
                m7 = evaluate(list(e1_in.valid_y), preds_e7, class_order)
                models_fs["E7"] = e7
                exp_records["E7"][(fold_id, seed)] = {
                    **m7["overall"],
                    "input_dim": 2 * n_classes,
                    "n_trainable_params": e7_info["n_trainable_params"],
                }
                pooled_preds["E7"][seed][0].extend(list(e1_in.valid_y))
                pooled_preds["E7"][seed][1].extend(preds_e7)

                # E8: train-only PCA(50) + HistGradientBoosting
                e8 = HistGBMWithPCA(n_pca_components=50, seed=seed)
                e8.fit(e1_in.train_x, e2_in.train_x, y_train_idx)
                preds_e8 = [class_order[i] for i in e8.predict(e1_in.valid_x, e2_in.valid_x)]
                m8 = evaluate(list(e1_in.valid_y), preds_e8, class_order)
                models_fs["E8"] = e8
                exp_records["E8"][(fold_id, seed)] = {
                    **m8["overall"],
                    "input_dim": int(50 + e2_in.train_x.shape[1]),
                }
                pooled_preds["E8"][seed][0].extend(list(e1_in.valid_y))
                pooled_preds["E8"][seed][1].extend(preds_e8)

            e7_f = float(np.mean([exp_records["E7"][(fold_id, s)]["balanced_accuracy"] for s in seeds]))
            e8_f = float(np.mean([exp_records["E8"][(fold_id, s)]["balanced_accuracy"] for s in seeds]))
            print(f"  Extended Fold {fold_id}: E7={e7_f*100:.2f}%, E8={e8_f*100:.2f}%", flush=True)

        runtimes["extended_baselines_seconds"] = time.perf_counter() - t_ext

        # ---- Stage 3: Shortcut & Confounding Diagnostics (LOCO + Perturbation) ----
        t_diag = time.perf_counter()
        print("Running shortcut diagnostics (LOCO + test-time metadata perturbation) ...", flush=True)
        loco_results = run_loco_suite(
            cohort,
            clean_cache,
            settings,
            heldout_varieties=("ADT45", "KarnatakaPonni", "Ponni", "AtchayaPonni"),
            seeds=seeds[:3],
            device=args.device,
        )

        # Metadata perturbation audit across all outer folds & seeds for E5, E4, E3, E2, E7
        pert_models = ("E5", "E4", "E3", "E2", "E7")
        pert_runs: dict[str, list[dict]] = {m: [] for m in pert_models}
        for fold_id in folds:
            ft = fold_transforms[fold_id]
            tf = ft["transforms"]
            val_vis = ft["valid_blocks"]["visual"]
            y_val_lbl = ft["valid_y"]
            raw_md = {"age": ft["valid_raw_age"], "variety": ft["valid_raw_variety"]}
            tr_med_age = ft["train_median_age"]

            for seed in seeds:
                models_fs = fold_models[(fold_id, seed)]
                for exp_name in pert_models:
                    if exp_name not in models_fs:
                        continue
                    mdl = models_fs[exp_name]

                    def _make_predictor(ename: str, model_obj, mfs: dict):
                        def _predict(_x_unused, md_dict):
                            age_col = tf["age"].transform(
                                np.asarray(md_dict["age"], dtype=np.float64).reshape(-1, 1)
                            )
                            var_col = tf["variety"].transform(
                                np.asarray(md_dict["variety"], dtype=object).reshape(-1, 1)
                            )
                            if ename == "E2":
                                X_in = np.concatenate([age_col, var_col], axis=1)
                                idx = model_obj.predict(X_in)
                            elif ename == "E3":
                                X_in = np.concatenate([val_vis, age_col], axis=1)
                                idx = model_obj.predict(X_in)
                            elif ename == "E4":
                                X_in = np.concatenate([val_vis, var_col], axis=1)
                                idx = model_obj.predict(X_in)
                            elif ename == "E5":
                                X_in = np.concatenate([val_vis, age_col, var_col], axis=1)
                                idx = model_obj.predict(X_in)
                            elif ename == "E7":
                                p1 = mfs["E1"].predict_proba(val_vis)
                                p2 = mfs["E2"].predict_proba(np.concatenate([age_col, var_col], axis=1))
                                idx = model_obj.predict(p1, p2)
                            else:
                                raise ValueError(ename)
                            return np.asarray([class_order[i] for i in idx])

                        return _predict

                    audit = metadata_perturbation_audit(
                        _make_predictor(exp_name, mdl, models_fs),
                        val_vis,
                        y_val_lbl,
                        raw_md,
                        class_order,
                        train_median_age=tr_med_age,
                        seed=seed,
                    )
                    pert_runs[exp_name].append(audit)

        pert_summary = {}
        for exp_name, runs in pert_runs.items():
            if not runs:
                continue
            keys = runs[0].keys()
            pert_summary[exp_name] = {k: float(np.mean([r[k] for r in runs])) for k in keys}

        diagnostics_payload = {"loco": loco_results, "perturbation": pert_summary}
        (metrics_dir / "diagnostics.json").write_text(
            json.dumps(diagnostics_payload, indent=2) + "\n", encoding="utf-8"
        )
        runtimes["diagnostics_seconds"] = time.perf_counter() - t_diag
        print(f"Diagnostics saved ({runtimes['diagnostics_seconds']:.1f}s).", flush=True)

        # ---- Stage 4: Controlled Image Degradation Re-Evaluation ----
        t_deg = time.perf_counter()
        print("Evaluating clean-trained models across Clean + 6 degradation conditions ...", flush=True)
        deg_results = evaluate_degradation_suite(
            cohort, caches, fold_models, fold_transforms, folds, seeds, settings
        )
        save_degradation_summary(deg_results, metrics_dir / "degradation_summary.json")
        runtimes["degradation_eval_seconds"] = time.perf_counter() - t_deg
        print(f"Degradation re-evaluation complete ({runtimes['degradation_eval_seconds']:.1f}s).", flush=True)

    # ---- Stage 5: Aggregate, Stat Tests, and Publication Artifacts ----
    summary_payload, contrast_results = aggregate_and_test(
        exp_records,
        pooled_preds,
        folds,
        seeds,
        settings,
        n_samples=len(cohort.photos),
        n_varieties=n_varieties,
        varieties_list=varieties_all,
        runtimes=runtimes,
    )
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    (metrics_dir / "contrasts.json").write_text(
        json.dumps(contrast_results, indent=2) + "\n", encoding="utf-8"
    )
    (logs_dir / "train_logs_summary.json").write_text(
        json.dumps(train_logs_out, indent=2) + "\n", encoding="utf-8"
    )

    t_art = time.perf_counter()
    fig1_degradation(results_dir)
    generate_tables(results_dir, settings)
    runtimes["artifacts_seconds"] = time.perf_counter() - t_art
    summary_payload["runtimes"] = runtimes
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    generate_report(results_dir, settings)

    print("\n=== v2 Pipeline Complete ===")
    for exp in ("E1", "E2", "E3", "E4", "E5", "E6", "E1_bal", "E5_bal", "E7", "E8"):
        if exp in summary_payload["experiments"]:
            ba = summary_payload["experiments"][exp]["ba"]
            print(
                f"  {exp:6s}: BA = {ba['mean']*100:.2f}% ± {ba['sd_fold']*100:.2f}% "
                f"(seed SD {ba['sd_seed_avg']*100:.2f}%)"
            )


def main() -> None:
    args = parse_args()
    settings = read_settings(ROOT)
    results_dir = ROOT / settings["output"]["directory"]

    if args.smoke_test:
        run_smoke_test(settings, results_dir, args.device)
        return

    if args.artifacts_only:
        print(f"Generating publication artifacts from {results_dir / 'metrics'} ...")
        fig1_degradation(results_dir)
        generate_tables(results_dir, settings)
        generate_report(results_dir, settings)
        return

    run_full_pipeline(args, settings, results_dir)


if __name__ == "__main__":
    main()
