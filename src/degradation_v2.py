"""Degradation feature extraction and re-evaluation for the v2 repaired pipeline.

Re-evaluates clean-trained models (E1, E3, E4, E5, E6, E7, with E2 reference) under:
  * sRGB darkening factors: 0.75, 0.50, 0.25
  * Gaussian blur sigmas: 1.0, 2.0, 4.0 px (kernels 7, 13, 25, reflect padding)
with intact metadata and NO retraining. Logs per-condition BA, clean-minus-degraded
drop, E5 - E1 fusion advantage (with Nadeau-Bengio t-test + McNemar), per-class
recall, and confusion matrices at sigma=4.0.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from time import perf_counter
import urllib.request
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from src.dataset import file_sha256, read_photo, verify_file
from src.image_features import (
    MobileNetFeatures,
    canonical_image,
    corruption_examples,
    handcrafted_features,
    setup_torch,
)
from src.stats_v2 import (
    compute_fold_dispersion,
    mcnemar_test,
    nadeau_bengio_corrected_ttest,
    paired_error_transitions,
)

CONDITION_DISPLAY = {
    "clean": "Clean",
    "darkening_0.75": "Darkening 0.75",
    "darkening_0.50": "Darkening 0.50",
    "darkening_0.25": "Darkening 0.25",
    "gaussian_blur_1.0": "Blur σ=1 px",
    "gaussian_blur_2.0": "Blur σ=2 px",
    "gaussian_blur_4.0": "Blur σ=4 px",
}

CONDITION_KEYS = (
    "clean",
    "darkening_0.75",
    "darkening_0.50",
    "darkening_0.25",
    "gaussian_blur_1.0",
    "gaussian_blur_2.0",
    "gaussian_blur_4.0",
)


def quantize(pixels: np.ndarray) -> np.ndarray:
    """floor(value + 0.5), clip to [0, 255], convert to uint8."""
    return np.clip(np.floor(pixels + 0.5), 0, 255).astype(np.uint8)


def apply_darkening(image: Image.Image, factor: float) -> Image.Image:
    """Multiply all sRGB channel values by factor, then quantize."""
    pixels = np.asarray(image, dtype=np.float32)
    return Image.fromarray(quantize(pixels * factor))


def apply_blur(image: Image.Image, sigma: float, kernel_size: int) -> Image.Image:
    """Gaussian blur on spatial axes only, reflect edges, truncate at ceil(3*sigma)."""
    radius = int(math.ceil(3 * sigma))
    if 2 * radius + 1 != kernel_size:
        raise ValueError(f"Kernel {kernel_size} != 2*{radius}+1")
    pixels = np.asarray(image, dtype=np.float32)
    blurred = gaussian_filter(
        pixels,
        sigma=sigma,
        radius=radius,
        axes=(0, 1),
        mode="reflect",
    )
    return Image.fromarray(quantize(blurred))


def ensure_mobilenet_weights(settings: dict, root: Path) -> Path:
    """Ensure the SHA-256-pinned MobileNetV3-Small checkpoint exists locally."""
    mn = settings["mobilenet"]
    ckpt = root / mn["weights_cache"]
    if ckpt.is_file():
        verify_file(ckpt, mn["weights_sha256"])
        return ckpt
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix(".download")
    print(f"Downloading MobileNetV3-Small weights from {mn['weights_url']} ...", flush=True)
    urllib.request.urlretrieve(mn["weights_url"], tmp)
    verify_file(tmp, mn["weights_sha256"])
    tmp.replace(ckpt)
    print(f"Verified MobileNetV3 weights at {ckpt}", flush=True)
    return ckpt


def build_or_load_feature_cache(
    cohort,
    settings: dict,
    root: Path,
    include_degraded: bool = False,
    num_workers: int = 4,
) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Cross-platform feature extractor & cache for clean and (optionally) 6 degraded conditions.

    Returns:
      caches: {condition_key: {"mobilenet": (N, 576) float32, "handcrafted": (N, 50) float32}}
      timings: dict with extraction wall-clock seconds.
    """
    n = len(cohort.photos)
    d_mn = int(settings["mobilenet"]["dimensions"])
    d_hc = int(settings["handcrafted"]["dimensions"])
    batch_size = int(settings["mobilenet"]["batch_size"])

    target_conditions = list(CONDITION_KEYS) if include_degraded else ["clean"]
    cache_root = root / settings["output"]["directory"] / "feature_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    missing_conditions = []
    for cond in target_conditions:
        cond_dir = cache_root / cond
        meta_path = cond_dir / "meta.json"
        mn_path = cond_dir / "mobilenet.npy"
        hc_path = cond_dir / "handcrafted.npy"
        if meta_path.is_file() and mn_path.is_file() and hc_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("status") == "complete"
                and meta.get("rows") == n
                and meta.get("folds_sha256") == settings["folds"]["sha256"]
            ):
                continue
        missing_conditions.append(cond)

    timings: dict[str, float] = {"clean_extraction_seconds": 0.0, "degraded_extraction_seconds": 0.0}

    if missing_conditions:
        ensure_mobilenet_weights(settings, root)
        setup_torch(settings)
        encoder = MobileNetFeatures(settings["mobilenet"], root)

        arrays: dict[str, dict[str, np.memmap]] = {}
        for cond in missing_conditions:
            cdir = cache_root / cond
            cdir.mkdir(parents=True, exist_ok=True)
            arrays[cond] = {
                "mobilenet": np.lib.format.open_memmap(
                    cdir / "mobilenet.npy", mode="w+", dtype=np.float32, shape=(n, d_mn)
                ),
                "handcrafted": np.lib.format.open_memmap(
                    cdir / "handcrafted.npy", mode="w+", dtype=np.float32, shape=(n, d_hc)
                ),
            }

        need_degraded_now = any(c != "clean" for c in missing_conditions)
        t_start = perf_counter()
        print(
            f"Extracting features for {len(missing_conditions)} condition(s) "
            f"({', '.join(missing_conditions)}) across {n:,} images ...",
            flush=True,
        )

        hc_cfg = settings["handcrafted"]
        canon_cfg = settings["canonical_images"]
        deg_cfg = settings["degradation"]

        def _make_handcrafted(img: Image.Image) -> np.ndarray:
            return handcrafted_features(img, hc_cfg)

        with ZipFile(cohort.archive) as archive, ThreadPoolExecutor(max_workers=num_workers) as pool:
            for offset in range(0, n, batch_size):
                end = min(offset + batch_size, n)
                photos_batch = cohort.photos[offset:end]
                raw_imgs = [read_photo(archive, p) for p in photos_batch]
                canon_imgs = list(pool.map(lambda im: canonical_image(im, canon_cfg), raw_imgs))

                if "clean" in arrays:
                    arrays["clean"]["mobilenet"][offset:end] = encoder(canon_imgs)
                    arrays["clean"]["handcrafted"][offset:end] = np.stack(
                        list(pool.map(_make_handcrafted, canon_imgs))
                    )

                if need_degraded_now:
                    degraded_batches = list(
                        pool.map(lambda im: dict(corruption_examples(im, deg_cfg)), canon_imgs)
                    )
                    for cond in missing_conditions:
                        if cond == "clean":
                            continue
                        imgs_c = [row[cond] for row in degraded_batches]
                        arrays[cond]["mobilenet"][offset:end] = encoder(imgs_c)
                        arrays[cond]["handcrafted"][offset:end] = np.stack(
                            list(pool.map(_make_handcrafted, imgs_c))
                        )

                if end == n or (offset // batch_size + 1) % 25 == 0:
                    elapsed = perf_counter() - t_start
                    print(
                        f"  Feature extraction: {end:,}/{n:,} images ({elapsed:.1f}s)",
                        flush=True,
                    )

        elapsed_total = perf_counter() - t_start
        if need_degraded_now:
            timings["degraded_extraction_seconds"] = elapsed_total
        else:
            timings["clean_extraction_seconds"] = elapsed_total

        for cond in missing_conditions:
            arrays[cond]["mobilenet"].flush()
            arrays[cond]["handcrafted"].flush()
            cdir = cache_root / cond
            meta = {
                "status": "complete",
                "condition": cond,
                "rows": n,
                "folds_sha256": settings["folds"]["sha256"],
                "mobilenet_sha256": file_sha256(cdir / "mobilenet.npy"),
                "handcrafted_sha256": file_sha256(cdir / "handcrafted.npy"),
                "extraction_seconds": elapsed_total,
            }
            (cdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        del arrays

    caches: dict[str, dict[str, np.ndarray]] = {}
    for cond in target_conditions:
        cdir = cache_root / cond
        caches[cond] = {
            "mobilenet": np.load(cdir / "mobilenet.npy", mmap_mode="r", allow_pickle=False),
            "handcrafted": np.load(cdir / "handcrafted.npy", mmap_mode="r", allow_pickle=False),
        }
    return caches, timings


def evaluate_degradation_suite(
    cohort,
    caches: dict[str, dict[str, np.ndarray]],
    fold_models: dict,
    fold_transforms: dict,
    folds: list[int],
    seeds: list[int],
    settings: dict,
) -> dict:
    """Re-evaluate clean-trained models on Clean + 6 degraded conditions with intact metadata.

    fold_models[(fold_id, seed)][exp_name] -> fitted model
    fold_transforms[fold_id] -> dict of clean-trained transforms + validation indices + metadata blocks
    """
    class_order = list(settings["dataset"]["class_order"])
    n_classes = len(class_order)
    eval_models = list(settings["degradation"]["models"])
    ref_model = settings["degradation"].get("contextual_reference", "E2")
    models_to_eval = eval_models + ([ref_model] if ref_model not in eval_models else [])

    n_total = len(cohort.photos)
    n_train_per_fold = int(round(n_total * 0.8))
    n_test_per_fold = n_total - n_train_per_fold

    summary: dict[str, dict] = {}
    sigma4_key = f"gaussian_blur_{float(settings['degradation'].get('confusion_sigma', 4.0)):.1f}"
    sigma4_confusions: dict[str, dict] = {}

    for cond in CONDITION_KEYS:
        if cond not in caches:
            continue
        disp = CONDITION_DISPLAY[cond]
        mn_all = np.asarray(caches[cond]["mobilenet"], dtype=np.float64)
        hc_all = np.asarray(caches[cond]["handcrafted"], dtype=np.float64)

        fold_scores: dict[str, dict[int, dict[int, float]]] = {
            m: {f: {} for f in folds} for m in models_to_eval
        }
        pooled_preds_by_seed: dict[str, dict[int, tuple[list[str], list[str]]]] = {
            m: {s: ([], []) for s in seeds} for m in models_to_eval
        }
        per_class_recalls: dict[str, list[dict[str, float]]] = {m: [] for m in models_to_eval}

        for fold_id in folds:
            ft = fold_transforms[fold_id]
            val_idx = ft["val_idx"]
            y_val_lbl = ft["valid_y"]
            tf = ft["transforms"]

            val_vis = tf["visual"].transform(mn_all[val_idx])
            val_hc = tf["handcrafted"].transform(hc_all[val_idx])
            val_age = ft["valid_blocks"]["age"]
            val_var = ft["valid_blocks"]["variety"]

            X_val_map = {
                "E1": val_vis,
                "E2": np.concatenate([val_age, val_var], axis=1),
                "E3": np.concatenate([val_vis, val_age], axis=1),
                "E4": np.concatenate([val_vis, val_var], axis=1),
                "E5": np.concatenate([val_vis, val_age, val_var], axis=1),
                "E6": val_hc,
            }

            for seed in seeds:
                models = fold_models[(fold_id, seed)]
                probs_cache: dict[str, np.ndarray] = {}

                for exp in models_to_eval:
                    if exp not in models:
                        continue
                    model = models[exp]
                    if exp == "E6":
                        preds_lbl = list(model.predict(X_val_map["E6"]))
                    elif exp == "E7":
                        p1 = probs_cache.get("E1")
                        if p1 is None:
                            p1 = models["E1"].predict_proba(X_val_map["E1"])
                            probs_cache["E1"] = p1
                        p2 = probs_cache.get("E2")
                        if p2 is None:
                            p2 = models["E2"].predict_proba(X_val_map["E2"])
                            probs_cache["E2"] = p2
                        preds_idx = model.predict(p1, p2)
                        preds_lbl = [class_order[i] for i in preds_idx]
                    else:
                        probs = model.predict_proba(X_val_map[exp])
                        probs_cache[exp] = probs
                        preds_idx = probs.argmax(axis=1)
                        preds_lbl = [class_order[i] for i in preds_idx]

                    ba = float(balanced_accuracy_score(y_val_lbl, preds_lbl))
                    fold_scores[exp][fold_id][seed] = ba
                    pooled_preds_by_seed[exp][seed][0].extend(list(y_val_lbl))
                    pooled_preds_by_seed[exp][seed][1].extend(preds_lbl)

                    y_arr = np.asarray(y_val_lbl)
                    p_arr = np.asarray(preds_lbl)
                    per_class_recalls[exp].append(
                        {
                            cls: float(np.mean(p_arr[y_arr == cls] == cls))
                            for cls in class_order
                            if np.any(y_arr == cls)
                        }
                    )

        cond_entry: dict[str, dict] = {}
        for exp in models_to_eval:
            if not any(fold_scores[exp][f] for f in folds):
                continue
            disp_stats = compute_fold_dispersion(fold_scores[exp])
            per_cls_avg = {
                cls: float(np.mean([r[cls] for r in per_class_recalls[exp] if cls in r]))
                for cls in class_order
            }
            cond_entry[exp] = {
                "mean_ba": disp_stats["mean"],
                "sd_ba": disp_stats["sd_fold"],
                "sd_seed": disp_stats["sd_seed_avg"],
                "sd_total": disp_stats["sd_total"],
                "min_ba": disp_stats["min"],
                "max_ba": disp_stats["max"],
                "fold_means": disp_stats["fold_means"],
                "per_class_recall": per_cls_avg,
            }

        # Paired E5 - E1 fusion advantage + Nadeau-Bengio + McNemar
        if "E5" in cond_entry and "E1" in cond_entry:
            deltas = np.array(
                [
                    (
                        float(np.mean(list(fold_scores["E5"][f].values())))
                        - float(np.mean(list(fold_scores["E1"][f].values())))
                    )
                    * 100.0
                    for f in folds
                ],
                dtype=np.float64,
            )
            t_stat, p_val, ci_lo, ci_hi = nadeau_bengio_corrected_ttest(
                deltas, n_train_per_fold, n_test_per_fold
            )
            # Pooled McNemar on seed[0] (canonical seed 42) + averaged transition counts across seeds
            mc_y, mc_e1 = pooled_preds_by_seed["E1"][seeds[0]]
            _, mc_e5 = pooled_preds_by_seed["E5"][seeds[0]]
            trans = paired_error_transitions(mc_y, mc_e1, mc_e5)
            mc_stat, mc_p, mc_exact = mcnemar_test(
                trans["n_corrected"], trans["n_introduced"], correction="continuity"
            )
            cond_entry["fusion_advantage_E5_minus_E1"] = {
                "mean_delta_pp": float(np.mean(deltas)),
                "sd_delta_pp": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "t_stat": t_stat,
                "p_value": p_val,
                "ci_lower_pp": ci_lo,
                "ci_upper_pp": ci_hi,
                "fold_wins": int(np.sum(deltas > 0)),
                "fold_losses": int(np.sum(deltas < 0)),
                "mcnemar_seed42": {
                    **trans,
                    "stat": mc_stat,
                    "p_value": mc_p,
                    "exact": mc_exact,
                },
            }

        if cond == sigma4_key:
            for exp in ("E1", "E5", "E7"):
                if exp in cond_entry:
                    yt, yp = pooled_preds_by_seed[exp][seeds[0]]
                    cm = confusion_matrix(yt, yp, labels=class_order)
                    row_sums = cm.sum(axis=1, keepdims=True)
                    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
                    sigma4_confusions[exp] = {
                        "labels": class_order,
                        "counts": cm.tolist(),
                        "row_normalized": np.round(cm_norm, 4).tolist(),
                    }

        summary[disp] = cond_entry

    # Compute clean-minus-degraded drops for every condition & model
    clean_entry = summary.get("Clean", {})
    for cond_disp, entry in summary.items():
        for exp in models_to_eval:
            if exp in entry and exp in clean_entry:
                entry[exp]["drop_from_clean_pp"] = float(
                    (clean_entry[exp]["mean_ba"] - entry[exp]["mean_ba"]) * 100.0
                )

    return {
        "conditions": summary,
        "sigma4_confusions": sigma4_confusions,
    }


def save_degradation_summary(results: dict, output_path: Path) -> None:
    """Save degradation results as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"Degradation summary saved: {output_path}", flush=True)
