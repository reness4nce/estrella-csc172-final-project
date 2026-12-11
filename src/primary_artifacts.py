"""Clean-run data identity, prediction schemas and atomic fit completion."""

import csv
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from src.dataset import ROOT, file_sha256, load_cohort, read_rows, verify_file
from src.feature_cache import cache_signature, json_bytes, load_clean_cache
from src.primary_models import predict


EXPECTED_FOLD_SIZES = {1: 2043, 2: 2061, 3: 2108, 4: 2006, 5: 2115}
MODEL = "model.joblib"
PREDICTIONS = "predictions.csv"
METRICS = "metrics.json"
TRAINING = "training.json"
COMPLETION = "completion.json"
FIT_FILES = (MODEL, PREDICTIONS, METRICS, TRAINING)
IDENTITY = ".clean_run_signature.json"
TRAINING_CODE = ("src/feature_assembly.py", "src/metadata_features.py", "src/primary_models.py",
                 "src/primary_metrics.py", "src/primary_artifacts.py", "scripts/train_classification.py")
PREDICTION_IDENTITY = ("image_id", "group_id", "fold_id", "experiment_id", "actual_label",
                       "predicted_label", "age", "variety", "image_condition")


@dataclass(frozen=True)
class OutputPaths:
    models: Path
    predictions: Path
    summaries: Path

    @classmethod
    def from_settings(cls, settings, alternate=None):
        if alternate is not None:
            return cls(*(alternate / folder for folder in ("models", "predictions", "summaries")))
        paths = settings["artifacts"]
        return cls(ROOT / paths["clean_model_output"], ROOT / paths["predictions"], ROOT / paths["summaries"])

    def fit(self, experiment, fold):
        return self.models / experiment / f"fold_{fold}"


def thaw_input(settings):
    cohort = load_cohort(settings)
    cache_identity = cache_signature(settings, ROOT)
    cache_path = ROOT / settings["artifacts"]["feature_cache"]
    matrices, metadata = load_clean_cache(cache_path, cohort, settings, cache_identity)
    folds = Counter(photo.fold for photo in cohort.photos)
    if dict(folds) != EXPECTED_FOLD_SIZES:
        raise ValueError(f"Frozen fold sizes changed: {folds}")
    source = {path: file_sha256(ROOT / path) for path in TRAINING_CODE}
    signature = {
        "schema_version": 1, "condition": settings["degradation"]["clean_condition"],
        "dataset": cache_identity["dataset"], "folds_sha256": cache_identity["folds_sha256"],
        "configuration_sha256": cache_identity["configuration_sha256"],
        "dependency_lock_sha256": cache_identity["dependency_lock_sha256"],
        "feature_cache_metadata_sha256": file_sha256(cache_path / "feature_cache_metadata.json"),
        "feature_cache_files": metadata["files"], "python": cache_identity["python"],
        "package_versions": cache_identity["package_versions"],
        "training_code_sha256": sha256(json_bytes(source)).hexdigest(), "training_files_sha256": source,
        "thread_settings": {"cpu_threads": settings["environment"]["cpu_threads"],
                            "torch_interop_threads": settings["environment"]["torch_interop_threads"]},
    }
    return cohort, matrices, signature


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def save_json(path, payload):
    with path.open("wb") as stream:
        stream.write(json_bytes(payload))
        stream.flush()
        os.fsync(stream.fileno())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_run_identity(paths, signature):
    identity = paths.models / IDENTITY
    if identity.exists():
        if read_json(identity) != signature:
            raise ValueError(f"Incompatible run identity in {identity}. Use a new --output directory.")
    elif any(paths.models.iterdir()):
        raise ValueError(f"Unidentified model directory {paths.models}. Use a new --output directory.")
    else:
        with TemporaryDirectory(prefix=".identity-", dir=paths.models) as directory:
            staged = Path(directory) / IDENTITY
            save_json(staged, signature)
            staged.rename(identity)


def score_columns(class_order):
    return tuple(f"{kind}_{label}" for kind in ("probability", "decision") for label in class_order)


def prediction_columns(class_order):
    return PREDICTION_IDENTITY + score_columns(class_order)


def expected_identity(photo, experiment, condition):
    return {
        "image_id": photo.image_id, "group_id": str(photo.similarity_group), "fold_id": str(photo.fold),
        "experiment_id": experiment, "actual_label": photo.label, "age": str(photo.age),
        "variety": photo.variety, "image_condition": condition,
    }


def make_prediction_rows(photos, labels, kind, scores, experiment, condition, class_order):
    rows = []
    for photo, label, values in zip(photos, labels, scores, strict=True):
        row = {**expected_identity(photo, experiment, condition), "predicted_label": str(label)}
        row.update({f"{kind}_{name}": float(value) for name, value in zip(class_order, values, strict=True)})
        rows.append(row)
    return rows


def check_prediction_rows(rows, photos, experiment, settings):
    class_order = settings["dataset"]["class_order"]
    condition = settings["degradation"]["clean_condition"]
    kind = "probability" if settings["experiments"][experiment]["estimator"] == "mlp" else "decision"
    unused = "decision" if kind == "probability" else "probability"
    for row, photo in zip(rows, photos, strict=True):
        expected = expected_identity(photo, experiment, condition)
        if any(row[key] != value for key, value in expected.items()) or row["predicted_label"] not in class_order:
            raise ValueError(f"Invalid held-out prediction for {experiment}, image {photo.image_id}")
        if any(row[f"{unused}_{c}"] != "" for c in class_order):
            raise ValueError(f"Unexpected score type for {experiment}, image {photo.image_id}")
    scores = np.asarray([[float(row[f"{kind}_{c}"]) for c in class_order] for row in rows])
    if not np.isfinite(scores).all():
        raise ValueError(f"Invalid model scores for {experiment}")
    if kind == "probability" and (np.any(scores < 0) or np.any(scores > 1)
                                  or not np.allclose(scores.sum(axis=1), 1, atol=1e-12, rtol=0)):
        raise ValueError(f"Invalid class probabilities for {experiment}")
    return scores


def check_completed(path, signature, experiment, fold, photos, settings):
    complete = read_json(path / COMPLETION)
    expected = {
        "status": "complete", "run_sha256": sha256(json_bytes(signature)).hexdigest(),
        "experiment_id": experiment, "fold_id": fold, "rows": len(photos),
    }
    if any(complete.get(key) != value for key, value in expected.items()) or set(complete["files"]) != set(FIT_FILES):
        raise ValueError(f"Incomplete or incompatible fit directory {path}")
    for filename, details in complete["files"].items():
        verify_file(path / filename, details["sha256"])
        if (path / filename).stat().st_size != details["bytes"]:
            raise ValueError(f"Incorrect file size for {path / filename}")
    rows = read_rows(path / PREDICTIONS, prediction_columns(settings["dataset"]["class_order"]))
    check_prediction_rows(rows, photos, experiment, settings)
    return complete, rows


def replay_model(path, raw_blocks, rows, settings, experiment, fold, feature_names):
    bundle = joblib.load(path / MODEL)
    classes = tuple(settings["dataset"]["class_order"])
    if (bundle.experiment_id != experiment or bundle.fold_id != fold or bundle.feature_names != feature_names
            or bundle.class_order != classes or bundle.input_blocks != tuple(settings["experiments"][experiment]["features"])):
        raise ValueError(f"Reloaded model schema disagrees with {path}")
    features = bundle.transform(raw_blocks)
    predictions, kind, scores = predict(bundle.estimator, features, classes)
    np.testing.assert_array_equal(predictions, [row["predicted_label"] for row in rows])
    saved = np.asarray([[float(row[f"{kind}_{label}"]) for label in classes] for row in rows])
    np.testing.assert_allclose(scores, saved, atol=1e-12, rtol=0)
    return features
