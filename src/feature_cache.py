"""Fingerprints, integrity checks and readers for the clean feature bundle."""

import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from platform import python_version

import numpy as np

from src.dataset import CONFIG_PATH, file_sha256, read_rows, verify_file
from src.image_features import feature_names, histogram_blocks


MATRICES = {"mobilenet": "mobilenet_clean.npy", "handcrafted": "handcrafted_clean.npy"}
INDEX = "feature_manifest.csv"
NAMES = "feature_names.json"
METADATA = "feature_cache_metadata.json"
CODE_FILES = ("src/dataset.py", "src/image_features.py", "src/feature_cache.py", "scripts/extract_features.py")
CACHE_SCHEMA = 1
HISTOGRAM_ATOL = 2e-7
NEAR_CONSTANT_STD = 1e-8


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def dimensions(settings):
    return {"mobilenet": settings["mobilenet"]["dimensions"],
            "handcrafted": settings["handcrafted"]["dimensions"]}


def cache_signature(settings, root):
    dataset, env = settings["dataset"], settings["environment"]
    lock = root / env["dependency_lock"]
    if python_version() != env["interpreter"]:
        raise ValueError(f"Expected Python {env['interpreter']}, found {python_version()}")
    installed = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        if " @ " in line:
            name = line.split(" @ ", 1)[0]
            expected = env[f"{name}_version"]
        else:
            name, expected = line.split("==", 1)
        installed[name] = version(name)
        if installed[name] != expected:
            raise ValueError(f"Expected {name} {expected}, found {installed[name]}")
    verify_file(root / settings["mobilenet"]["weights_cache"], settings["mobilenet"]["weights_sha256"])
    source_files = {name: file_sha256(root / name) for name in CODE_FILES}
    preprocessing = {key: settings[key] for key in ("canonical_images", "mobilenet", "handcrafted")}
    preprocessing["clean_condition"] = settings["degradation"]["clean_condition"]
    return {
        "schema_version": CACHE_SCHEMA,
        "condition": settings["degradation"]["clean_condition"],
        "dataset": {"archive_sha256": dataset["images_zip_sha256"], "csv_sha256": dataset["csv_sha256"],
                    "dataset_manifest_sha256": dataset["manifest_sha256"]},
        "folds_sha256": settings["folds"]["sha256"],
        "configuration_sha256": file_sha256(root / CONFIG_PATH),
        "preprocessing_sha256": sha256(json_bytes(preprocessing)).hexdigest(),
        "dependency_lock_sha256": file_sha256(lock),
        "code_version_sha256": sha256(json_bytes(source_files)).hexdigest(),
        "source_files_sha256": source_files,
        "python": python_version(),
        "package_versions": installed,
        "device": settings["mobilenet"]["device"],
    }


def write_index(path, image_ids):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["image_id"])
        writer.writerows((image_id,) for image_id in image_ids)


def validate_values(values, name, settings, rows):
    expected = (rows, dimensions(settings)[name])
    if values.dtype != np.float32 or values.shape != expected or not np.isfinite(values).all():
        raise ValueError(f"Invalid {name} values. Expected finite float32 with shape {expected}")
    if name == "handcrafted":
        if values.min() < 0 or values.max() > 1:
            raise ValueError("Handcrafted histogram values fall outside [0, 1]")
        for block, error in histogram_errors(values, settings).items():
            if error > HISTOGRAM_ATOL:
                raise ValueError(f"{block} histogram is not normalized per image")


def histogram_errors(values, settings):
    errors, start = {}, 0
    for block, width in histogram_blocks(settings["handcrafted"]):
        totals = values[:, start:start + width].sum(axis=1, dtype=np.float64)
        errors[block] = float(np.abs(totals - 1).max())
        start += width
    return errors


def describe_matrix(values):
    std = values.std(axis=0, dtype=np.float64)
    constant = np.ptp(values, axis=0) == 0
    norms = np.linalg.norm(values.astype(np.float64), axis=1)
    quantiles = np.percentile(norms, [0, 5, 25, 50, 75, 95, 100])
    return {
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean(dtype=np.float64)),
        "std": float(values.std(dtype=np.float64)),
        "constant_columns": int(constant.sum()),
        "nonconstant_columns_with_std_le_1e-8": int(((std <= NEAR_CONSTANT_STD) & ~constant).sum()),
        "non_finite": int((~np.isfinite(values)).sum()),
        "l2_norm_quantiles": dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                                      quantiles.tolist(), strict=True)),
        "l2_norm_mean": float(norms.mean()),
        "l2_norm_std": float(norms.std()),
    }


def load_clean_cache(directory, cohort, settings, signature):
    """Open a complete compatible bundle and verify checksums and aligned IDs."""
    metadata = json.loads((directory / METADATA).read_text(encoding="utf-8"))
    if metadata.get("status") != "complete" or metadata.get("signature") != signature:
        raise ValueError(f"Cache incomplete or stale: {directory}. Rebuild in a new output directory.")
    for name in (INDEX, NAMES, *MATRICES.values()):
        verify_file(directory / name, metadata["files"][name]["sha256"])
        if (directory / name).stat().st_size != metadata["files"][name]["bytes"]:
            raise ValueError(f"Unexpected file size for {name}")
    ids = tuple(row["image_id"] for row in read_rows(directory / INDEX, ("image_id",)))
    if ids != cohort.image_ids or len(ids) != len(set(ids)) or metadata["rows"] != len(ids):
        raise ValueError("Feature index differs from canonical image-ID order")
    if json.loads((directory / NAMES).read_text(encoding="utf-8")) != feature_names(settings):
        raise ValueError("Feature names differ from the frozen feature order")
    matrices = {}
    for representation, filename in MATRICES.items():
        values = np.load(directory / filename, mmap_mode="r", allow_pickle=False)
        validate_values(values, representation, settings, len(ids))
        entry = metadata["representations"][representation]
        if entry["shape"] != list(values.shape) or entry["dtype"] != str(values.dtype):
            raise ValueError(f"Cache metadata disagrees with {filename}")
        matrices[representation] = values
    return matrices, metadata
