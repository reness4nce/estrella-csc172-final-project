"""Verify the frozen EDA partition against the training archive without fitting a model."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, md5, sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
import yaml


ROOT = Path(__file__).resolve().parents[1]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked_path(relative, expected):
    path = ROOT / relative
    with path.open("rb") as file:
        require(file_digest(file, "sha256").hexdigest() == expected, f"SHA-256 mismatch for {relative}")
    return path


def freeze(path, contents, write_missing):
    if path.is_file():
        require(path.read_bytes() == contents, f"Existing manifest differs: {path}")
    elif write_missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(contents)
    else:
        raise FileNotFoundError(f"Missing manifest: {path}; use --freeze to create it")


def audit_images(dataset, phash):
    path = checked_path(dataset["csv"], dataset["csv_sha256"])
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames == ["image_id", "label", "variety", "age"], "Unexpected source CSV schema")
        rows = sorted(reader, key=lambda row: row["image_id"])
    require(len(rows) == dataset["raw_images"], "Unexpected raw count")
    require(len({r["image_id"] for r in rows}) == len(rows), "Duplicate CSV image IDs")
    require({r["label"] for r in rows} == set(dataset["class_order"]), "Unexpected class labels")
    for row in rows:
        name = row["image_id"]
        require(Path(name).name == name and name.endswith(".jpg"), f"Unexpected JPEG identifier: {name}")
        row["member"] = dataset["member_pattern"].format(**row)
        require(bool(row["variety"].strip()) and int(row["age"]) >= 0, f"Invalid metadata for {name}")

    path = checked_path(dataset["images_zip"], dataset["images_zip_sha256"])
    block_rows, block_cols = phash["low_frequency_block"]
    with ZipFile(path) as archive:
        names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
        require(len(names) == len(rows) and set(names) == {r["member"] for r in rows},
                "ZIP contents differ from the one-to-one labeled inventory")
        for row in rows:
            payload = archive.read(row["member"])
            row["sha256"] = sha256(payload).hexdigest()
            row["md5"] = md5(payload).hexdigest()
            with Image.open(BytesIO(payload)) as image:
                image.load()
                require(image.mode == "RGB" and image.format == "JPEG", f"Unexpected format: {row['member']}")
                thumb = image.convert("L").resize(tuple(phash["thumbnail_size"]), Image.Resampling.LANCZOS)
                block = dctn(np.asarray(thumb, dtype=float), type=phash["dct_type"],
                             norm=phash["dct_normalization"])[:block_rows, :block_cols]
                row["phash"] = np.packbits(block > np.median(block), bitorder="big").tobytes().hex()
    return rows


def exact_representatives(rows):
    exact = defaultdict(list)
    for row in rows:
        exact[row["md5"]].append(row)
    for group in exact.values():
        fields = ("sha256", "label", "age", "variety")
        require(len({tuple(row[key] for key in fields) for row in group}) == 1,
                f"Exact group disagrees on image digest or metadata: {group[0]['image_id']}")
        for row in group:
            row["representative_id"] = group[0]["image_id"]
    representatives = [row for row in rows if row["representative_id"] == row["image_id"]]
    require(len({r["sha256"] for r in representatives}) == len(representatives), "Repeated SHA-256 after deduplication")
    counts = [len(group) for group in exact.values() if len(group) > 1]
    return representatives, {
        "groups": len(counts),
        "member_images": sum(counts),
        "pairs": sum(n * (n - 1) // 2 for n in counts),
        "excluded_copies": len(rows) - len(representatives),
    }


def build_group_graph(rows, threshold):
    hashes = np.array([int(row["phash"], 16) for row in rows], dtype=np.uint64)
    starts, ends = [], []
    for i, value in enumerate(hashes[:-1]):
        indices = np.flatnonzero(np.bitwise_count(value ^ hashes[i + 1:]) <= threshold) + i + 1
        starts.extend([i] * len(indices))
        ends.extend(indices)
    graph = coo_matrix((np.ones(len(starts), dtype=bool), (starts, ends)), shape=(len(rows), len(rows)))
    _, groups = connected_components(graph, directed=False)
    return groups, len(starts)


def verify_partitions(config, rows, groups):
    path = checked_path(config["source"], config["sha256"])
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames == ["image_id", "label", "similarity_group", "fold"], "Unexpected EDA fold schema")
        original = list(reader)
    require(len(original) == len(rows), "Wrong EDA fold manifest length")
    targets = np.array([row["label"] for row in rows])
    generator = StratifiedGroupKFold(n_splits=config["splits"], shuffle=config["shuffle"],
                                    random_state=config["seed"])
    reproduced = np.zeros(len(rows), dtype=int)
    coverage = np.zeros(len(rows), dtype=int)
    for fold, (train, held) in zip(config["ids"], generator.split(targets, targets, groups), strict=True):
        require(not np.intersect1d(groups[train], groups[held]).size, f"Group crosses fold {fold}")
        require(set(targets[held]) == set(targets), f"Class missing from fold {fold}")
        coverage[held] += 1
        reproduced[held] = fold
    require(np.all(coverage == 1), "Invalid held-out coverage")
    for row, group, fold, prior in zip(rows, groups, reproduced, original, strict=True):
        identity = (row["image_id"], row["label"], str(group), str(fold))
        require(identity == tuple(prior.values()), f"EDA assignment mismatch for {row['image_id']}")
        row["similarity_group"] = int(group)
        row["fold"] = int(fold)
    return path.read_bytes()


def describe(rows, classes, fold_ids, minimum_variety, minimum_cell):
    by_fold = defaultdict(list)
    by_group = defaultdict(list)
    for row in rows:
        by_fold[row["fold"]].append(row)
        by_group[row["similarity_group"]].append(row["label"])
    distribution = []
    for fold in fold_ids:
        held = by_fold[fold]
        count = Counter(row["label"] for row in held)
        distribution.append({
            "fold": fold,
            "samples": len(held),
            "groups": len({row["similarity_group"] for row in held}),
            "by_class": {label: count[label] for label in classes},
        })
    variety_counts = Counter(row["variety"] for row in rows)
    cultivar_classes = Counter((row["variety"], row["label"]) for row in rows)
    return {
        "group_count": len(by_group),
        "singleton_groups": sum(len(members) == 1 for members in by_group.values()),
        "largest_group": max(map(len, by_group.values())),
        "cross_label_groups": sum(len(set(members)) > 1 for members in by_group.values()),
        "distribution": distribution,
        "age_days": [min(int(row["age"]) for row in rows), max(int(row["age"]) for row in rows)],
        "cultivars": [
            {"variety": name, "photos": count, "overall_eligible": count >= minimum_variety,
             "conditions_present": sum(cultivar_classes[name, label] > 0 for label in classes),
             "condition_cells_eligible": sum(cultivar_classes[name, label] >= minimum_cell for label in classes)}
            for name, count in sorted(variety_counts.items(), key=lambda entry: (-entry[1], entry[0]))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Create missing manifests after successful verification")
    args = parser.parse_args()
    settings = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    dataset, phash = settings["dataset"], settings["duplicate_handling"]["phash"]
    rows = audit_images(dataset, phash)
    retained, exact = exact_representatives(rows)
    require(len(retained) == dataset["retained_images"], "Unexpected retained count")
    groups, edges = build_group_graph(retained, phash["max_hamming_distance"])
    folds = settings["folds"]
    frozen_folds = verify_partitions(folds, retained, groups)
    fields = ["image_id", "label", "variety", "age", "member", "sha256", "md5", "phash",
              "representative_id", "similarity_group", "fold"]
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    manifest = buffer.getvalue().encode("utf-8")
    fingerprint = sha256(manifest).hexdigest()
    if dataset["manifest_sha256"] is not None:
        require(fingerprint == dataset["manifest_sha256"], "Dataset manifest fingerprint differs from the frozen config")
    freeze(ROOT / dataset["manifest"], manifest, args.freeze)
    freeze(ROOT / folds["canonical"], frozen_folds, args.freeze)
    subgroups = settings["subgroups"]
    report = describe(retained, dataset["class_order"], folds["ids"],
                      subgroups["overall_minimum_cultivar_support"], subgroups["recall_minimum_cultivar_condition_support"])
    print(json.dumps({"dataset_manifest_sha256": fingerprint, "folds_sha256": folds["sha256"],
                      "raw": len(rows), "retained": len(retained), "exact": exact,
                      "retained_phash_pairs": edges, **report}, indent=2))


if __name__ == "__main__":
    main()
