"""Read and verify the frozen Paddy Doctor cohort without rebuilding partitions."""

import csv
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path("configs/experiment.yaml")


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_file(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, found {actual}")


def read_settings(root=ROOT):
    return yaml.safe_load((root / CONFIG_PATH).read_text(encoding="utf-8"))


def read_rows(path, columns):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(columns):
            raise ValueError(f"{path}: expected columns {list(columns)}")
        return list(reader)


def unique_index(rows, description):
    by_id = {row["image_id"]: row for row in rows}
    if len(rows) != len(by_id) or "" in by_id:
        raise ValueError(f"{description} has missing or duplicate image IDs")
    return by_id


@dataclass(frozen=True)
class Photo:
    image_id: str
    label: str
    age: int
    variety: str
    member: str
    sha256: str
    similarity_group: int
    fold: int


@dataclass(frozen=True)
class Cohort:
    archive: Path
    photos: tuple[Photo, ...]

    @property
    def image_ids(self):
        return tuple(photo.image_id for photo in self.photos)


def load_cohort(settings, root=ROOT):
    """Check the input fingerprints, archive inventory and manifest joins."""
    source, folds = settings["dataset"], settings["folds"]
    csv_path = root / source["csv"]
    manifest_path = root / source["manifest"]
    archive_path = root / source["images_zip"]
    fold_path = root / folds["canonical"]
    for path, digest in (
        (csv_path, source["csv_sha256"]),
        (manifest_path, source["manifest_sha256"]),
        (archive_path, source["images_zip_sha256"]),
        (fold_path, folds["sha256"]),
    ):
        verify_file(path, digest)

    source_columns = ("image_id", "label", "variety", "age")
    metadata = unique_index(read_rows(csv_path, source_columns), "source metadata")
    rows = read_rows(manifest_path, (*source_columns, "member", "sha256", "md5", "phash",
                                     "representative_id", "similarity_group", "fold"))
    image_rows = unique_index(rows, "dataset manifest")
    if len(rows) != source["raw_images"] or image_rows.keys() != metadata.keys():
        raise ValueError("The dataset manifest does not match the labeled source CSV")
    labels = set(source["class_order"])
    for row in rows:
        image_id = row["image_id"]
        if not all(row[col] == metadata[image_id][col] for col in source_columns):
            raise ValueError(f"Label, age or variety mismatch for {image_id}")
        if (PurePosixPath(image_id).name != image_id or not image_id.endswith(".jpg")
                or row["label"] not in labels or not row["variety"].strip() or int(row["age"]) <= 0
                or row["member"] != source["member_pattern"].format(**row)):
            raise ValueError(f"Unexpected labeled JPEG record for {image_id}")
    with ZipFile(archive_path) as archive:
        members = [member.filename for member in archive.infolist() if not member.is_dir()]
        if len(members) != len(rows) or set(members) != {row["member"] for row in rows}:
            raise ValueError("Training archive contains missing, repeated or unexpected members")

    retained = {r["image_id"]: r for r in rows if r["image_id"] == r["representative_id"]}
    assignment_rows = read_rows(fold_path, ("image_id", "label", "similarity_group", "fold"))
    assignments = unique_index(assignment_rows, "canonical folds")
    if retained.keys() != assignments.keys() or len(retained) != source["retained_images"]:
        raise ValueError("Canonical fold IDs differ from the retained labeled cohort")
    if len({r["sha256"] for r in retained.values()}) != len(retained):
        raise ValueError("An exact duplicate is present in the retained cohort")

    photos = []
    group_folds = {}
    by_fold = {fold: set() for fold in folds["ids"]}
    for partition in assignment_rows:
        row = retained[partition["image_id"]]
        if any(row[col] != partition[col] for col in ("label", "similarity_group", "fold")):
            raise ValueError(f"Frozen assignment disagrees for {row['image_id']}")
        fold, group = int(row["fold"]), int(row["similarity_group"])
        if fold not in by_fold or group_folds.setdefault(group, fold) != fold:
            raise ValueError(f"Invalid fold or split similarity group for {row['image_id']}")
        by_fold[fold].add(row["label"])
        photos.append(Photo(row["image_id"], row["label"], int(row["age"]), row["variety"],
                            row["member"], row["sha256"], group, fold))
    if any(found != labels for found in by_fold.values()):
        raise ValueError("A validation fold lacks one or more target classes")
    return Cohort(archive_path, tuple(photos))


def read_photo(archive, photo):
    """Read one retained JPEG, verifying its ZIP CRC and recorded SHA-256."""
    payload = archive.read(photo.member)
    if sha256(payload).hexdigest() != photo.sha256:
        raise ValueError(f"Image SHA-256 mismatch for {photo.image_id}")
    with Image.open(BytesIO(payload)) as image:
        image.load()
        if image.format != "JPEG":
            raise ValueError(f"Expected a JPEG for {photo.image_id}")
        return image.convert("RGB")
