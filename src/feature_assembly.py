"""Assemble the frozen E1–E6 inputs without fitting a classifier."""

from dataclasses import dataclass

import numpy as np

from src.metadata_features import fit_transforms, metadata_columns


@dataclass(frozen=True)
class ExperimentInputs:
    train_x: np.ndarray
    train_y: np.ndarray
    train_ids: np.ndarray
    valid_x: np.ndarray
    valid_y: np.ndarray
    valid_ids: np.ndarray
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class PreparedFold:
    training_indices: np.ndarray
    validation_indices: np.ndarray
    image_ids: np.ndarray
    labels: np.ndarray
    training_blocks: dict
    validation_blocks: dict
    names_by_block: dict
    transforms: dict
    experiments: dict
    dtype: str

    def assemble(self, experiment):
        blocks = self.experiments[experiment]["features"]
        names = tuple(name for block in blocks for name in self.names_by_block[block])
        train = np.concatenate([self.training_blocks[block] for block in blocks], axis=1, dtype=self.dtype)
        valid = np.concatenate([self.validation_blocks[block] for block in blocks], axis=1, dtype=self.dtype)
        return ExperimentInputs(train, self.labels[self.training_indices], self.image_ids[self.training_indices],
                                valid, self.labels[self.validation_indices], self.image_ids[self.validation_indices],
                                names)


def prepare_fold(cohort, cache_matrices, fold_id, settings, names):
    """Prepare one shared split from already validated, canonical-order caches."""
    if fold_id not in settings["folds"]["ids"]:
        raise ValueError(f"Unknown outer fold {fold_id}")
    photos = cohort.photos
    ids = np.asarray(cohort.image_ids)
    labels = np.asarray([photo.label for photo in photos])
    groups = np.asarray([photo.similarity_group for photo in photos])
    folds = np.asarray([photo.fold for photo in photos])
    training = np.flatnonzero(folds != fold_id)
    validation = np.flatnonzero(folds == fold_id)
    expected_labels = set(settings["dataset"]["class_order"])
    if (len(set(ids)) != len(ids) or np.intersect1d(groups[training], groups[validation]).size
            or set(labels[training]) != expected_labels or set(labels[validation]) != expected_labels):
        raise ValueError(f"Fold {fold_id} fails unique-ID, group-isolation or class-coverage checks")

    blocks = {name: np.asarray(cache_matrices[rep], dtype=np.float64)
              for name, rep in (("visual", "mobilenet"), ("handcrafted", "handcrafted"))}
    blocks.update(metadata_columns(photos))
    if any(len(values) != len(photos) for values in blocks.values()):
        raise ValueError("Feature blocks do not match the canonical cohort length")
    transforms = fit_transforms(blocks, training, settings["preprocessing"])
    names_by_block = {
        "visual": names["mobilenet"], "handcrafted": names["handcrafted"], "age": ("age_days",),
        "variety": tuple(transforms["variety"].named_steps["onehotencoder"].get_feature_names_out(["variety"])),
    }
    training_blocks = {name: tf.transform(blocks[name][training]) for name, tf in transforms.items()}
    validation_blocks = {name: tf.transform(blocks[name][validation]) for name, tf in transforms.items()}
    for name, block in training_blocks.items():
        if block.shape[1] != len(names_by_block[name]) or validation_blocks[name].shape[1] != block.shape[1]:
            raise ValueError(f"Unexpected transformed width for {name}")
    return PreparedFold(training, validation, ids, labels, training_blocks, validation_blocks, names_by_block,
                        transforms, settings["experiments"], settings["preprocessing"]["estimator_input_dtype"])
