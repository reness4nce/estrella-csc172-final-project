"""Fold-local learned transformations for the fixed feature blocks."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def metadata_columns(photos):
    age = np.asarray([photo.age for photo in photos], dtype=np.float64).reshape(-1, 1)
    variety = np.asarray([photo.variety or np.nan for photo in photos], dtype=object).reshape(-1, 1)
    return {"age": age, "variety": variety}


def fit_transforms(blocks, training_indices, settings):
    """Fit each block exclusively on the supplied training rows."""
    if (settings["fit_scope"] != "outer_training_rows_only"
            or any(settings[key] != "StandardScaler" for key in ("age_scaler", "visual_scaler", "handcrafted_scaler"))
            or settings["variety_encoder"] != "OneHotEncoder"):
        raise ValueError("Unsupported fold preprocessing policy")
    transforms = {
        "visual": StandardScaler(),
        "handcrafted": StandardScaler(),
        "age": make_pipeline(SimpleImputer(strategy=settings["age_imputer"]), StandardScaler()),
        "variety": make_pipeline(
            SimpleImputer(strategy=settings["variety_imputer"]),
            OneHotEncoder(handle_unknown=settings["variety_unknown"], drop=settings["variety_drop"],
                          sparse_output=settings["variety_sparse_output"]),
        ),
    }
    for name, transform in transforms.items():
        transform.fit(blocks[name][training_indices])
    return transforms
