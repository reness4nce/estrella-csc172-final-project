"""Construct, fit and replay the frozen clean-image estimators."""

from dataclasses import dataclass
from time import perf_counter
import warnings

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


def make_estimator(experiment, settings):
    kind = settings["experiments"][experiment]["estimator"]
    parameters = settings["models"][kind].copy()
    policy = parameters.pop("estimator"), parameters.pop("tuning"), parameters.pop("resampling")
    if policy[1:] != ("none", "none"):
        raise ValueError("The primary run supports the frozen no-search, no-resampling policy")
    if kind == "mlp":
        if policy[0] != "sklearn.neural_network.MLPClassifier" or parameters.pop("class_weighting") != "none":
            raise ValueError("Unexpected MLP or class-weighting policy")
        if parameters["early_stopping"] or parameters["max_iter"] > parameters["n_iter_no_change"]:
            raise ValueError("Frozen MLP must run its full fixed iteration cap")
        parameters["hidden_layer_sizes"] = tuple(parameters["hidden_layer_sizes"])
        return MLPClassifier(**parameters, random_state=settings["random_seeds"]["sklearn_models"])
    if kind != "svm" or policy[0] != "sklearn.svm.SVC":
        raise ValueError(f"Unexpected estimator {kind}")
    parameters["cache_size"] = parameters.pop("cache_size_mib")
    if parameters["probability"]:
        raise ValueError("Frozen SVM uses uncalibrated decision scores")
    return SVC(**parameters)


@dataclass(frozen=True)
class FoldClassifier:
    """A fitted classifier with the matching fold-local feature transforms."""

    experiment_id: str
    fold_id: int
    estimator: object
    input_blocks: tuple[str, ...]
    transforms: dict
    feature_names: tuple[str, ...]
    class_order: tuple[str, ...]
    dtype: str

    def transform(self, raw_blocks):
        columns = [self.transforms[name].transform(raw_blocks[name]) for name in self.input_blocks]
        values = np.concatenate(columns, axis=1, dtype=self.dtype)
        if values.shape[1] != len(self.feature_names) or not np.isfinite(values).all():
            raise ValueError("Invalid feature matrix for the saved model schema")
        return values


def fit_classifier(experiment, fold_id, prepared, assembled, settings):
    estimator = make_estimator(experiment, settings)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        started = perf_counter()
        estimator.fit(assembled.train_x, assembled.train_y)
        elapsed = perf_counter() - started
    class_order = tuple(settings["dataset"]["class_order"])
    if tuple(estimator.classes_) != class_order:
        raise ValueError(f"Unexpected estimator class order for {experiment}, fold {fold_id}")
    log = {
        "fit_seconds": elapsed,
        "warnings": [{"category": warning.category.__name__, "message": str(warning.message)} for warning in caught],
        "resolved_estimator_parameters": estimator.get_params(),
    }
    if isinstance(estimator, MLPClassifier):
        epochs = int(estimator.n_iter_)
        if epochs != estimator.max_iter or len(estimator.loss_curve_) != epochs:
            raise ValueError(f"{experiment}, fold {fold_id} did not complete the fixed MLP epochs")
        if not np.isfinite(estimator.loss_curve_).all():
            raise ValueError(f"Non-finite MLP training loss for {experiment}, fold {fold_id}")
        log.update(completed_epochs=epochs, loss_history=list(estimator.loss_curve_),
                   trainable_parameters=sum(array.size for array in estimator.coefs_ + estimator.intercepts_))
    else:
        if estimator.fit_status_ != 0:
            raise ValueError(f"Non-converged SVM in fold {fold_id}, fit_status={estimator.fit_status_}")
        log.update(fit_status=int(estimator.fit_status_), iterations_per_pair=estimator.n_iter_.tolist(),
                   support_vectors_by_class=estimator.n_support_.tolist())
    blocks = tuple(settings["experiments"][experiment]["features"])
    transforms = {name: prepared.transforms[name] for name in blocks}
    bundle = FoldClassifier(experiment, fold_id, estimator, blocks, transforms, assembled.feature_names,
                            class_order, settings["preprocessing"]["estimator_input_dtype"])
    return bundle, log


def predict(estimator, values, class_order):
    labels = estimator.predict(values)
    if not set(labels) <= set(class_order) or tuple(estimator.classes_) != tuple(class_order):
        raise ValueError("Unexpected predicted class or classifier class order")
    if isinstance(estimator, MLPClassifier):
        score_type = "probability"
        scores = estimator.predict_proba(values)
        if np.any(scores < 0) or np.any(scores > 1) or not np.allclose(scores.sum(axis=1), 1, atol=1e-12, rtol=0):
            raise ValueError("Invalid MLP class probabilities")
    else:
        score_type = "decision"
        if estimator.decision_function_shape != "ovr":
            raise ValueError("SVM decision scores must have one column per condition")
        scores = estimator.decision_function(values)
    if scores.shape != (len(labels), len(class_order)) or not np.isfinite(scores).all():
        raise ValueError("Non-finite or misaligned class outputs")
    return labels, score_type, scores
