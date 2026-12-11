"""Clean-image metrics for the fixed Paddy Doctor class order."""

from statistics import mean, stdev

import numpy as np


METRICS = ("balanced_accuracy", "accuracy", "macro_f1", "macro_precision")


def evaluate(actual, predicted, class_order):
    """Return overall metrics and a true-row confusion matrix in protocol order."""
    index = {label: i for i, label in enumerate(class_order)}
    if len(actual) != len(predicted) or len(actual) == 0 or len(index) != len(class_order):
        raise ValueError("Evaluation requires nonempty paired labels and a unique class order")
    width = len(class_order)
    true_codes = np.array([index[label] for label in actual], dtype=int)
    predicted_codes = np.array([index[label] for label in predicted], dtype=int)
    confusion = np.bincount(width * true_codes + predicted_codes, minlength=width * width).reshape(width, width)
    correct = confusion.diagonal()
    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    precision = np.divide(correct, predicted_count, out=np.zeros(width), where=predicted_count != 0)
    recall = np.divide(correct, support, out=np.full(width, np.nan), where=support != 0)
    denominator = support + predicted_count
    f1 = np.divide(2 * correct, denominator, out=np.zeros(width), where=denominator != 0)
    overall = {
        "support": int(support.sum()),
        "balanced_accuracy": float(recall.mean()) if np.all(support) else None,
        "accuracy": float(correct.sum() / support.sum()),
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
    }
    per_class = [
        {"label": label, "support": int(support[i]), "precision": float(precision[i]),
         "recall": float(recall[i]) if support[i] else None, "f1": float(f1[i])}
        for i, label in enumerate(class_order)
    ]
    return {"overall": overall, "per_class": per_class, "confusion": confusion.tolist()}


def primary_outcome(fold_metrics, folds, contrast):
    """Pair E5 and E1 on each frozen fold and summarize differences in points."""
    addition, subtraction = contrast["add"], contrast["subtract"]
    if len(addition) != 1 or len(subtraction) != 1:
        raise ValueError("The primary contrast requires two configurations")
    compared, reference = addition[0], subtraction[0]
    lookup = {(row["experiment_id"], int(row["fold_id"])): row["balanced_accuracy"] for row in fold_metrics}
    if len(lookup) != len(fold_metrics):
        raise ValueError("Repeated experiment/fold pair in primary outcome")
    pairs = []
    for fold in folds:
        score, baseline = lookup[compared, fold], lookup[reference, fold]
        pairs.append({"fold_id": fold, "E1_balanced_accuracy": baseline, "E5_balanced_accuracy": score,
                      "delta_percentage_points": 100 * (score - baseline)})
    differences = [row["delta_percentage_points"] for row in pairs]
    return pairs, {
        "contrasted_experiment": compared, "reference_experiment": reference,
        "metric": "unadjusted multiclass balanced accuracy",
        "units": "percentage points", "folds": len(folds),
        "mean_delta_percentage_points": mean(differences),
        "sample_sd_percentage_points": stdev(differences),
        "min_delta_percentage_points": min(differences),
        "max_delta_percentage_points": max(differences),
        "positive_folds": sum(value > 0 for value in differences),
        "negative_folds": sum(value < 0 for value in differences),
        "zero_folds": sum(value == 0 for value in differences),
    }
