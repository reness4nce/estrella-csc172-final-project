"""Extended baselines for the v2 pipeline:
  * E7: Late-fusion stacking (group-aware inner OOF probabilities from E1 + E2
        combined via regularized multinomial logistic regression inside each outer training fold).
  * E8: HistGradientBoostingClassifier on train-only PCA-reduced visual embeddings + metadata.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.train_v2 import fit_mlp_v2


class StackedLateFusionModel:
    """E7: Late-fusion stacking over E1 (visual) and E2 (metadata) probabilities."""

    def __init__(self, C: float = 1.0, seed: int = 42):
        self.C = float(C)
        self.seed = int(seed)
        self.meta_learner: Optional[LogisticRegression] = None
        self.n_classes_: int = 0

    def fit_from_probs(
        self,
        probs_e1: np.ndarray,
        probs_e2: np.ndarray,
        y_train: np.ndarray,
    ) -> "StackedLateFusionModel":
        X = np.concatenate(
            [np.asarray(probs_e1, dtype=np.float64), np.asarray(probs_e2, dtype=np.float64)],
            axis=1,
        )
        y = np.asarray(y_train, dtype=np.int64)
        self.n_classes_ = int(probs_e1.shape[1])
        self.meta_learner = LogisticRegression(
            solver="lbfgs",
            C=self.C,
            max_iter=1000,
            random_state=self.seed,
        )
        self.meta_learner.fit(X, y)
        return self

    def fit_oof(
        self,
        X_visual_train: np.ndarray,
        X_meta_train: np.ndarray,
        y_train: np.ndarray,
        fold_ids_train: np.ndarray,
        settings: dict,
        seed: int = 42,
        device: str = "cpu",
        n_classes: int = 10,
    ) -> tuple["StackedLateFusionModel", dict]:
        """Generate group-aware inner-fold OOF probabilities for E1 and E2, then fit LogReg."""
        fold_ids_train = np.asarray(fold_ids_train)
        unique_inner = np.unique(fold_ids_train)
        if len(unique_inner) < 2:
            raise ValueError("E7 inner OOF stacking requires at least 2 distinct training folds.")

        n_samples = len(y_train)
        oof_e1 = np.zeros((n_samples, n_classes), dtype=np.float64)
        oof_e2 = np.zeros((n_samples, n_classes), dtype=np.float64)
        inner_epochs = {"E1": [], "E2": []}

        for held_fold in unique_inner:
            val_mask = fold_ids_train == held_fold
            tr_mask = ~val_mask

            m1, log1 = fit_mlp_v2(
                X_visual_train[tr_mask],
                y_train[tr_mask],
                fold_ids_train[tr_mask],
                settings,
                seed=seed,
                device=device,
                class_weighting="none",
                n_classes=n_classes,
            )
            m2, log2 = fit_mlp_v2(
                X_meta_train[tr_mask],
                y_train[tr_mask],
                fold_ids_train[tr_mask],
                settings,
                seed=seed,
                device=device,
                class_weighting="none",
                n_classes=n_classes,
            )
            oof_e1[val_mask] = m1.predict_proba(X_visual_train[val_mask])
            oof_e2[val_mask] = m2.predict_proba(X_meta_train[val_mask])
            inner_epochs["E1"].append(len(log1.epoch))
            inner_epochs["E2"].append(len(log2.epoch))

        self.fit_from_probs(oof_e1, oof_e2, y_train)
        info = {
            "n_inner_folds": int(len(unique_inner)),
            "inner_epochs": inner_epochs,
            "coef_shape": list(self.meta_learner.coef_.shape),
            "intercept_shape": list(self.meta_learner.intercept_.shape),
            "n_trainable_params": int(self.meta_learner.coef_.size + self.meta_learner.intercept_.size),
        }
        return self, info

    def predict_proba(self, probs_e1: np.ndarray, probs_e2: np.ndarray) -> np.ndarray:
        if self.meta_learner is None:
            raise ValueError("StackedLateFusionModel is not fitted.")
        X = np.concatenate(
            [np.asarray(probs_e1, dtype=np.float64), np.asarray(probs_e2, dtype=np.float64)],
            axis=1,
        )
        return self.meta_learner.predict_proba(X)

    def predict(self, probs_e1: np.ndarray, probs_e2: np.ndarray) -> np.ndarray:
        return self.predict_proba(probs_e1, probs_e2).argmax(axis=1)


def e7_late_fusion_stacking(
    probs_e1: np.ndarray,
    probs_e2: np.ndarray,
    y_train: np.ndarray,
    classes: Optional[np.ndarray] = None,
    seed: int = 42,
) -> LogisticRegression:
    """Fit regularized multinomial logistic regression on concatenated [probs_e1, probs_e2]."""
    model = StackedLateFusionModel(C=1.0, seed=seed)
    model.fit_from_probs(probs_e1, probs_e2, y_train)
    return model.meta_learner


class HistGBMWithPCA:
    """E8: Train-only PCA on visual embeddings + metadata -> HistGradientBoostingClassifier."""

    def __init__(
        self,
        n_pca_components: int = 50,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        max_iter: int = 200,
        seed: int = 42,
    ):
        self.n_pca_components = int(n_pca_components)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.pca: Optional[PCA] = None
        self.clf: Optional[HistGradientBoostingClassifier] = None

    def fit(
        self,
        X_visual_train: np.ndarray,
        X_meta_train: np.ndarray,
        y_train: np.ndarray,
    ) -> "HistGBMWithPCA":
        n_comp = min(self.n_pca_components, X_visual_train.shape[0], X_visual_train.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=self.seed, svd_solver="auto")
        X_vis_pca = self.pca.fit_transform(X_visual_train)
        X = np.concatenate([X_vis_pca, X_meta_train], axis=1)
        self.clf = HistGradientBoostingClassifier(
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            random_state=self.seed,
            early_stopping=True,
        )
        self.clf.fit(X, y_train)
        return self

    def _transform(self, X_visual: np.ndarray, X_meta: np.ndarray) -> np.ndarray:
        if self.pca is None or self.clf is None:
            raise ValueError("HistGBMWithPCA is not fitted.")
        X_vis_pca = self.pca.transform(X_visual)
        return np.concatenate([X_vis_pca, X_meta], axis=1)

    def predict_proba(self, X_visual: np.ndarray, X_meta: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self._transform(X_visual, X_meta))

    def predict(self, X_visual: np.ndarray, X_meta: np.ndarray) -> np.ndarray:
        return self.clf.predict(self._transform(X_visual, X_meta))


def e8_hist_gradient_boosting(
    X_visual: np.ndarray,
    X_meta: np.ndarray,
    y_train: np.ndarray,
    n_pca_components: int = 50,
    seed: int = 42,
) -> HistGBMWithPCA:
    """Fit train-only PCA + HistGradientBoostingClassifier and return the composite model."""
    model = HistGBMWithPCA(n_pca_components=n_pca_components, seed=seed)
    return model.fit(X_visual, X_meta, y_train)
