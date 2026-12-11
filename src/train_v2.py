"""Group-aware early-stopping MLP trainer for the v2 repaired pipeline.

Replaces the fixed-100-epoch sklearn MLPClassifier (no early stopping) that
produced convergence warnings on all 25 fits and the Fold-3 epoch-100 loss spike.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight


class MLPNet(nn.Module):
    """Small MLP matching the frozen spec: hidden 128, 64, ReLU."""

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden: tuple[int, ...] = (128, 64),
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TrainLog:
    """Per-epoch training history."""

    epoch: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_balanced_accuracy: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    best_val_ba: float = -1.0
    converged: bool = False
    end_loss_spike: bool = False
    inner_val_fold: Optional[int] = None


class EarlyStoppingMLP:
    """PyTorch MLP with group-aware internal validation and early stopping."""

    def __init__(
        self,
        settings: dict,
        seed: int = 42,
        device: str = "cpu",
        class_weighting: Optional[str] = None,
        n_classes: Optional[int] = None,
    ):
        self.settings = settings
        self.seed = int(seed)
        self.device = torch.device(device)
        mlp = settings["models"]["mlp"]
        self.hidden = tuple(mlp["hidden_layer_sizes"])
        self.lr_init = float(mlp["learning_rate_init"])
        self.batch_size = int(mlp["batch_size"])
        self.alpha = float(mlp["alpha"])
        self.max_epochs = int(mlp["max_epochs"])
        self.patience = int(mlp["n_iter_no_change"])
        self.lr_factor = float(mlp.get("lr_factor", 0.5))
        self.lr_patience = int(mlp.get("lr_patience", 10))
        self.lr_min = float(mlp.get("lr_min", 1e-6))
        self.monitor = str(mlp.get("monitor", "val_balanced_accuracy"))
        self.class_weighting = (
            class_weighting
            if class_weighting is not None
            else str(mlp.get("class_weighting", "none"))
        )
        self._requested_n_classes = n_classes

        self.model: Optional[MLPNet] = None
        self.log: TrainLog = TrainLog()
        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0
        self.input_dim_: int = 0

    def _set_seeds(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        fold_ids_train: Optional[np.ndarray] = None,
    ) -> TrainLog:
        """Fit with group-aware internal validation (hold out 1 of 4 training folds)."""
        self._set_seeds()
        self.log = TrainLog()
        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)

        self.input_dim_ = int(X_train.shape[1])
        unique_y = np.unique(y_train)
        if self._requested_n_classes is not None:
            self.n_classes_ = int(self._requested_n_classes)
        else:
            self.n_classes_ = int(max(int(unique_y.max()) + 1, len(unique_y)))
        self.classes_ = np.arange(self.n_classes_, dtype=np.int64)

        if fold_ids_train is not None:
            fold_ids_train = np.asarray(fold_ids_train)
            unique_folds = np.unique(fold_ids_train)
            if len(unique_folds) < 2:
                raise ValueError(
                    "Group-aware internal validation requires at least 2 distinct training folds."
                )
            inner_val_fold = unique_folds[0]
            self.log.inner_val_fold = int(inner_val_fold)
            inner_train_mask = fold_ids_train != inner_val_fold
            inner_val_mask = fold_ids_train == inner_val_fold
        else:
            # Deterministic stratified fallback only when fold_ids are omitted.
            rng = np.random.RandomState(self.seed)
            n = len(X_train)
            perm = rng.permutation(n)
            val_n = max(1, int(round(0.2 * n)))
            inner_val_mask = np.zeros(n, dtype=bool)
            inner_val_mask[perm[:val_n]] = True
            inner_train_mask = ~inner_val_mask

        X_inner_train = X_train[inner_train_mask]
        y_inner_train = y_train[inner_train_mask]
        X_inner_val = X_train[inner_val_mask]
        y_inner_val = y_train[inner_val_mask]

        # Inverse-class-frequency weights fit STRICTLY on inner training rows.
        weight_tensor: Optional[torch.Tensor] = None
        if self.class_weighting == "balanced":
            present = np.unique(y_inner_train)
            raw_w = compute_class_weight("balanced", classes=present, y=y_inner_train)
            full_w = np.ones(self.n_classes_, dtype=np.float32)
            for cls_idx, w_val in zip(present, raw_w):
                full_w[int(cls_idx)] = float(w_val)
            weight_tensor = torch.from_numpy(full_w).to(self.device)

        train_dataset = TensorDataset(
            torch.from_numpy(X_inner_train),
            torch.from_numpy(y_inner_train),
        )
        loader_gen = torch.Generator()
        loader_gen.manual_seed(self.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=loader_gen,
        )

        val_dataset = TensorDataset(
            torch.from_numpy(X_inner_val),
            torch.from_numpy(y_inner_val),
        )
        val_loader = DataLoader(val_dataset, batch_size=max(self.batch_size, 256), shuffle=False)

        self.model = MLPNet(self.input_dim_, self.n_classes_, self.hidden).to(self.device)
        train_criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        val_criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr_init,
            weight_decay=self.alpha,
        )

        monitor_ba = self.monitor == "val_balanced_accuracy"
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max" if monitor_ba else "min",
            factor=self.lr_factor,
            patience=self.lr_patience,
            min_lr=self.lr_min,
        )

        best_state: Optional[dict] = None
        best_val_loss = float("inf")
        best_val_ba = -1.0
        best_epoch = 0
        patience_counter = 0
        converged = False

        for epoch in range(1, self.max_epochs + 1):
            self.model.train()
            train_loss_sum = 0.0
            train_n = 0
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = train_criterion(logits, yb)
                loss.backward()
                optimizer.step()
                bsz = xb.size(0)
                train_loss_sum += float(loss.item()) * bsz
                train_n += bsz
            train_loss = train_loss_sum / max(train_n, 1)

            self.model.eval()
            val_loss_sum = 0.0
            val_n = 0
            val_preds: list[np.ndarray] = []
            val_trues: list[np.ndarray] = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    logits = self.model(xb)
                    loss = val_criterion(logits, yb)
                    bsz = xb.size(0)
                    val_loss_sum += float(loss.item()) * bsz
                    val_n += bsz
                    val_preds.append(logits.argmax(dim=1).cpu().numpy())
                    val_trues.append(yb.cpu().numpy())
            val_loss = val_loss_sum / max(val_n, 1)
            y_val_true = np.concatenate(val_trues)
            y_val_pred = np.concatenate(val_preds)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                val_ba = float(balanced_accuracy_score(y_val_true, y_val_pred))

            current_lr = float(optimizer.param_groups[0]["lr"])
            self.log.epoch.append(epoch)
            self.log.train_loss.append(train_loss)
            self.log.val_loss.append(val_loss)
            self.log.val_balanced_accuracy.append(val_ba)
            self.log.lr.append(current_lr)

            if monitor_ba:
                scheduler.step(val_ba)
                improved = (val_ba > best_val_ba + 1e-12) or (
                    abs(val_ba - best_val_ba) <= 1e-12 and val_loss < best_val_loss - 1e-12
                )
            else:
                scheduler.step(val_loss)
                improved = val_loss < best_val_loss - 1e-12

            if improved:
                best_val_ba = val_ba
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                converged = True
                break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.log.best_epoch = best_epoch
        self.log.best_val_loss = best_val_loss
        self.log.best_val_ba = best_val_ba
        self.log.converged = converged

        if len(self.log.train_loss) >= 2:
            last = self.log.train_loss[-1]
            prev = self.log.train_loss[-2]
            self.log.end_loss_spike = bool(last > prev * 1.5 and last > 0.1)
        else:
            self.log.end_loss_spike = False

        if not converged:
            warnings.warn(
                f"MLP (seed={self.seed}) did not early-stop within {self.max_epochs} epochs "
                f"(final train_loss={self.log.train_loss[-1]:.6f}, "
                f"val_loss={self.log.val_loss[-1]:.6f}, val_ba={self.log.val_balanced_accuracy[-1]:.4f})",
                RuntimeWarning,
                stacklevel=2,
            )

        return self.log

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities (n_samples, n_classes)."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        self.model.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        probs_chunks: list[np.ndarray] = []
        chunk = 1024
        for start in range(0, len(X_arr), chunk):
            xb = torch.from_numpy(X_arr[start : start + chunk]).to(self.device)
            logits = self.model(xb)
            probs_chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probs_chunks, axis=0).astype(np.float64)

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class indices (n_samples,)."""
        probs = self.predict_proba(X)
        pred_idx = probs.argmax(axis=1)
        return self.classes_[pred_idx]

    @property
    def n_iter_(self) -> int:
        """Number of epochs actually run."""
        return len(self.log.epoch)


def fit_mlp_v2(
    X_train: np.ndarray,
    y_train: np.ndarray,
    fold_ids_train: Optional[np.ndarray],
    settings: dict,
    seed: int = 42,
    device: str = "cpu",
    class_weighting: Optional[str] = None,
    n_classes: Optional[int] = None,
) -> tuple[EarlyStoppingMLP, TrainLog]:
    """Fit an EarlyStoppingMLP and return (model, log)."""
    model = EarlyStoppingMLP(
        settings,
        seed=seed,
        device=device,
        class_weighting=class_weighting,
        n_classes=n_classes,
    )
    log = model.fit(X_train, y_train, fold_ids_train=fold_ids_train)
    return model, log
