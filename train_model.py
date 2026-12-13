"""Train and evaluate ResNet-50 multi-label classifier for RSNA Intracranial Hemorrhage CT."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models import ResNet50_Weights

from preprocessing import (
    SUBTYPES,
    augment_ct_slice,
    encode_subtype_labels,
    ensure_ich_data,
    load_slice,
    read_patient_id,
    reshape_ich_labels,
    to_model_tensor,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ARTIFACTS_DIR / "brain_bleed_bundle.pkl"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BrainBleedDataset(Dataset):
    """Loads head CT DICOM slices with 3 contrast windows and 6 multi-label bleed targets."""

    def __init__(self, labels_df: pd.DataFrame, dcm_dir: str | Path, size: int = 256, augment: bool = False):
        self.labels_df = labels_df
        self.dcm_dir = Path(dcm_dir)
        self.size = size
        self.augment = augment
        self._cache = [load_slice(self.dcm_dir / f"{img_id}.dcm", size=size) for img_id in labels_df.index]

    def __len__(self) -> int:
        return len(self.labels_df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self._cache[idx]
        if self.augment:
            img = augment_ct_slice(img)
        x = to_model_tensor(img)
        y = self.labels_df.iloc[idx][SUBTYPES].values.astype(np.float32)
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


class BrainBleedNet(torch.nn.Module):
    """Pretrained ResNet-50 (frozen early stem/stages + regularized head) with 6 multi-label logits."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.45, freeze_early: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.cnn = torchvision.models.resnet50(weights=weights)
        if freeze_early:
            for layer_name in ("conv1", "bn1", "layer1", "layer2", "layer3"):
                for param in getattr(self.cnn, layer_name).parameters():
                    param.requires_grad = False
        n = self.cnn.fc.in_features
        self.cnn.fc = torch.nn.Identity()
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(n, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout * 0.5),
            torch.nn.Linear(256, len(SUBTYPES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.cnn(x))


def predict_with_uncertainty(model: BrainBleedNet, x: torch.Tensor, n_mc: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Run MC-Dropout stochastic passes to quantify predictive uncertainty and guard against hallucinations."""
    was_training = model.training
    model.eval()
    for module in model.head.modules():
        if isinstance(module, torch.nn.Dropout):
            module.train()
    passes = []
    with torch.no_grad():
        for _ in range(max(n_mc, 1)):
            probs = torch.sigmoid(model(x)).squeeze(0).cpu().numpy()
            # Enforce hierarchical clinical consistency: P(any) >= max(P(subtype))
            probs[0] = max(float(probs[0]), float(np.max(probs[1:])))
            passes.append(probs)
    model.train(was_training)
    arr = np.stack(passes, axis=0)
    return arr.mean(axis=0), arr.std(axis=0)


def evaluate_per_subtype(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """Compute Log Loss and ROC-AUC separately for each of the 6 hemorrhage targets."""
    rows = []
    clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    for idx, subtype in enumerate(SUBTYPES):
        yt = y_true[:, idx]
        yp = clipped[:, idx]
        ll = round(float(log_loss(yt, yp, labels=[0, 1])), 4)
        auc = round(float(roc_auc_score(yt, yp)), 4) if len(np.unique(yt)) > 1 else None
        rows.append(
            {
                "Subtype": subtype,
                "Positive Slices": int(yt.sum()),
                "Log Loss": ll,
                "ROC-AUC": auc,
            }
        )
    return pd.DataFrame(rows)


def check_fit_status(train_loss: float, val_loss: float) -> str:
    """Classify generalization vs overfitting or underfitting."""
    if train_loss > 0.35 and val_loss > 0.40:
        return "UNDERFITTING (Increase epochs/capacity)"
    if (val_loss - train_loss) > 0.15:
        return "OVERFITTING (Increase L1/L2 or augmentation)"
    return "GOOD GENERALIZATION (Balanced fit)"


def train_model(
    data_dir: str | Path = "data",
    subset_limit: int | None = 1500,
    epochs: int = 12,
    batch_size: int = 16,
    image_size: int = 256,
    lr: float = 3e-4,
    l1_lambda: float = 5e-5,
    l2_lambda: float = 1e-2,
    patience: int = 4,
    pretrained: bool = True,
) -> tuple[torch.nn.Module, pd.DataFrame, dict[str, list]]:
    """Run patient-grouped training with L1 + L2 regularization, MultiLabelBinarizer encoding, and early stopping."""
    torch.manual_seed(42)
    np.random.seed(42)

    csv_path, dcm_dir = ensure_ich_data(data_dir)
    labels = reshape_ich_labels(csv_path)
    labels, mlb = encode_subtype_labels(labels)
    if subset_limit is not None and len(labels) > subset_limit:
        labels = labels.iloc[:subset_limit]

    groups = [read_patient_id(dcm_dir / f"{img_id}.dcm") for img_id in labels.index]
    strat_y = np.where(labels["any"].values > 0, labels[SUBTYPES[1:]].values.argmax(axis=1) + 1, 0)
    train_idx, val_idx = next(StratifiedGroupKFold(n_splits=3).split(labels, strat_y, groups=groups))
    train_df = labels.iloc[train_idx]
    val_df = labels.iloc[val_idx]

    train_patients = set(np.array(groups)[train_idx])
    val_patients = set(np.array(groups)[val_idx])
    assert train_patients.isdisjoint(val_patients), "Patient leakage detected!"
    print(
        f"[Patient Split] Train: {len(train_df)} slices ({len(train_patients)} patients) | "
        f"Val: {len(val_df)} slices ({len(val_patients)} patients) | L1={l1_lambda} | L2={l2_lambda}"
    )

    train_ds = BrainBleedDataset(train_df, dcm_dir, size=image_size, augment=True)
    val_ds = BrainBleedDataset(val_df, dcm_dir, size=image_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = get_device()
    model = BrainBleedNet(pretrained=pretrained).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    # Explicit L2 regularization via weight_decay + differential LR + L1 penalty on head
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.cnn.parameters() if p.requires_grad], "lr": lr * 0.25},
            {"params": model.head.parameters(), "lr": lr},
        ],
        weight_decay=l2_lambda,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_state = None
    best_val_probs = None
    no_improve = 0
    history: dict[str, list] = {"epoch": [], "train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            l1_norm = sum(p.abs().sum() for p in model.head.parameters())
            loss = loss_fn(logits, y) + l1_lambda * l1_norm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss_fn(logits, y).item()) * len(x)
        scheduler.step()

        model.eval()
        va_loss = 0.0
        probs_list = []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device))
                va_loss += float(loss_fn(logits, y.to(device)).item()) * len(x)
                probs = torch.sigmoid(logits).cpu().numpy()
                probs[:, 0] = np.maximum(probs[:, 0], probs[:, 1:].max(axis=1))
                probs_list.append(probs)

        tr_mean = tr_loss / max(len(train_ds), 1)
        va_mean = va_loss / max(len(val_ds), 1)
        history["epoch"].append(epoch)
        history["train_loss"].append(round(tr_mean, 4))
        history["val_loss"].append(round(va_mean, 4))

        if va_mean < best_val_loss - 1e-4:
            best_val_loss = va_mean
            best_train_loss = tr_mean
            best_val_probs = np.concatenate(probs_list)
            best_state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(f"Epoch {epoch}/{epochs} | Train BCE Loss: {tr_mean:.4f} | Val BCE Loss: {va_mean:.4f}")
        if no_improve >= patience:
            print(f"[EarlyStopping] Stopped at epoch {epoch} (no validation improvement for {patience} epochs).")
            break

    if best_state is not None:
        model.load_state_dict({k: v.float() for k, v in best_state.items()})

    fit_status = check_fit_status(best_train_loss, best_val_loss)
    print(f"[Fit Diagnostic] {fit_status} (Train BCE={best_train_loss:.4f}, Val BCE={best_val_loss:.4f})")

    metrics_df = evaluate_per_subtype(val_df[SUBTYPES].values, best_val_probs)
    print("\n=== Per-Subtype Validation Metrics ===")
    print(metrics_df.to_string(index=False))

    bundle = {
        "model_state": best_state or {k: v.detach().cpu().half() for k, v in model.state_dict().items()},
        "subtypes": list(mlb.classes_),
        "image_size": image_size,
        "l1_lambda": l1_lambda,
        "l2_lambda": l2_lambda,
        "fit_status": fit_status,
        "metrics": metrics_df.to_dict(orient="records"),
        "history": history,
    }
    with open(BUNDLE_PATH, "wb") as f:
        pickle.dump(bundle, f)

    size_mb = BUNDLE_PATH.stat().st_size / (1024 * 1024)
    print(f"[Saved] Bundle -> {BUNDLE_PATH.name} ({size_mb:.2f} MB)")
    return model, metrics_df, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BrainBleedNet on head CT DICOM slices.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--subset", type=int, default=1500)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    train_model(data_dir=args.data_dir, subset_limit=args.subset, epochs=args.epochs)
