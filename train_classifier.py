#!/usr/bin/env python3
"""
Train AstroHybrid Model for FIRST Radio Source Morphology

- Loads CSV with FITS cutout paths and morphology labels
- Extracts 2D Gaussian shape features (sigma_x, sigma_y, theta)
- Supports optional rotational/flip data augmentation (D4 dihedral group invariance)
- Supports optional cutout flux normalization (minmax, zscore, asinh) and CNN BatchNorm2d
- Supports optional held-out test split with classification report and confusion matrix
- Supports automated Optuna hyperparameter search (--tune) with SQLite study persistence
- Handles class imbalance via weighted random sampling
- Saves PyTorch state_dict (.pt) for use in streamlined_model.py and dashboard.py

Usage:
python train_classifier.py --catalog catalog.csv --fits_col fits_cutout_path --label_col morphology_first --out_model Notebook_GaussON_MiniLoss-400epoch.pt
"""

import os
import argparse
import numpy as np
import pandas as pd
from astropy.io import fits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from streamlined_model import (
    AstroHybrid,
    gaussian_params,
    normalize_cutout,
    standardize_cutout_shape,
    LABELS,
    DEFAULT_CUTOUT_SIZE,
    DEFAULT_GAUSS_INIT,
)

# ------------------ MODULAR TRAINING DEFAULTS ------------------
# Preserves exact Optuna-tuned hyperparameter defaults from GaussOn_MinLoss_400epochs
DEFAULT_EPOCHS = 500
DEFAULT_BATCH_SIZE = 8
DEFAULT_LR = 0.00110
DEFAULT_DROPOUT = 0.1106
DEFAULT_WEIGHT_DECAY = 0.09863
DEFAULT_VAL_SPLIT = 0.15
DEFAULT_HOLD_OUT_TEST = 0.0
DEFAULT_RANDOM_STATE = 42
DEFAULT_LOG_EVERY = 20


# ------------------ DATASET WRAPPER ------------------
class AstroDataset(Dataset):
    """
    Dataset wrapper for (cutout_image, gaussian_features, label) tuples.
    When augment=True, applies random 90-degree rotations and horizontal/vertical flips,
    updating Gaussian (sigma_x, sigma_y, theta) consistently for D4 rotational invariance.
    """
    def __init__(self, images, gauss, labels, augment=False, normalize_mode="none"):
        self.images = images
        self.gauss = np.array(gauss, dtype=np.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.augment = augment
        self.normalize_mode = normalize_mode

    def __len__(self):
        return len(self.labels)

    @staticmethod
    def _augment_sample(img, g):
        sx, sy, theta = float(g[0]), float(g[1]), float(g[2])
        # Random 90-degree rotation k in {0, 1, 2, 3}.
        # Rotating an elliptical Gaussian by k*90 deg keeps (sigma_x, sigma_y) and adds k*pi/2 to theta.
        # (An earlier version also swapped sigma_x/sigma_y, which cancels the rotation and leaves the
        # features describing the unrotated source; test_augmentation_keeps_features_consistent guards this.)
        k = int(np.random.randint(0, 4))
        if k > 0:
            img = np.rot90(img, k=k).copy()
            theta = float((theta + k * (np.pi / 2.0)) % np.pi)
        # Random horizontal flip
        if np.random.rand() < 0.5:
            img = np.fliplr(img).copy()
            theta = -theta
        # Random vertical flip
        if np.random.rand() < 0.5:
            img = np.flipud(img).copy()
            theta = -theta
        return img, np.array([sx, sy, theta], dtype=np.float32)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32)
        g = self.gauss[idx].copy()
        if self.augment:
            img, g = self._augment_sample(img, g)
        img = normalize_cutout(img, mode=self.normalize_mode)
        img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
        gauss_tensor = torch.tensor(g, dtype=torch.float32)
        return img_tensor, gauss_tensor, self.labels[idx]


# ------------------ DATA PREPROCESSING ------------------
def preprocess_catalog(
    catalog_csv,
    fits_col='fits_cutout_path',
    label_col='morphology_first',
    label_classes=None,
    cutout_size=DEFAULT_CUTOUT_SIZE,
    allow_resize=False,
    gauss_kwargs=None,
):
    df = pd.read_csv(catalog_csv)
    df[label_col] = (
        df[label_col]
        .astype(str)
        .str.replace("-", "", regex=False)
        .str.replace("_", "", regex=False)
        .str.strip()
        .str.upper()
    )
    df[label_col] = df[label_col].replace("NAN", np.nan)
    valid_labels = label_classes if label_classes else sorted(df[label_col].dropna().unique())
    le = LabelEncoder()
    le.fit(valid_labels)
    images, gauss, labels = [], [], []
    expected_shape = (cutout_size, cutout_size)
    print(f"Extracting cutouts and features from {len(df)} sources ...")
    for i, row in tqdm(df.iterrows(), total=len(df)):
        fits_path = row[fits_col]
        if not isinstance(fits_path, str) or not os.path.exists(fits_path):
            continue
        try:
            with fits.open(fits_path) as hdul:
                arr = hdul[0].data
            if arr is None:
                continue
            if arr.shape != expected_shape:
                if allow_resize:
                    arr = standardize_cutout_shape(arr, cutout_size=cutout_size)
                else:
                    continue
            arr = np.nan_to_num(arr)
            g = gaussian_params(arr, **(gauss_kwargs or {}))
            label = row[label_col]
            if label not in le.classes_:
                continue
            images.append(arr)
            gauss.append(g)
            labels.append(le.transform([label])[0])
        except Exception as e:
            print(f"Skipped {fits_path} due to error: {e}")
            continue
    print(f"Final dataset: {len(images)} samples.")
    return np.stack(images), np.stack(gauss), np.array(labels), le


def load_npy_splits(npy_dir, include_test=True):
    """
    Load frozen splits saved as X_{split}.npy (N,33,33 raw flux), G_{split}.npy (N,3 Gaussian
    features) and y_{split}.npy (N, label index in LABELS order) for split in train/val/test.
    These are the exact arrays used for the thesis model, so results are comparable across runs.
    """
    names = ["train", "val"] + (["test"] if include_test else [])
    out = {}
    for split in names:
        X = np.load(os.path.join(npy_dir, f"X_{split}.npy")).astype(np.float32)
        G = np.load(os.path.join(npy_dir, f"G_{split}.npy")).astype(np.float32)
        y = np.load(os.path.join(npy_dir, f"y_{split}.npy")).astype(np.int64)
        if not (len(X) == len(G) == len(y)):
            raise ValueError(f"Split '{split}' has mismatched lengths: X={len(X)} G={len(G)} y={len(y)}")
        out[split] = (X, G, y)
    return out


# ------------------ TRAINING & EVALUATION ------------------
def evaluate_split(model, loader, loss_fn, device):
    model.eval()
    total_loss, total_correct, total_count = 0.0, 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for img, gauss_b, y in loader:
            img, gauss_b, y = img.to(device), gauss_b.to(device), y.to(device)
            logits = model(img, gauss_b)
            loss = loss_fn(logits, y)
            preds = logits.argmax(dim=1)
            total_loss += loss.item() * y.size(0)
            total_correct += (preds == y).sum().item()
            total_count += y.size(0)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(y.cpu().numpy().tolist())
    avg_loss = total_loss / max(1, total_count)
    acc = total_correct / max(1, total_count)
    return avg_loss, acc, np.array(all_targets), np.array(all_preds)


def train(
    images,
    gauss,
    labels,
    le,
    out_model,
    epochs=DEFAULT_EPOCHS,
    batch_size=DEFAULT_BATCH_SIZE,
    lr=DEFAULT_LR,
    dropout=DEFAULT_DROPOUT,
    weight_decay=DEFAULT_WEIGHT_DECAY,
    test_size=DEFAULT_VAL_SPLIT,
    holdout_test_size=DEFAULT_HOLD_OUT_TEST,
    random_state=DEFAULT_RANDOM_STATE,
    cutout_size=DEFAULT_CUTOUT_SIZE,
    normalize_mode="none",
    use_batchnorm=False,
    augment=False,
    log_every=DEFAULT_LOG_EVERY,
    splits=None,
):
    """
    Train AstroHybrid and checkpoint on best validation loss.
    If `splits` (from load_npy_splits) is given, the frozen train/val/test arrays are used as-is
    and `images`, `gauss`, `labels`, `test_size`, `holdout_test_size` are ignored.
    """
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    if splits is not None:
        X_train, G_train, y_train = splits["train"]
        X_val, G_val, y_val = splits["val"]
        test_loader = None
        if "test" in splits:
            X_test, G_test, y_test = splits["test"]
            test_ds = AstroDataset(X_test, G_test, y_test, augment=False, normalize_mode=normalize_mode)
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    elif holdout_test_size and holdout_test_size > 0.0:
        X_dev, X_test, G_dev, G_test, y_dev, y_test = train_test_split(
            images, gauss, labels, test_size=holdout_test_size, stratify=labels, random_state=random_state
        )
        rel_val_size = test_size / (1.0 - holdout_test_size)
        X_train, X_val, G_train, G_val, y_train, y_val = train_test_split(
            X_dev, G_dev, y_dev, test_size=rel_val_size, stratify=y_dev, random_state=random_state
        )
        test_ds = AstroDataset(X_test, G_test, y_test, augment=False, normalize_mode=normalize_mode)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    else:
        X_train, X_val, G_train, G_val, y_train, y_val = train_test_split(
            images, gauss, labels, test_size=test_size, stratify=labels, random_state=random_state
        )
        test_loader = None

    train_ds = AstroDataset(X_train, G_train, y_train, augment=augment, normalize_mode=normalize_mode)
    val_ds   = AstroDataset(X_val, G_val, y_val, augment=False, normalize_mode=normalize_mode)

    # Weighted sampler for class imbalance
    class_counts = np.bincount(y_train)
    class_weights = 1. / (class_counts + 1e-5)
    sample_weights = class_weights[y_train]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = AstroHybrid(
        n_classes=len(le.classes_),
        p_dropout=dropout,
        cutout_size=cutout_size,
        use_batchnorm=use_batchnorm,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Training on {device} ...")
    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for img, gauss_b, y in train_loader:
            img, gauss_b, y = img.to(device), gauss_b.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(img, gauss_b)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * y.size(0)
            train_correct += (logits.argmax(dim=1) == y).sum().item()
            train_total += y.size(0)
        train_acc = train_correct / max(1, train_total)

        val_loss_avg, val_acc, _, _ = evaluate_split(model, val_loader, loss_fn, device)
        if val_loss_avg < best_val_loss:
            best_val_loss = val_loss_avg
            if out_model:
                torch.save(model.state_dict(), out_model)
        if log_every and (epoch % log_every == 0 or epoch == 1):
            print(
                f"Epoch {epoch:3d}: "
                f"Train loss {train_loss/max(1, train_total):.4f}, Acc {train_acc:.3f} | "
                f"Val loss {val_loss_avg:.4f}, Acc {val_acc:.3f} (Best val loss: {best_val_loss:.4f})"
            )

    if out_model:
        print(f"Model saved to {out_model}")

    if test_loader is not None and out_model and os.path.exists(out_model):
        model.load_state_dict(torch.load(out_model, map_location=device))
        test_loss, test_acc, y_true, y_pred = evaluate_split(model, test_loader, loss_fn, device)
        print(f"\nHeld-out Test Set Evaluation -> Loss: {test_loss:.4f}, Accuracy: {test_acc:.3f}")
        print(classification_report(y_true, y_pred, target_names=list(le.classes_), zero_division=0))
        print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

    return best_val_loss


# ------------------ OPTUNA HYPERPARAMETER TUNING ------------------
def run_optuna_tuning(
    images,
    gauss,
    labels,
    le,
    out_model,
    n_trials=25,
    epochs=200,
    test_size=DEFAULT_VAL_SPLIT,
    random_state=DEFAULT_RANDOM_STATE,
    cutout_size=DEFAULT_CUTOUT_SIZE,
    normalize_mode="none",
    use_batchnorm=False,
    augment=False,
    study_db=None,
    study_name="astrohybrid_optuna_study",
):
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError("Optuna is required for --tune. Install it via `pip install optuna`.") from exc

    storage = f"sqlite:///{study_db}" if study_db else None
    study = optuna.create_study(direction="minimize", study_name=study_name, storage=storage, load_if_exists=True)

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.05, 0.5)
        weight_decay = trial.suggest_float("weight_decay", 1e-4, 0.2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
        val_loss = train(
            images,
            gauss,
            labels,
            le,
            out_model=None,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            dropout=dropout,
            weight_decay=weight_decay,
            test_size=test_size,
            holdout_test_size=0.0,
            random_state=random_state,
            cutout_size=cutout_size,
            normalize_mode=normalize_mode,
            use_batchnorm=use_batchnorm,
            augment=augment,
            log_every=0,
        )
        return val_loss

    print(f"[INFO] Running Optuna study '{study_name}' for {n_trials} trials ...")
    study.optimize(objective, n_trials=n_trials)
    best = study.best_params
    print(f"[INFO] Best Optuna trial validation loss: {study.best_value:.4f}")
    print(f"[INFO] Best Optuna parameters: {best}")
    print(f"[INFO] Retraining final model with best parameters and saving to {out_model} ...")
    train(
        images,
        gauss,
        labels,
        le,
        out_model=out_model,
        epochs=epochs,
        batch_size=best["batch_size"],
        lr=best["lr"],
        dropout=best["dropout"],
        weight_decay=best["weight_decay"],
        test_size=test_size,
        holdout_test_size=0.0,
        random_state=random_state,
        cutout_size=cutout_size,
        normalize_mode=normalize_mode,
        use_batchnorm=use_batchnorm,
        augment=augment,
        log_every=DEFAULT_LOG_EVERY,
    )
    return study


# ------------------ MAIN ENTRY ------------------
def build_arg_parser():
    parser = argparse.ArgumentParser(description="Train AstroHybrid (CNN+Gaussian) model for FIRST morphology.")
    parser.add_argument('--catalog', type=str, default=None, help="CSV with FITS paths and labels (or use --npy_dir)")
    parser.add_argument('--npy_dir', type=str, default=None, help="Directory with frozen X/G/y_{train,val,test}.npy splits; overrides --catalog")
    parser.add_argument('--fits_col', type=str, default='fits_cutout_path', help="CSV column with FITS cutout paths")
    parser.add_argument('--label_col', type=str, default='morphology_first', help="CSV column with class labels")
    parser.add_argument('--out_model', type=str, default='Notebook_GaussON_MiniLoss-400epoch.pt', help="Where to save .pt model")
    # Modular training hyperparameters (defaults match exact Optuna-tuned settings)
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS, help="Training epochs (default: 500)")
    parser.add_argument('--batch_size', type=int, default=DEFAULT_BATCH_SIZE, help="Mini-batch size (default: 8)")
    parser.add_argument('--lr', type=float, default=DEFAULT_LR, help="AdamW learning rate (default: 0.00110)")
    parser.add_argument('--dropout', type=float, default=DEFAULT_DROPOUT, help="Classifier dropout rate (default: 0.1106)")
    parser.add_argument('--weight_decay', type=float, default=DEFAULT_WEIGHT_DECAY, help="AdamW weight decay (default: 0.09863)")
    parser.add_argument('--val_split', type=float, default=DEFAULT_VAL_SPLIT, help="Validation split fraction (default: 0.15)")
    parser.add_argument('--test_split', type=float, default=DEFAULT_HOLD_OUT_TEST, help="Optional held-out test split fraction (default: 0.0)")
    parser.add_argument('--seed', type=int, default=DEFAULT_RANDOM_STATE, help="Random seed for stratified split (default: 42)")
    parser.add_argument('--cutout_size', type=int, default=DEFAULT_CUTOUT_SIZE, help="Expected FITS cutout dimension (default: 33)")
    parser.add_argument('--allow_resize', action='store_true', help="Center-crop or pad non-33x33 FITS cutouts instead of skipping")
    parser.add_argument('--normalize', type=str, default='none', choices=['none', 'minmax', 'zscore', 'asinh'], help="Cutout flux normalization mode (default: none)")
    parser.add_argument('--batchnorm', action='store_true', help="Enable BatchNorm2d layers inside CNN")
    parser.add_argument('--augment', action='store_true', help="Enable random 90-deg rotations and flips during training")
    parser.add_argument('--tune', action='store_true', help="Run automated Optuna hyperparameter search before saving best model")
    parser.add_argument('--n_trials', type=int, default=25, help="Number of Optuna trials when --tune is enabled (default: 25)")
    parser.add_argument('--study_db', type=str, default=None, help="Optional SQLite DB file to store Optuna study (e.g. my_study.db)")
    parser.add_argument('--x_mean', type=float, default=None, help="Initial 2D Gaussian x_mean (default: 16 for 33x33, else width//2)")
    parser.add_argument('--y_mean', type=float, default=None, help="Initial 2D Gaussian y_mean (default: 16 for 33x33, else height//2)")
    parser.add_argument('--x_stddev', type=float, default=DEFAULT_GAUSS_INIT["x_stddev"], help="Initial 2D Gaussian x_stddev (default: 5)")
    parser.add_argument('--y_stddev', type=float, default=DEFAULT_GAUSS_INIT["y_stddev"], help="Initial 2D Gaussian y_stddev (default: 5)")
    parser.add_argument('--theta', type=float, default=DEFAULT_GAUSS_INIT["theta"], help="Initial 2D Gaussian rotation angle theta (default: 0.0)")
    parser.add_argument('--log_every', type=int, default=DEFAULT_LOG_EVERY, help="Print training metrics every N epochs (default: 20)")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    gauss_kwargs = {
        "x_mean": args.x_mean,
        "y_mean": args.y_mean,
        "x_stddev": args.x_stddev,
        "y_stddev": args.y_stddev,
        "theta": args.theta,
    }
    splits = None
    if args.npy_dir:
        if args.tune:
            parser.error("--tune is not supported with --npy_dir; tune on a catalog instead.")
        splits = load_npy_splits(args.npy_dir, include_test=True)
        le = LabelEncoder().fit(LABELS)
        images = gauss = labels = None
        print("Frozen splits: " + ", ".join(f"{k}={len(v[2])}" for k, v in splits.items()))
    elif args.catalog:
        images, gauss, labels, le = preprocess_catalog(
            args.catalog,
            args.fits_col,
            args.label_col,
            label_classes=LABELS,
            cutout_size=args.cutout_size,
            allow_resize=args.allow_resize,
            gauss_kwargs=gauss_kwargs,
        )
    else:
        parser.error("Provide --catalog or --npy_dir.")
    if args.tune:
        run_optuna_tuning(
            images,
            gauss,
            labels,
            le,
            out_model=args.out_model,
            n_trials=args.n_trials,
            epochs=args.epochs,
            test_size=args.val_split,
            random_state=args.seed,
            cutout_size=args.cutout_size,
            normalize_mode=args.normalize,
            use_batchnorm=args.batchnorm,
            augment=args.augment,
            study_db=args.study_db,
        )
    else:
        train(
            images,
            gauss,
            labels,
            le,
            args.out_model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            test_size=args.val_split,
            holdout_test_size=args.test_split,
            random_state=args.seed,
            cutout_size=args.cutout_size,
            normalize_mode=args.normalize,
            use_batchnorm=args.batchnorm,
            augment=args.augment,
            log_every=args.log_every,
            splits=splits,
        )


if __name__ == "__main__":
    main()
