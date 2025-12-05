#!/usr/bin/env python3
"""
Train AstroHybrid Model for FIRST Radio Source Morphology

- Loads CSV with FITS cutout paths and morphology labels
- Extracts 2D Gaussian shape features
- Handles class imbalance via weighted random sampling
- Saves PyTorch state_dict (.pt) for use in streamlined_model.py

Usage:
python train_classifier.py --catalog catalog.csv --fits_col fits_cutout_path --label_col morphology_first --out_model Notebook_GaussON_MiniLoss-400epoch.pt
"""

import os
import argparse
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.modeling import models, fitting
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# ------------------ MODEL DEFINITION ------------------
class AstroHybrid(nn.Module):
    """
    CNN + Gaussian features MLP classifier for radio morphology.
    Assumes use_gauss=True.
    """
    def __init__(self, n_classes=4, p_dropout=0.3):
        super().__init__()
        self.use_gauss = True
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten()
        )
        self.cnn_out = 64 * 4 * 4
        self.mlp = nn.Sequential(
            nn.Linear(3, 16), nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 16), nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(self.cnn_out + 16, 64), nn.ReLU(),
            nn.Dropout(p_dropout),
            nn.Linear(64, n_classes)
        )
    def forward(self, img, gauss):
        feat_img = self.cnn(img)
        feat_gauss = self.mlp(gauss)
        fused = torch.cat([feat_img, feat_gauss], dim=1)
        return self.fc(fused)

# ------------------ GAUSSIAN EXTRACTOR ------------------
def gaussian_params(arr):
    arr = np.nan_to_num(arr)
    arr = arr / (arr.max() + 1e-6)
    y, x = np.mgrid[:arr.shape[0], :arr.shape[1]]
    g_init = models.Gaussian2D(amplitude=1, x_mean=16, y_mean=16,
                               x_stddev=5, y_stddev=5, theta=0.0,
                               fixed={'amplitude': True})
    fit = fitting.LevMarLSQFitter()
    g_fit = fit(g_init, x, y, arr)
    return [g_fit.x_stddev.value, g_fit.y_stddev.value, g_fit.theta.value]

# ------------------ DATASET WRAPPER ------------------
class AstroDataset(Dataset):
    def __init__(self, images, gauss, labels):
        self.images = images
        self.gauss = torch.tensor(gauss, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        img_tensor = torch.tensor(self.images[idx], dtype=torch.float32).unsqueeze(0)
        gauss_tensor = self.gauss[idx]
        return img_tensor, gauss_tensor, self.labels[idx]

# ------------------ DATA PREPROCESSING ------------------
def preprocess_catalog(catalog_csv, fits_col='fits_cutout_path', label_col='morphology_first', label_classes=None):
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
    valid_labels = label_classes if label_classes else sorted(df[label_col].unique())
    le = LabelEncoder()
    le.fit(valid_labels)
    images, gauss, labels = [], [], []
    print(f"Extracting cutouts and features from {len(df)} sources ...")
    for i, row in tqdm(df.iterrows(), total=len(df)):
        fits_path = row[fits_col]
        if not isinstance(fits_path, str) or not os.path.exists(fits_path):
            continue
        try:
            with fits.open(fits_path) as hdul:
                arr = hdul[0].data
            if arr is None or arr.shape != (33,33): continue
            g = gaussian_params(arr)
            label = row[label_col]
            if label not in le.classes_: continue
            images.append(np.nan_to_num(arr))
            gauss.append(g)
            labels.append(le.transform([label])[0])
        except Exception as e:
            print(f"Skipped {fits_path} due to error: {e}")
            continue
    print(f"Final dataset: {len(images)} samples.")
    return np.stack(images), np.stack(gauss), np.array(labels), le

# ------------------ TRAINING ------------------
def train(
    images, gauss, labels, le, out_model, epochs=500, batch_size=8, lr=0.00110, dropout=0.1106, weight_decay=0.09863
):
    X_train, X_val, G_train, G_val, y_train, y_val = train_test_split(
        images, gauss, labels, test_size=0.15, stratify=labels, random_state=42
    )
    train_ds = AstroDataset(X_train, G_train, y_train)
    val_ds   = AstroDataset(X_val, G_val, y_val)
    # Weighted sampler for class imbalance
    class_counts = np.bincount(y_train)
    class_weights = 1. / (class_counts + 1e-5)
    sample_weights = class_weights[y_train]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    model = AstroHybrid(n_classes=len(le.classes_), p_dropout=dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Training on {device} ...")
    best_val_loss = float('inf')
    for epoch in range(1, epochs+1):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        for img, gauss, y in train_loader:
            img, gauss, y = img.to(device), gauss.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(img, gauss)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * y.size(0)
            train_correct += (logits.argmax(dim=1) == y).sum().item()
            train_total += y.size(0)
        train_acc = train_correct / train_total
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for img, gauss, y in val_loader:
                img, gauss, y = img.to(device), gauss.to(device), y.to(device)
                logits = model(img, gauss)
                loss = loss_fn(logits, y)
                val_loss += loss.item() * y.size(0)
                val_correct += (logits.argmax(dim=1) == y).sum().item()
                val_total += y.size(0)
        val_acc = val_correct / val_total
        if val_loss/val_total < best_val_loss:
            best_val_loss = val_loss/val_total
            torch.save(model.state_dict(), out_model)
        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}: "
                f"Train loss {train_loss/train_total:.4f}, Acc {train_acc:.3f} | "
                f"Val loss {val_loss/val_total:.4f}, Acc {val_acc:.3f} (Best val loss: {best_val_loss:.4f})"
            )
    print(f"Model saved to {out_model}")

# ------------------ MAIN ENTRY ------------------
def main():
    parser = argparse.ArgumentParser(description="Train AstroHybrid (CNN+Gaussian) model for FIRST morphology.")
    parser.add_argument('--catalog', type=str, required=True, help="CSV with FITS paths and labels")
    parser.add_argument('--fits_col', type=str, default='fits_cutout_path', help="CSV column with FITS cutout paths")
    parser.add_argument('--label_col', type=str, default='morphology_first', help="CSV column with class labels")
    parser.add_argument('--out_model', type=str, default='Notebook_GaussON_MiniLoss-400epoch.pt', help="Where to save .pt model")
    args = parser.parse_args()
    # Fixed label order for reproducibility, matches streamlined_model.py
    LABEL_ENCODER_CLASSES = ['COMPACT', 'EXTENDED', 'FAINT', 'FRII']
    images, gauss, labels, le = preprocess_catalog(
        args.catalog, args.fits_col, args.label_col, label_classes=LABEL_ENCODER_CLASSES
    )
    train(
        images, gauss, labels, le, args.out_model,
        epochs=500, batch_size=8, lr=0.00110, dropout=0.1106, weight_decay=0.09863
    )

if __name__ == "__main__":
    main()
