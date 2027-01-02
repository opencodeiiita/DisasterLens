"""
Train and freeze Random Forest, SVM, and U-Net models for FloodMapper
(opencodeiiita/DisasterLens, Issue #125) separately for Sentinel-1 (2 bands)
and Sentinel-2 (9 bands).

Protocol:
- Split manifest: ../PRAVIN-952006/splits.csv (event-based, zero event overlap).
  Credit: PRAVIN-952006 (Issue #83).
- Target mapping:
    * flood     = 1  (mask == 1 only)
    * not flood = 0  (mask in {0, 2, 3, 4, 5}, i.e., valid classes != 1)
    * ignore    = mask == 99 (NoData) and any pixel with non-finite band values
- Strict anti-leakage:
    * The `test` split is dropped immediately upon loading splits.csv and is
      NEVER read or touched anywhere in this script.
    * All scalers and per-channel normalizations are fit on `train` only.
    * All hyperparameters, checkpoints, and probability/score thresholds are
      selected on `val` only.

Usage:
    python train_models.py --data-dir "D:/Bobo_Projects26/DisasterLens_data/Dataset"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SEED = 42
IGNORE_VALUE = 99
SCRIPT_DIR = Path(__file__).resolve().parent
SPLITS_PATH = SCRIPT_DIR.parent / "PRAVIN-952006" / "splits.csv"
MODELS_DIR = SCRIPT_DIR / "models"
RESULTS_DIR = SCRIPT_DIR / "results"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_train_val_splits(splits_csv: Path, data_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(splits_csv)
    # Immediately drop test rows so test is never touched during training/tuning
    df = df[df["split"].isin(["train", "val"])].copy().reset_index(drop=True)

    # Verify zero event overlap between train and val
    train_events = set(df.loc[df["split"] == "train", "event_id"])
    val_events = set(df.loc[df["split"] == "val", "event_id"])
    assert len(train_events & val_events) == 0, "Event overlap detected between train and val!"

    # Filter to tiles present on disk
    exists_mask = df["image_path"].apply(lambda p: (data_dir / p).exists()) & df["mask_path"].apply(
        lambda p: (data_dir / p).exists()
    )
    df = df[exists_mask].copy().reset_index(drop=True)
    return df


def read_tile(data_dir: Path, image_rel: str, mask_rel: str, expected_bands: int):
    with rasterio.open(data_dir / image_rel) as src:
        img = src.read().astype(np.float32)  # (C, H, W)
    with rasterio.open(data_dir / mask_rel) as src:
        mask = src.read(1)  # (H, W)

    if img.shape[0] != expected_bands:
        raise ValueError(f"Expected {expected_bands} bands in {image_rel}, got {img.shape[0]}")

    valid = (mask != IGNORE_VALUE) & np.all(np.isfinite(img), axis=0)
    y = (mask == 1).astype(np.uint8)
    return img, y, valid


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict:
    y_true = y_true.astype(np.uint8)
    y_pred = y_pred.astype(np.uint8)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    denom_iou = tp + fp + fn
    iou = float(tp / denom_iou) if denom_iou > 0 else 0.0
    denom_f1 = 2 * tp + fp + fn
    f1 = float((2 * tp) / denom_f1) if denom_f1 > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    acc = float((tp + tn) / (tp + fp + fn + tn)) if (tp + fp + fn + tn) > 0 else 0.0

    out = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "iou": iou,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "accuracy": acc,
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


def select_best_threshold(y_true: np.ndarray, y_score: np.ndarray, grid: np.ndarray) -> tuple[float, dict]:
    best_thr = float(grid[0])
    best_metrics = {"iou": -1.0}
    for thr in grid:
        pred = (y_score >= thr).astype(np.uint8)
        m = compute_binary_metrics(y_true, pred, y_score=None)
        if m["iou"] > best_metrics["iou"]:
            best_thr = float(thr)
            best_metrics = m
    best_metrics.update(
        {
            "roc_auc": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else None,
            "pr_auc": float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else None,
        }
    )
    return best_thr, best_metrics


def sample_pixels_balanced_tiles(
    df: pd.DataFrame,
    data_dir: Path,
    expected_bands: int,
    max_tiles: int,
    px_per_tile: int,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Round-robin across events so small events are fairly represented."""
    rng = np.random.default_rng(seed)
    event_groups = {}
    for ev, g in df.groupby("event_id"):
        idxs = g.index.to_numpy().copy()
        rng.shuffle(idxs)
        event_groups[ev] = list(idxs)

    events = sorted(event_groups.keys())
    selected_indices = []
    while len(selected_indices) < max_tiles and any(event_groups[e] for e in events):
        for e in events:
            if event_groups[e] and len(selected_indices) < max_tiles:
                selected_indices.append(event_groups[e].pop())

    xs, ys = [], []
    for idx in selected_indices:
        row = df.loc[idx]
        img, y, valid = read_tile(data_dir, row["image_path"], row["mask_path"], expected_bands)
        v_idx = np.flatnonzero(valid)
        if v_idx.size == 0:
            continue
        take = min(px_per_tile, v_idx.size)
        chosen = rng.choice(v_idx, size=take, replace=False)
        flat_img = img.reshape(expected_bands, -1)[:, chosen].T
        flat_y = y.reshape(-1)[chosen]
        xs.append(flat_img)
        ys.append(flat_y)

    X = np.concatenate(xs, axis=0).astype(np.float32)
    Y = np.concatenate(ys, axis=0).astype(np.uint8)
    return X, Y


# ---------------------------------------------------------------------------
# U-Net Architecture & Loss (original implementation)
# ---------------------------------------------------------------------------


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CompactFloodUNet(nn.Module):
    def __init__(self, in_channels: int, base: int = 16, dropout: float = 0.15):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8, dropout=dropout * 0.5)
        self.bottleneck = ConvBlock(base * 8, base * 16, dropout=dropout)

        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base * 16, base * 8, kernel_size=1, bias=False),
        )
        self.dec4 = ConvBlock(base * 16, base * 8, dropout=dropout * 0.5)

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base * 8, base * 4, kernel_size=1, bias=False),
        )
        self.dec3 = ConvBlock(base * 8, base * 4)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base * 4, base * 2, kernel_size=1, bias=False),
        )
        self.dec2 = ConvBlock(base * 4, base * 2)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base * 2, base, kernel_size=1, bias=False),
        )
        self.dec1 = ConvBlock(base * 2, base)

        self.head = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1).squeeze(1)


class MaskedBCEDiceLoss(nn.Module):
    """BCE + Soft Dice loss that strictly masks out NoData (99) and non-finite pixels."""

    def __init__(self, pos_weight: float = 1.0, bce_ratio: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight), dtype=torch.float32))
        self.bce_ratio = bce_ratio
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        vm = valid_mask.to(logits.dtype)
        t = targets.to(logits.dtype)
        bce_map = F.binary_cross_entropy_with_logits(
            logits, t, pos_weight=self.pos_weight.to(logits.dtype), reduction="none"
        )
        bce = (bce_map * vm).sum() / vm.sum().clamp_min(1.0)

        probs = torch.sigmoid(logits) * vm
        t_masked = t * vm
        inter = (probs * t_masked).sum(dim=(1, 2))
        denom = probs.sum(dim=(1, 2)) + t_masked.sum(dim=(1, 2))
        has_fg = (t_masked.sum(dim=(1, 2)) > 0).to(logits.dtype)
        if has_fg.sum() > 0:
            dice_loss_per = 1.0 - (2.0 * inter + self.eps) / (denom + self.eps)
            dice_loss = (dice_loss_per * has_fg).sum() / has_fg.sum()
        else:
            dice_loss = bce.new_tensor(0.0)

        return self.bce_ratio * bce + (1.0 - self.bce_ratio) * dice_loss


def verify_ignore_index_loss() -> None:
    loss_fn = MaskedBCEDiceLoss(pos_weight=2.0)
    logits1 = torch.randn(2, 8, 8, requires_grad=True)
    targets = torch.randint(0, 2, (2, 8, 8)).float()
    valid = torch.ones(2, 8, 8, dtype=torch.bool)
    valid[:, 0:2, 0:2] = False  # Simulate mask == 99

    logits2 = logits1.detach().clone()
    logits2[:, 0:2, 0:2] += 100.0
    logits2.requires_grad_(True)

    l1 = loss_fn(logits1, targets, valid)
    l2 = loss_fn(logits2, targets, valid)
    l1.backward()
    diff = abs(float(l1.item() - l2.item()))
    grad_ignored = float(logits1.grad[:, 0:2, 0:2].abs().max().item())
    assert diff < 1e-6, f"Loss changed on ignored pixels: {diff}"
    assert grad_ignored == 0.0, f"Non-zero gradient on ignored pixels: {grad_ignored}"
    print(f"[check] MaskedBCEDiceLoss ignores class 99 (loss diff={diff:.2e}, max grad={grad_ignored:.2e})")


def compute_train_channel_stats(df_train: pd.DataFrame, data_dir: Path, expected_bands: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean/std strictly over valid train pixels."""
    sums = np.zeros(expected_bands, dtype=np.float64)
    sq_sums = np.zeros(expected_bands, dtype=np.float64)
    counts = np.zeros(expected_bands, dtype=np.float64)

    for row in df_train.itertuples(index=False):
        img, _, valid = read_tile(data_dir, row.image_path, row.mask_path, expected_bands)
        if not np.any(valid):
            continue
        vals = img[:, valid].astype(np.float64)
        sums += vals.sum(axis=1)
        sq_sums += (vals * vals).sum(axis=1)
        counts += vals.shape[1]

    mean = sums / np.maximum(counts, 1.0)
    var = np.maximum(sq_sums / np.maximum(counts, 1.0) - mean * mean, 1e-12)
    std = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32)


class FloodTileDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        data_dir: Path,
        expected_bands: int,
        mean: np.ndarray,
        std: np.ndarray,
        augment: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.expected_bands = expected_bands
        self.mean = mean.reshape(-1, 1, 1).astype(np.float32)
        self.std = std.reshape(-1, 1, 1).astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img, y, valid = read_tile(self.data_dir, row["image_path"], row["mask_path"], self.expected_bands)
        img = np.where(np.isfinite(img), img, self.mean)
        img = np.clip((img - self.mean) / (self.std + 1e-6), -10.0, 10.0)
        img = np.where(valid[None, :, :], img, 0.0).astype(np.float32)

        if self.augment:
            if random.random() < 0.5:
                img = img[:, :, ::-1]
                y = y[:, ::-1]
                valid = valid[:, ::-1]
            if random.random() < 0.5:
                img = img[:, ::-1, :]
                y = y[::-1, :]
                valid = valid[::-1, :]
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k, axes=(1, 2))
                y = np.rot90(y, k, axes=(0, 1))
                valid = np.rot90(valid, k, axes=(0, 1))

        return (
            torch.from_numpy(np.ascontiguousarray(img)),
            torch.from_numpy(np.ascontiguousarray(y.astype(np.float32))),
            torch.from_numpy(np.ascontiguousarray(valid.astype(bool))),
        )


def train_sensor_pipeline(
    sensor: str,
    expected_bands: int,
    df_all: pd.DataFrame,
    data_dir: Path,
    device: torch.device,
    epochs_s1: int,
    epochs_s2: int,
) -> dict:
    print(f"\n{'=' * 72}\nSENSOR: {sensor} ({expected_bands} raw bands)\n{'=' * 72}")
    df_s = df_all[df_all["sensor"] == sensor].copy().reset_index(drop=True)
    df_tr = df_s[df_s["split"] == "train"].copy().reset_index(drop=True)
    df_va = df_s[df_s["split"] == "val"].copy().reset_index(drop=True)
    print(
        f"Tiles -> train: {len(df_tr)} ({df_tr['event_id'].nunique()} events), "
        f"val: {len(df_va)} ({df_va['event_id'].nunique()} events)"
    )

    sensor_key = sensor.lower()
    summary: dict = {
        "sensor": sensor,
        "bands": expected_bands,
        "train_tiles": int(len(df_tr)),
        "train_events": int(df_tr["event_id"].nunique()),
        "val_tiles": int(len(df_va)),
        "val_events": int(df_va["event_id"].nunique()),
    }

    # ------------------------------------------------------------------
    # 1. Sample pixel data for Random Forest & SVM (train + val)
    # ------------------------------------------------------------------
    t0 = time.time()
    max_tr_tiles = 1200 if sensor == "Sentinel1" else len(df_tr)
    px_tr = 150 if sensor == "Sentinel1" else 150
    max_va_tiles = 600 if sensor == "Sentinel1" else len(df_va)
    px_va = 200

    X_tr, y_tr = sample_pixels_balanced_tiles(df_tr, data_dir, expected_bands, max_tr_tiles, px_tr, seed=SEED)
    X_va, y_va = sample_pixels_balanced_tiles(df_va, data_dir, expected_bands, max_va_tiles, px_va, seed=SEED + 1)
    print(
        f"Pixel sample ({time.time() - t0:.1f}s) -> X_tr: {X_tr.shape} (flood {100 * y_tr.mean():.2f}%), "
        f"X_va: {X_va.shape} (flood {100 * y_va.mean():.2f}%)"
    )
    summary["pixel_sample"] = {
        "train_pixels": int(len(y_tr)),
        "train_flood_pct": float(100 * y_tr.mean()),
        "val_pixels": int(len(y_va)),
        "val_flood_pct": float(100 * y_va.mean()),
    }

    # ------------------------------------------------------------------
    # 2. Random Forest (val-tuned hyperparameters & threshold)
    # ------------------------------------------------------------------
    print("\n--- Training Random Forest ---")
    rf_grid = [
        {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 10, "class_weight": None},
        {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 10, "class_weight": "balanced"},
        {"n_estimators": 100, "max_depth": 18, "min_samples_leaf": 5, "class_weight": "balanced"},
        {"n_estimators": 100, "max_depth": 18, "min_samples_leaf": 10, "class_weight": None},
    ]
    thr_grid_prob = np.linspace(0.20, 0.80, 25)
    best_rf = None
    best_rf_cfg = None
    best_rf_thr = 0.5
    best_rf_metrics = {"iou": -1.0}
    rf_trials = []

    for cfg in rf_grid:
        t1 = time.time()
        clf = RandomForestClassifier(random_state=SEED, n_jobs=-1, **cfg)
        clf.fit(X_tr, y_tr)
        val_prob = clf.predict_proba(X_va)[:, 1]
        thr, m = select_best_threshold(y_va, val_prob, thr_grid_prob)
        rf_trials.append({"cfg": cfg, "thr": thr, "val_iou": m["iou"], "val_f1": m["f1"], "roc_auc": m["roc_auc"]})
        print(
            f"  RF {cfg} -> thr={thr:.3f}, val IoU={m['iou']:.4f}, F1={m['f1']:.4f}, "
            f"ROC-AUC={m['roc_auc']:.4f} ({time.time() - t1:.1f}s)"
        )
        if m["iou"] > best_rf_metrics["iou"]:
            best_rf = clf
            best_rf_cfg = cfg
            best_rf_thr = thr
            best_rf_metrics = m

    # Refit best RF config with more trees? Keep tuned model exact so val metrics match saved artifact.
    rf_path = MODELS_DIR / f"rf_{sensor_key}.joblib"
    joblib.dump(
        {"model": best_rf, "threshold": best_rf_thr, "config": best_rf_cfg, "bands": expected_bands},
        rf_path,
        compress=3,
    )
    print(f"Saved {rf_path.name} ({rf_path.stat().st_size / 1e6:.2f} MB) | best val IoU={best_rf_metrics['iou']:.4f}")
    summary["rf"] = {
        "config": best_rf_cfg,
        "threshold": best_rf_thr,
        "val_metrics": best_rf_metrics,
        "trials": rf_trials,
    }

    # ------------------------------------------------------------------
    # 3. SVM (RBF, train-only StandardScaler, val-tuned)
    # ------------------------------------------------------------------
    print("\n--- Training SVM (RBF) ---")
    rng = np.random.default_rng(SEED + 2)
    svm_max_train = 30000
    if len(X_tr) > svm_max_train:
        sub_idx = rng.choice(len(X_tr), size=svm_max_train, replace=False)
        X_tr_svm, y_tr_svm = X_tr[sub_idx], y_tr[sub_idx]
    else:
        X_tr_svm, y_tr_svm = X_tr, y_tr

    scaler = StandardScaler()
    X_tr_svm_s = scaler.fit_transform(X_tr_svm)
    assert scaler.n_samples_seen_ == len(X_tr_svm), "Scaler leakage check failed!"
    X_va_s = scaler.transform(X_va)

    svm_grid = [
        {"C": 0.5, "gamma": "scale", "class_weight": None},
        {"C": 0.5, "gamma": "scale", "class_weight": "balanced"},
        {"C": 2.0, "gamma": "scale", "class_weight": "balanced"},
        {"C": 2.0, "gamma": "scale", "class_weight": None},
    ]
    best_svm = None
    best_svm_cfg = None
    best_svm_thr = 0.0
    best_svm_metrics = {"iou": -1.0}
    svm_trials = []

    for cfg in svm_grid:
        t1 = time.time()
        svc = SVC(kernel="rbf", cache_size=500, random_state=SEED, **cfg)
        svc.fit(X_tr_svm_s, y_tr_svm)
        val_dec = svc.decision_function(X_va_s)
        thr_grid_dec = np.quantile(val_dec, np.linspace(0.50, 0.99, 25))
        thr_grid_dec = np.unique(np.append(thr_grid_dec, 0.0))
        thr, m = select_best_threshold(y_va, val_dec, thr_grid_dec)
        svm_trials.append({"cfg": cfg, "thr": thr, "val_iou": m["iou"], "val_f1": m["f1"], "roc_auc": m["roc_auc"]})
        print(
            f"  SVM {cfg} -> thr={thr:.3f}, val IoU={m['iou']:.4f}, F1={m['f1']:.4f}, "
            f"ROC-AUC={m['roc_auc']:.4f} ({time.time() - t1:.1f}s)"
        )
        if m["iou"] > best_svm_metrics["iou"]:
            best_svm = svc
            best_svm_cfg = cfg
            best_svm_thr = thr
            best_svm_metrics = m

    scaler_path = MODELS_DIR / f"scaler_{sensor_key}.joblib"
    svm_path = MODELS_DIR / f"svm_{sensor_key}.joblib"
    joblib.dump(scaler, scaler_path, compress=3)
    joblib.dump(
        {
            "model": best_svm,
            "threshold": best_svm_thr,
            "config": best_svm_cfg,
            "bands": expected_bands,
            "train_samples": int(len(X_tr_svm)),
        },
        svm_path,
        compress=3,
    )
    print(f"Saved {svm_path.name} ({svm_path.stat().st_size / 1e6:.2f} MB) | best val IoU={best_svm_metrics['iou']:.4f}")
    summary["svm"] = {
        "config": best_svm_cfg,
        "threshold": best_svm_thr,
        "train_samples": int(len(X_tr_svm)),
        "val_metrics": best_svm_metrics,
        "trials": svm_trials,
    }

    # ------------------------------------------------------------------
    # 4. U-Net (PyTorch, AMP on GPU, train-only normalization, NoData masked)
    # ------------------------------------------------------------------
    print("\n--- Training CompactFloodUNet ---")
    t1 = time.time()
    mean, std = compute_train_channel_stats(df_tr, data_dir, expected_bands)
    print(f"Train-only channel stats computed in {time.time() - t1:.1f}s")
    print(f"  mean: {np.round(mean, 4).tolist()}")
    print(f"  std : {np.round(std, 4).tolist()}")

    # Estimate train positive class weight gently (sqrt ratio capped to [1.5, 4.0])
    pos_frac = max(float(y_tr.mean()), 1e-4)
    pos_weight_val = float(np.clip(math.sqrt((1.0 - pos_frac) / pos_frac), 1.5, 4.0))
    print(f"  MaskedBCEDiceLoss pos_weight={pos_weight_val:.3f}")

    # Subsample S1 train tiles slightly only if needed for wall-clock; RTX 3050 handles ~3000-4000 S1 tiles super fast
    df_tr_unet = df_tr
    if sensor == "Sentinel1" and len(df_tr) > 4000:
        rng_u = np.random.default_rng(SEED + 3)
        event_groups = {ev: list(g.index.to_numpy()) for ev, g in df_tr.groupby("event_id")}
        for ev in event_groups:
            rng_u.shuffle(event_groups[ev])
        chosen = []
        evs = sorted(event_groups.keys())
        while len(chosen) < 4000 and any(event_groups[e] for e in evs):
            for e in evs:
                if event_groups[e] and len(chosen) < 4000:
                    chosen.append(event_groups[e].pop())
        df_tr_unet = df_tr.loc[chosen].reset_index(drop=True)
        print(f"  Using {len(df_tr_unet)} event-balanced S1 train tiles per epoch for speed")

    df_va_unet = df_va
    if sensor == "Sentinel1" and len(df_va) > 800:
        rng_v = np.random.default_rng(SEED + 4)
        event_groups = {ev: list(g.index.to_numpy()) for ev, g in df_va.groupby("event_id")}
        for ev in event_groups:
            rng_v.shuffle(event_groups[ev])
        chosen = []
        evs = sorted(event_groups.keys())
        while len(chosen) < 800 and any(event_groups[e] for e in evs):
            for e in evs:
                if event_groups[e] and len(chosen) < 800:
                    chosen.append(event_groups[e].pop())
        df_va_unet = df_va.loc[chosen].reset_index(drop=True)
        print(f"  Using {len(df_va_unet)} event-balanced S1 val tiles for checkpointing")

    train_ds = FloodTileDataset(df_tr_unet, data_dir, expected_bands, mean, std, augment=True)
    val_ds = FloodTileDataset(df_va_unet, data_dir, expected_bands, mean, std, augment=False)
    batch_size = 32 if device.type == "cuda" else 16
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = CompactFloodUNet(in_channels=expected_bands, base=16, dropout=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,} | device: {device}")

    criterion = MaskedBCEDiceLoss(pos_weight=pos_weight_val, bce_ratio=0.5).to(device)
    epochs = epochs_s1 if sensor == "Sentinel1" else epochs_s2
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    use_amp = device.type == "cuda"
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_iou = -1.0
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        tr_loss_sum = 0.0
        for x_b, y_b, v_b in train_loader:
            x_b = x_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)
            v_b = v_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x_b)
                loss = criterion(logits, y_b, v_b)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp_scaler.step(optimizer)
            amp_scaler.update()
            tr_loss_sum += float(loss.item()) * len(x_b)
        scheduler.step()
        tr_loss = tr_loss_sum / len(train_ds)

        model.eval()
        va_loss_sum = 0.0
        tp = fp = fn = tn = 0
        with torch.no_grad():
            for x_b, y_b, v_b in val_loader:
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
                v_b = v_b.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x_b)
                    loss = criterion(logits, y_b, v_b)
                va_loss_sum += float(loss.item()) * len(x_b)
                preds = (torch.sigmoid(logits) >= 0.5) & v_b
                t_bool = (y_b > 0.5) & v_b
                tp += int((preds & t_bool).sum().item())
                fp += int((preds & ~t_bool & v_b).sum().item())
                fn += int((~preds & t_bool).sum().item())
                tn += int((~preds & ~t_bool & v_b).sum().item())
        va_loss = va_loss_sum / len(val_ds)
        va_iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
        va_f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        va_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        va_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_iou": va_iou,
                "val_f1": va_f1,
                "val_precision": va_prec,
                "val_recall": va_rec,
            }
        )
        marker = ""
        if va_iou > best_val_iou:
            best_val_iou = va_iou
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = " *"
        print(
            f"  ep {epoch:02d}/{epochs} | tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} | "
            f"val IoU={va_iou:.4f} F1={va_f1:.4f} P={va_prec:.4f} R={va_rec:.4f} "
            f"({time.time() - t_ep:.1f}s){marker}"
        )

    # Restore best checkpoint and select optimal probability threshold strictly on val
    model.load_state_dict(best_state)
    model.eval()
    va_probs_list, va_targets_list = [], []
    rng_th = np.random.default_rng(SEED + 5)
    with torch.no_grad():
        for x_b, y_b, v_b in val_loader:
            x_b = x_b.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = torch.sigmoid(model(x_b)).cpu().numpy()
            yb = y_b.numpy()
            vb = v_b.numpy()
            flat_p = probs[vb]
            flat_y = yb[vb].astype(np.uint8)
            if flat_p.size > 40000:
                idx = rng_th.choice(flat_p.size, size=40000, replace=False)
                flat_p = flat_p[idx]
                flat_y = flat_y[idx]
            va_probs_list.append(flat_p)
            va_targets_list.append(flat_y)

    va_probs_all = np.concatenate(va_probs_list)
    va_targets_all = np.concatenate(va_targets_list)
    best_unet_thr, best_unet_metrics = select_best_threshold(
        va_targets_all, va_probs_all, np.linspace(0.25, 0.80, 23)
    )
    print(
        f"Best U-Net checkpoint: epoch {best_epoch} | val IoU@0.5={best_val_iou:.4f} | "
        f"tuned thr={best_unet_thr:.3f} -> val IoU={best_unet_metrics['iou']:.4f}, "
        f"F1={best_unet_metrics['f1']:.4f}, ROC-AUC={best_unet_metrics['roc_auc']:.4f}"
    )

    unet_path = MODELS_DIR / f"unet_{sensor_key}_best.pt"
    torch.save(
        {
            "state_dict": best_state,
            "in_channels": expected_bands,
            "base": 16,
            "dropout": 0.15,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "threshold": best_unet_thr,
            "best_epoch": best_epoch,
            "best_val_iou_at_05": best_val_iou,
            "pos_weight": pos_weight_val,
            "n_params": n_params,
            "train_tiles_used": int(len(df_tr_unet)),
            "val_tiles_used": int(len(df_va_unet)),
        },
        unet_path,
    )
    print(f"Saved {unet_path.name} ({unet_path.stat().st_size / 1e6:.2f} MB)")

    summary["unet"] = {
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_iou_at_05": best_val_iou,
        "threshold": best_unet_thr,
        "val_metrics_tuned_thr": best_unet_metrics,
        "train_tiles_used": int(len(df_tr_unet)),
        "val_tiles_used": int(len(df_va_unet)),
        "history": history,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs-s1", type=int, default=18)
    parser.add_argument("--epochs-s2", type=int, default=30)
    args = parser.parse_args()

    seed_everything(SEED)
    verify_ignore_index_loss()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    df_all = load_train_val_splits(SPLITS_PATH, args.data_dir)
    print(f"Loaded {len(df_all)} train+val tiles on disk from {SPLITS_PATH}")

    full_summary = {}
    for sensor, bands in [("Sentinel1", 2), ("Sentinel2", 9)]:
        full_summary[sensor] = train_sensor_pipeline(
            sensor=sensor,
            expected_bands=bands,
            df_all=df_all,
            data_dir=args.data_dir,
            device=device,
            epochs_s1=args.epochs_s1,
            epochs_s2=args.epochs_s2,
        )

    out_json = RESULTS_DIR / "train_val_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    print(f"\nAll models trained and frozen. Summary written to {out_json}")


if __name__ == "__main__":
    main()
