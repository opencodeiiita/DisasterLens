"""Reusable georeferenced flood prediction pipeline for STURM-Flood U-Net models.

Loads the trained Sentinel-1 or Sentinel-2 FloodUNet checkpoint (without
retraining), validates band count, applies the exact train-time standardization
stored inside the checkpoint, handles NoData / invalid pixels strictly, runs
full-tile or overlapping sliding-window inference for arbitrary raster sizes,
and writes a binary georeferenced GeoTIFF mask (1=Flood, 0=Non-flood, 99=NoData)
preserving the input CRS, transform, and spatial dimensions.

Python API:
    from predict import predict
    info = predict("input.tif", sensor="sentinel2", output_path="mask.tif")

CLI:
    python predict.py --input input.tif --sensor sentinel2 --output mask.tif
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F

NODATA_OUTPUT = 99

SENSOR_ALIASES: dict[str, str] = {
    "sentinel1": "sentinel1",
    "sentinel-1": "sentinel1",
    "s1": "sentinel1",
    "sentinel2": "sentinel2",
    "sentinel-2": "sentinel2",
    "s2": "sentinel2",
}

EXPECTED_CHANNELS: dict[str, int] = {
    "sentinel1": 2,
    "sentinel2": 9,
}

DEFAULT_CHECKPOINTS: dict[str, str] = {
    "sentinel1": "models/unet_sentinel1_best.pt",
    "sentinel2": "models/unet_sentinel2_best.pt",
}


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.proj(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class FloodUNet(nn.Module):
    """4-level U-Net matching the checkpoints trained in Issue #124."""

    def __init__(
        self,
        in_channels: int,
        base: int = 24,
        dropout_enc: float = 0.10,
        dropout_bot: float = 0.20,
    ):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8, dropout=dropout_enc)
        self.pool = nn.MaxPool2d(2)

        self.bot = DoubleConv(base * 8, base * 16, dropout=dropout_bot)

        self.up4 = UpBlock(base * 16, base * 8, base * 8, dropout=dropout_enc)
        self.up3 = UpBlock(base * 8, base * 4, base * 4)
        self.up2 = UpBlock(base * 4, base * 2, base * 2)
        self.up1 = UpBlock(base * 2, base, base)

        self.head = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bot(self.pool(e4))
        d4 = self.up4(b, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        return self.head(d1)


def normalize_sensor_name(sensor: str) -> str:
    key = sensor.strip().lower()
    if key not in SENSOR_ALIASES:
        raise ValueError(
            f"Unsupported sensor '{sensor}'. Expected one of: Sentinel-1 ('sentinel1', 's1') "
            "or Sentinel-2 ('sentinel2', 's2')."
        )
    return SENSOR_ALIASES[key]


def load_checkpoint_model(
    sensor_key: str,
    checkpoint_path: str | Path | None,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load FloodUNet weights and train-time preprocessing metadata from checkpoint."""
    expected_ch = EXPECTED_CHANNELS[sensor_key]
    ckpt_file = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else Path(__file__).resolve().parent / DEFAULT_CHECKPOINTS[sensor_key]
    )
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    ckpt_channels = int(ckpt["in_channels"])
    if ckpt_channels != expected_ch:
        raise ValueError(
            f"Checkpoint band count mismatch for {sensor_key}: "
            f"checkpoint expects {ckpt_channels} bands, sensor expects {expected_ch}."
        )

    model = FloodUNet(
        in_channels=ckpt_channels,
        base=int(ckpt["base_channels"]),
        dropout_enc=float(ckpt.get("dropout_enc", 0.10)),
        dropout_bot=float(ckpt.get("dropout_bot", 0.20)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    meta = {
        "checkpoint_path": str(ckpt_file),
        "epoch": int(ckpt.get("epoch", -1)),
        "in_channels": ckpt_channels,
        "mean": np.asarray(ckpt["mean"], dtype=np.float32),
        "std": np.asarray(ckpt["std"], dtype=np.float32),
        "clip_z": float(ckpt.get("clip_z", 10.0)),
        "threshold": float(ckpt.get("threshold", 0.5)),
        "val_iou": float(ckpt.get("val_metrics", {}).get("iou", float("nan"))),
    }
    return model, meta


def _compute_valid_mask(img: np.ndarray, src_nodata: float | int | None) -> np.ndarray:
    """Return boolean mask (H, W) marking pixels valid for model inference."""
    finite = np.all(np.isfinite(img), axis=0)
    nonzero = np.any(img != 0.0, axis=0)
    valid = finite & nonzero

    if src_nodata is not None:
        if isinstance(src_nodata, float) and np.isnan(src_nodata):
            pass  # Already excluded by np.isfinite above.
        elif src_nodata != 0.0:
            # Exclude pixels where all bands equal raster-declared nodata.
            not_nodata = ~np.all(np.isclose(img, float(src_nodata)), axis=0)
            valid &= not_nodata
    return valid


def _standardize(
    img: np.ndarray,
    valid: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    clip_z: float,
) -> np.ndarray:
    """Apply exact train-time per-channel z-score standardization and clipping."""
    safe_img = np.nan_to_num(img.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    mean_v = mean[:, None, None]
    std_v = np.maximum(std, 1e-6)[:, None, None]
    normed = (safe_img - mean_v) / std_v
    np.clip(normed, -clip_z, clip_z, out=normed)
    normed *= valid[None, :, :].astype(np.float32)
    return normed


def _pad_to_multiple(arr: np.ndarray, multiple: int = 16) -> tuple[np.ndarray, int, int]:
    """Pad (C, H, W) array on bottom/right so H and W are divisible by multiple."""
    _, h, w = arr.shape
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return arr, 0, 0
    mode = "reflect" if (h > pad_h and w > pad_w) else "edge"
    padded = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w)), mode=mode)
    return padded, pad_h, pad_w


def _predict_single_patch(model: nn.Module, patch: np.ndarray, device: torch.device) -> np.ndarray:
    """Run U-Net forward pass on one (C, H, W) float32 array and return (H, W) probs."""
    padded, pad_h, pad_w = _pad_to_multiple(patch, multiple=16)
    x = torch.from_numpy(np.ascontiguousarray(padded)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()
    if pad_h or pad_w:
        probs = probs[: patch.shape[1], : patch.shape[2]]
    return probs.astype(np.float32)


def _predict_array(
    model: nn.Module,
    normed: np.ndarray,
    device: torch.device,
    tile_size: int = 256,
    overlap: int = 32,
) -> np.ndarray:
    """Infer probabilities on arbitrary (C, H, W) rasters via direct or sliding-window pass."""
    _, h, w = normed.shape
    if h <= tile_size and w <= tile_size:
        return _predict_single_patch(model, normed, device)

    step = max(tile_size - overlap, 1)
    # Smooth 2D tent blending weight to eliminate tile seam artifacts.
    wy = np.bartlett(tile_size + 2)[1:-1].astype(np.float32)
    wx = np.bartlett(tile_size + 2)[1:-1].astype(np.float32)
    weight_tile = np.outer(wy, wx)
    weight_tile = np.maximum(weight_tile, 1e-3)

    ys = list(range(0, max(h - tile_size, 0) + 1, step))
    xs = list(range(0, max(w - tile_size, 0) + 1, step))
    if ys[-1] != max(h - tile_size, 0):
        ys.append(max(h - tile_size, 0))
    if xs[-1] != max(w - tile_size, 0):
        xs.append(max(w - tile_size, 0))

    prob_acc = np.zeros((h, w), dtype=np.float32)
    weight_acc = np.zeros((h, w), dtype=np.float32)

    for y0 in ys:
        y1 = min(y0 + tile_size, h)
        for x0 in xs:
            x1 = min(x0 + tile_size, w)
            patch = normed[:, y0:y1, x0:x1]
            p = _predict_single_patch(model, patch, device)
            ph, pw = p.shape
            w_sub = weight_tile[:ph, :pw] if (ph < tile_size or pw < tile_size) else weight_tile
            prob_acc[y0:y1, x0:x1] += p * w_sub
            weight_acc[y0:y1, x0:x1] += w_sub

    return prob_acc / np.maximum(weight_acc, 1e-6)


def predict(
    image_path: str | Path,
    sensor: str,
    output_path: str | Path,
    checkpoint_path: str | Path | None = None,
    threshold: float | None = None,
    tile_size: int = 256,
    overlap: int = 32,
    device: str | torch.device | None = None,
    prob_output_path: str | Path | None = None,
    model_and_meta: tuple[nn.Module, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run flood segmentation inference on a GeoTIFF and write a georeferenced mask.

    Parameters
    ----------
    image_path:
        Path to the input multi-band GeoTIFF.
    sensor:
        ``"sentinel1"`` (2 bands) or ``"sentinel2"`` (9 bands); aliases ``s1``/``s2`` accepted.
    output_path:
        Destination path for the output binary GeoTIFF (``1=Flood``, ``0=Non-flood``, ``99=NoData``).
    checkpoint_path:
        Optional override path to a trained ``.pt`` checkpoint. Defaults to ``models/unet_<sensor>_best.pt``.
    threshold:
        Optional probability threshold override. Defaults to the checkpoint's stored threshold (``0.5``).
    tile_size:
        Window size for sliding-window inference on rasters larger than ``tile_size``.
    overlap:
        Overlap (pixels) between adjacent sliding windows.
    device:
        ``"cuda"``, ``"cpu"``, or ``None`` (auto-select CUDA when available).
    prob_output_path:
        Optional path to also save continuous float32 flood probabilities (NoData = ``NaN``).
    model_and_meta:
        Optional pre-loaded ``(model, meta)`` tuple from :func:`load_checkpoint_model` to avoid
        reloading weights across batch calls.

    Returns
    -------
    dict
        Metadata and prediction summary (dimensions, CRS, transform, pixel counts, runtime).
    """
    t0 = time.time()
    sensor_key = normalize_sensor_name(sensor)
    expected_ch = EXPECTED_CHANNELS[sensor_key]
    image_path = Path(image_path)
    output_path = Path(output_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Input GeoTIFF not found: {image_path}")

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    with rasterio.open(image_path) as src:
        band_count = src.count
        if band_count != expected_ch:
            raise ValueError(
                f"Band count mismatch for sensor '{sensor}': "
                f"expected {expected_ch} band(s), but '{image_path.name}' has {band_count}."
            )
        img = src.read()  # (C, H, W)
        crs = src.crs
        transform = src.transform
        height, width = src.height, src.width
        src_nodata = src.nodata

    if model_and_meta is not None:
        model, meta = model_and_meta
    else:
        model, meta = load_checkpoint_model(sensor_key, checkpoint_path, dev)

    thr = float(meta["threshold"] if threshold is None else threshold)
    valid = _compute_valid_mask(img, src_nodata)

    if int(valid.sum()) == 0:
        probs = np.full((height, width), np.nan, dtype=np.float32)
        binary_mask = np.full((height, width), NODATA_OUTPUT, dtype=np.uint8)
    else:
        normed = _standardize(img, valid, meta["mean"], meta["std"], meta["clip_z"])
        probs_raw = _predict_array(model, normed, dev, tile_size=tile_size, overlap=overlap)
        probs = np.where(valid, probs_raw, np.nan).astype(np.float32)
        binary_mask = np.full((height, width), NODATA_OUTPUT, dtype=np.uint8)
        binary_mask[valid] = (probs_raw[valid] >= thr).astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "nodata": NODATA_OUTPUT,
        "compress": "lzw",
    }
    with rasterio.open(output_path, "w", **mask_profile) as dst:
        dst.write(binary_mask, 1)

    if prob_output_path is not None:
        prob_output_path = Path(prob_output_path)
        prob_output_path.parent.mkdir(parents=True, exist_ok=True)
        prob_profile = dict(mask_profile)
        prob_profile.update({"dtype": "float32", "nodata": np.nan})
        with rasterio.open(prob_output_path, "w", **prob_profile) as dst:
            dst.write(probs, 1)

    total_px = int(height * width)
    valid_px = int(valid.sum())
    nodata_px = total_px - valid_px
    flood_px = int((binary_mask == 1).sum())
    nonflood_px = int((binary_mask == 0).sum())

    return {
        "input_path": str(image_path),
        "output_path": str(output_path),
        "prob_output_path": str(prob_output_path) if prob_output_path is not None else None,
        "sensor": sensor_key,
        "device": str(dev),
        "checkpoint": meta["checkpoint_path"],
        "checkpoint_epoch": meta["epoch"],
        "threshold": thr,
        "band_count": int(band_count),
        "height": int(height),
        "width": int(width),
        "crs": str(crs) if crs is not None else None,
        "transform": tuple(transform)[:6],
        "used_sliding_window": bool(height > tile_size or width > tile_size),
        "valid_pixels": valid_px,
        "nodata_pixels": nodata_px,
        "flood_pixels": flood_px,
        "nonflood_pixels": nonflood_px,
        "flood_pct_of_valid": round(100.0 * flood_px / max(valid_px, 1), 2),
        "nodata_pct": round(100.0 * nodata_px / max(total_px, 1), 2),
        "elapsed_sec": round(time.time() - t0, 3),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Predict a georeferenced binary flood mask from a satellite GeoTIFF.")
    p.add_argument("--input", "-i", required=True, help="Path to input GeoTIFF.")
    p.add_argument("--sensor", "-s", required=True, choices=["sentinel1", "sentinel2", "s1", "s2"])
    p.add_argument("--output", "-o", required=True, help="Path to output binary GeoTIFF mask.")
    p.add_argument("--prob-output", default=None, help="Optional path for float32 flood probability GeoTIFF.")
    p.add_argument("--checkpoint", "-c", default=None, help="Optional path to trained .pt checkpoint.")
    p.add_argument("--threshold", "-t", type=float, default=None, help="Probability threshold override.")
    p.add_argument("--tile-size", type=int, default=256, help="Sliding-window tile size.")
    p.add_argument("--overlap", type=int, default=32, help="Sliding-window overlap in pixels.")
    p.add_argument("--device", default=None, help="Force device ('cpu' or 'cuda').")
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    result = predict(
        image_path=args.input,
        sensor=args.sensor,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        threshold=args.threshold,
        tile_size=args.tile_size,
        overlap=args.overlap,
        device=args.device,
        prob_output_path=args.prob_output,
    )
    for k, v in result.items():
        print(f"{k}: {v}")
