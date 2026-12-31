#!/usr/bin/env python3
"""FloodMapper inference pipeline.

Reusable flood-extent prediction for Sentinel-1 (SAR) and Sentinel-2 (optical)
GeoTIFFs, using the U-Net checkpoints trained in Issue #124
(``Flood-Mapping/AKIB2005/models/``).  Nothing is retrained here: the
checkpoints are loaded read-only and their stored training statistics drive the
preprocessing.

Pipeline
--------
1. Read the GeoTIFF with rasterio and validate the band count for the sensor.
2. Build a validity mask from the raster NoData value, non-finite pixels and
   all-zero (never imaged) pixels -- the same rule the training data loader used.
3. Standardise each band with the per-channel ``mean``/``std`` stored inside the
   checkpoint, clip to ``[-clip_z, clip_z]`` and zero out invalid pixels.
4. Run the U-Net over 128 x 128 windows (edge-padded, so any raster size works),
   take ``sigmoid`` and threshold at the checkpoint threshold.
5. Write a single-band uint8 GeoTIFF that keeps the input CRS, transform, width
   and height.  1 = flood, 0 = non-flood, and (by default) 255 = NoData.

Usage
-----
    python predict.py --image tile.tif --sensor sentinel-2 --output pred.tif

    python predict.py --image tile.tif --sensor auto \
        --checkpoint my_s2.pt --save-probability --json

    python predict.py --image-dir data/samples/S2 --sensor sentinel-2 \
        --output-dir predictions --glob "*_image.tif"
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parents[2]

SENSOR_BANDS: dict[str, int] = {"sentinel-1": 2, "sentinel-2": 9}

SENSOR_ALIASES: dict[str, str] = {
    "sentinel-1": "sentinel-1",
    "sentinel1": "sentinel-1",
    "s1": "sentinel-1",
    "sar": "sentinel-1",
    "sentinel-2": "sentinel-2",
    "sentinel2": "sentinel-2",
    "s2": "sentinel-2",
    "optical": "sentinel-2",
}

DEFAULT_CHECKPOINTS: dict[str, Path] = {
    "sentinel-1": REPO_ROOT / "Flood-Mapping" / "AKIB2005" / "models" / "unet_sentinel1_best.pt",
    "sentinel-2": REPO_ROOT / "Flood-Mapping" / "AKIB2005" / "models" / "unet_sentinel2_best.pt",
}

#: Label codes used by STURM-Flood floodmaps (the mask the models were trained on).
FLOOD_LABEL = 1
VALID_LABELS = (0, 1, 2, 3, 4, 5)
NODATA_LABEL = 99

#: The encoder downsamples four times, so spatial sizes must be a multiple of 16.
SIZE_MULTIPLE = 16
DEFAULT_WINDOW = 128


# --------------------------------------------------------------------------- #
# Model definition (identical to the training notebook, Issue #124)
# --------------------------------------------------------------------------- #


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
    """4-level U-Net used for both sensors (only ``in_channels`` differs)."""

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


# --------------------------------------------------------------------------- #
# Errors and result types
# --------------------------------------------------------------------------- #


class SensorMismatchError(ValueError):
    """Raised when the input raster's band count does not match the sensor."""


@dataclass
class PredictionResult:
    """Everything produced by :func:`predict` for one raster."""

    mask: np.ndarray            # (H, W) uint8: 1 flood, 0 non-flood, nodata_value invalid
    probability: np.ndarray     # (H, W) float32: sigmoid flood probability
    valid: np.ndarray           # (H, W) bool: pixels that carry usable imagery
    profile: dict[str, Any]     # source raster profile (CRS, transform, size, ...)
    sensor: str
    threshold: float
    checkpoint: str
    nodata_value: int
    stats: dict[str, float]

    @property
    def valid_pixel_count(self) -> int:
        return int(self.valid.sum())

    @property
    def flood_pixel_count(self) -> int:
        return int((self.mask == 1).sum())

    @property
    def flood_fraction_of_valid(self) -> float:
        n = self.valid_pixel_count
        return float(self.flood_pixel_count / n) if n else 0.0


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #


def normalise_sensor(sensor: str) -> str:
    key = sensor.strip().lower().replace("_", "-").replace(" ", "")
    if key in SENSOR_ALIASES:
        return SENSOR_ALIASES[key]
    raise ValueError(
        f"Unknown sensor {sensor!r}. Use one of {sorted(SENSOR_BANDS)} or 'auto'."
    )


def resolve_sensor_from_bands(band_count: int) -> str:
    """Map a band count onto a sensor ('auto' mode)."""
    for sensor, bands in SENSOR_BANDS.items():
        if bands == band_count:
            return sensor
    raise SensorMismatchError(
        f"Cannot infer the sensor from {band_count} band(s): the trained models "
        f"expect {SENSOR_BANDS['sentinel-1']} bands (Sentinel-1 VV/VH) or "
        f"{SENSOR_BANDS['sentinel-2']} bands (Sentinel-2 B02-B12)."
    )


def validate_band_count(band_count: int, sensor: str) -> None:
    """Fail loudly when the raster does not carry the bands the model expects."""
    expected = SENSOR_BANDS[sensor]
    if band_count == expected:
        return
    other = "sentinel-2" if sensor == "sentinel-1" else "sentinel-1"
    hint = ""
    if band_count == SENSOR_BANDS[other]:
        hint = (
            f" The raster has {band_count} bands, which looks like {other}; "
            f"pass --sensor {other}."
        )
    raise SensorMismatchError(
        f"Band count mismatch for {sensor}: the checkpoint expects {expected} "
        f"band(s) ({'VV, VH' if expected == 2 else 'B02, B03, B04, B08, B8A, B11, B12, B05, B06, B07'}), "
        f"but the raster has {band_count}.{hint}"
    )


#: Loaded checkpoints, so batch runs rebuild the network only once per sensor.
_MODEL_CACHE: dict[tuple[str, str], tuple[FloodUNet, dict[str, Any]]] = {}


def load_model(
    sensor: str,
    checkpoint: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[FloodUNet, dict[str, Any]]:
    """Load a trained checkpoint and rebuild the matching U-Net."""
    sensor = normalise_sensor(sensor)
    ckpt_path = Path(checkpoint) if checkpoint is not None else DEFAULT_CHECKPOINTS[sensor]
    cache_key = (str(ckpt_path.resolve()) if ckpt_path.exists() else str(ckpt_path), str(device))
    if cache_key in _MODEL_CACHE:
        model, meta = _MODEL_CACHE[cache_key]
        return model, dict(meta)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. The trained weights ship in "
            f"Flood-Mapping/AKIB2005/models/ (Issue #124)."
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_sensor = ckpt.get("sensor")
    if ckpt_sensor and normalise_sensor(ckpt_sensor) != sensor:
        raise SensorMismatchError(
            f"Checkpoint {ckpt_path.name} was trained for {ckpt_sensor}, "
            f"not {sensor}."
        )

    model = FloodUNet(
        in_channels=int(ckpt["in_channels"]),
        base=int(ckpt["base_channels"]),
        dropout_enc=float(ckpt["dropout_enc"]),
        dropout_bot=float(ckpt["dropout_bot"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    meta = {
        "path": str(ckpt_path),
        "sensor": sensor,
        "in_channels": int(ckpt["in_channels"]),
        "mean": np.asarray(ckpt["mean"], dtype=np.float32),
        "std": np.asarray(ckpt["std"], dtype=np.float32),
        "clip_z": float(ckpt.get("clip_z", 10.0)),
        "threshold": float(ckpt.get("threshold", 0.5)),
        "epoch": ckpt.get("epoch"),
        "val_metrics": ckpt.get("val_metrics"),
    }
    if len(meta["mean"]) != meta["in_channels"] or len(meta["std"]) != meta["in_channels"]:
        raise ValueError(
            f"Checkpoint {ckpt_path.name} has inconsistent normalisation stats "
            f"(mean={len(meta['mean'])}, std={len(meta['std'])}, "
            f"in_channels={meta['in_channels']})."
        )
    _MODEL_CACHE[cache_key] = (model, dict(meta))
    return model, meta


# --------------------------------------------------------------------------- #
# Preprocessing (mirrors the training loader)
# --------------------------------------------------------------------------- #


def build_valid_mask(array: np.ndarray, nodata: float | None = None) -> np.ndarray:
    """Pixels the model may use.

    Training treated a pixel as invalid when any band was non-finite, when the
    pixel was NoData, or when every band was exactly zero (never imaged).  The
    same rule is applied here so inference matches training.
    """
    if array.ndim != 3:
        raise ValueError(f"Expected a (bands, height, width) array, got {array.shape}.")

    finite = np.all(np.isfinite(array), axis=0)
    nonzero = np.any(array != 0.0, axis=0)

    valid = finite & nonzero
    if nodata is not None and np.isfinite(nodata):
        # A pixel is NoData when every band equals the raster's declared NoData value.
        not_nodata = np.any(array != nodata, axis=0)
        valid &= not_nodata
    return valid


def standardize(
    array: np.ndarray,
    valid: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    clip_z: float = 10.0,
) -> np.ndarray:
    """Per-band standardisation with the training statistics, then masking."""
    x = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    mean_v = mean.reshape(-1, 1, 1).astype(np.float32)
    std_v = np.maximum(std.reshape(-1, 1, 1), 1e-6).astype(np.float32)
    x = (x - mean_v) / std_v
    np.clip(x, -clip_z, clip_z, out=x)
    x *= valid[None, :, :]
    return x


def _pad_to_multiple(array: np.ndarray, multiple: int = SIZE_MULTIPLE) -> tuple[np.ndarray, int, int]:
    """Edge-pad the last two axes so both are multiples of ``multiple``."""
    _, h, w = array.shape
    pad_h = (-h) % multiple
    pad_w = (-w) % multiple
    if pad_h or pad_w:
        array = np.pad(array, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    return array, pad_h, pad_w


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #


@torch.no_grad()
def predict_probabilities(
    tensor: torch.Tensor,
    model: FloodUNet,
    window: int = DEFAULT_WINDOW,
    batch_size: int = 8,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Run the U-Net over ``window``-sized tiles and return a (H, W) probability map.

    The input is padded to a multiple of ``window`` with edge padding and the
    padding is cropped away afterwards, so rasters of any size are accepted.
    """
    x, pad_h, pad_w = _pad_to_multiple(tensor.numpy(), multiple=window)
    padded = torch.from_numpy(x)

    _, h, w = padded.shape
    rows = range(0, h, window)
    cols = range(0, w, window)
    coords = [(r, c) for r in rows for c in cols]

    prob = np.zeros((h, w), dtype=np.float32)
    for start in range(0, len(coords), batch_size):
        chunk = coords[start:start + batch_size]
        batch = torch.stack(
            [padded[:, r:r + window, c:c + window] for r, c in chunk]
        ).to(device)
        logits = model(batch)
        probs = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
        for (r, c), p in zip(chunk, probs):
            prob[r:r + window, c:c + window] = p

    if pad_h or pad_w:
        prob = prob[: prob.shape[0] - pad_h, : prob.shape[1] - pad_w]
    return prob


def predict(
    image_path: str | Path,
    sensor: str = "auto",
    checkpoint: str | Path | None = None,
    threshold: float | None = None,
    window: int = DEFAULT_WINDOW,
    device: str = "cpu",
    nodata_value: int = 255,
    strict_binary: bool = False,
) -> PredictionResult:
    """Predict a binary flood mask for one GeoTIFF.

    Parameters
    ----------
    image_path:
        Input GeoTIFF. 2 bands -> Sentinel-1 (VV, VH); 9 bands -> Sentinel-2.
    sensor:
        ``"sentinel-1"``, ``"sentinel-2"`` or ``"auto"`` (infer from band count).
    checkpoint:
        Override the checkpoint path; defaults to the Issue #124 weights.
    threshold:
        Override the checkpoint threshold (default: the stored value, 0.5).
    window:
        Inference window size in pixels (multiple of 16, default 128).
    nodata_value:
        Value written for invalid pixels (default 255).
    strict_binary:
        Write only 0/1 and force invalid pixels to 0 instead of NoData.
    """
    image_path = Path(image_path)
    if window % SIZE_MULTIPLE:
        raise ValueError(f"window must be a multiple of {SIZE_MULTIPLE}, got {window}.")

    with rasterio.open(image_path) as src:
        band_count = src.count
        if sensor == "auto":
            sensor = resolve_sensor_from_bands(band_count)
        else:
            sensor = normalise_sensor(sensor)
            validate_band_count(band_count, sensor)

        array = src.read().astype(np.float32)
        profile = src.profile.copy()
        src_nodata = src.nodata
        crs = src.crs
        transform = src.transform
        width, height = src.width, src.height

    model, meta = load_model(sensor, checkpoint, device=device)
    validate_band_count(array.shape[0], sensor)

    if threshold is None:
        threshold = meta["threshold"]

    valid = build_valid_mask(array, src_nodata)
    x = standardize(array, valid, meta["mean"], meta["std"], clip_z=meta["clip_z"])

    probability = predict_probabilities(
        torch.from_numpy(x), model, window=window, device=device
    )

    mask = (probability >= threshold).astype(np.uint8)
    mask[~valid] = 0 if strict_binary else nodata_value

    # The profile written back must keep the source georeferencing untouched.
    profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=None if strict_binary else nodata_value,
        compress="LZW",
        crs=crs,
        transform=transform,
        width=width,
        height=height,
    )

    return PredictionResult(
        mask=mask,
        probability=probability,
        valid=valid,
        profile=profile,
        sensor=sensor,
        threshold=float(threshold),
        checkpoint=meta["path"],
        nodata_value=nodata_value,
        stats={
            "pixels": float(mask.size),
            "valid_pixels": float(valid.sum()),
            "flood_pixels": float((mask == 1).sum()),
            "flood_fraction_of_valid": float(
                (mask == 1).sum() / max(int(valid.sum()), 1)
            ),
            "mean_probability_on_valid": float(
                probability[valid].mean() if valid.any() else 0.0
            ),
        },
    )


def save_mask(result: PredictionResult, output_path: str | Path) -> Path:
    """Write the binary mask as a GeoTIFF with the source CRS/transform/size."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **result.profile) as dst:
        dst.write(result.mask, 1)
    return output_path


def save_probability(result: PredictionResult, output_path: str | Path) -> Path:
    """Write the float32 flood-probability raster with the same georeferencing."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = result.profile.copy()
    profile.update(count=1, dtype="float32", nodata=None)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(result.probability.astype(np.float32), 1)
    return output_path


def score_against_truth(result: PredictionResult, mask_path: str | Path) -> dict[str, float]:
    """Compare a prediction with a STURM-Flood reference mask (optional helper).

    Flood = label 1; labels 0 and 2-5 are non-flood; label 99 (and any label
    outside 0-5) is ignored, matching the training target definition.
    """
    with rasterio.open(mask_path) as src:
        truth = src.read(1)
    if truth.shape != result.mask.shape:
        raise ValueError(
            f"Reference mask shape {truth.shape} does not match prediction "
            f"{result.mask.shape}."
        )
    keep = np.isin(truth, VALID_LABELS) & result.valid
    pred = result.mask == 1
    ref = truth == FLOOD_LABEL

    tp = int(np.sum(pred & ref & keep))
    fp = int(np.sum(pred & ~ref & keep))
    fn = int(np.sum(~pred & ref & keep))
    tn = int(np.sum(~pred & ~ref & keep))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "iou": iou, "accuracy": accuracy,
        "evaluated_pixels": int(keep.sum()),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _iter_inputs(args: argparse.Namespace) -> list[Path]:
    if args.image:
        return [Path(p) for p in args.image]
    directory = Path(args.image_dir)
    return sorted(directory.glob(args.glob))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predict flood extent from Sentinel-1/2 GeoTIFFs with the "
                    "Issue #124 U-Net checkpoints.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", nargs="+", help="One or more input GeoTIFFs.")
    source.add_argument("--image-dir", help="Directory of input GeoTIFFs.")
    parser.add_argument("--glob", default="*.tif", help="Glob used with --image-dir.")
    parser.add_argument("--sensor", default="auto",
                        choices=["auto", "sentinel-1", "sentinel-2", "s1", "s2"])
    parser.add_argument("--checkpoint", default=None, help="Override the checkpoint path.")
    parser.add_argument("--output", default=None, help="Output mask (single image).")
    parser.add_argument("--output-dir", default="predictions",
                        help="Output directory for --image-dir or multiple --image.")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--nodata-value", type=int, default=255)
    parser.add_argument("--strict-binary", action="store_true",
                        help="Write 0/1 only; invalid pixels become 0.")
    parser.add_argument("--save-probability", action="store_true")
    parser.add_argument("--truth", default=None,
                        help="Reference mask for the single-image mode (optional).")
    parser.add_argument("--truth-dir", default=None,
                        help="Directory of reference masks matching --image-dir "
                             "(aggregate metrics are printed at the end).")
    parser.add_argument("--json", action="store_true", help="Print a JSON summary.")
    args = parser.parse_args(argv)

    inputs = _iter_inputs(args)
    if not inputs:
        print("No input rasters matched.", file=sys.stderr)
        return 2

    single = args.output is not None and len(inputs) == 1
    if args.output and not single:
        print("--output is only valid with a single input; use --output-dir.",
              file=sys.stderr)
        return 2

    summaries = []
    totals = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "evaluated_pixels": 0}
    for path in inputs:
        result = predict(
            path,
            sensor=args.sensor,
            checkpoint=args.checkpoint,
            threshold=args.threshold,
            window=args.window,
            device=args.device,
            nodata_value=args.nodata_value,
            strict_binary=args.strict_binary,
        )
        out_path = Path(args.output) if single else Path(args.output_dir) / f"{path.stem}_floodmask.tif"
        save_mask(result, out_path)

        summary: dict[str, Any] = {
            "input": str(path),
            "output": str(out_path),
            "sensor": result.sensor,
            "checkpoint": result.checkpoint,
            "threshold": result.threshold,
            **{k: round(v, 6) for k, v in result.stats.items()},
        }
        if args.save_probability:
            prob_path = out_path.with_name(out_path.stem + "_probability.tif")
            save_probability(result, prob_path)
            summary["probability_output"] = str(prob_path)
        if args.truth and single:
            summary["metrics"] = {
                k: round(v, 6) for k, v in score_against_truth(result, args.truth).items()
            }
        if args.truth_dir:
            ref = Path(args.truth_dir) / path.name.replace("_image.tif", "_mask.tif")
            if ref.is_file():
                metrics = score_against_truth(result, ref)
                summary["metrics"] = {k: round(v, 6) for k, v in metrics.items()}
                for key in totals:
                    totals[key] += int(metrics[key])
        summaries.append(summary)

        if not args.json:
            print(f"{path.name} -> {out_path}")
            print(f"  sensor={result.sensor} threshold={result.threshold} "
                  f"valid={int(result.stats['valid_pixels'])} "
                  f"flood={int(result.stats['flood_pixels'])} "
                  f"({100 * result.stats['flood_fraction_of_valid']:.1f}% of valid)")
            if "metrics" in summary:
                m = summary["metrics"]
                print(f"  IoU={m['iou']:.3f} F1={m['f1']:.3f} "
                      f"precision={m['precision']:.3f} recall={m['recall']:.3f}")

    if args.truth_dir and totals["evaluated_pixels"]:
        tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
        accuracy = (tp + totals["tn"]) / totals["evaluated_pixels"]
        aggregate = {
            "images": len(inputs), "tp": tp, "fp": fp, "fn": fn, "tn": totals["tn"],
            "precision": round(precision, 6), "recall": round(recall, 6),
            "f1": round(f1, 6), "iou": round(iou, 6), "accuracy": round(accuracy, 6),
        }
        if args.json:
            print(json.dumps({"images": summaries, "aggregate": aggregate}, indent=2))
            return 0
        print(f"\nAggregate over {len(inputs)} images: IoU={iou:.3f} F1={f1:.3f} "
              f"precision={precision:.3f} recall={recall:.3f} accuracy={accuracy:.3f}")

    if args.json:
        print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
