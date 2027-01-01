"""Flood inference for the PRAVIN-952006 issue #124 checkpoints.

Architecture adapted from the repository's training notebook; this module is
inference-only. No retraining, no normalization on the prediction input.
"""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import MaskFlags
import torch
from torch import nn
from torch.nn import functional as F

EXPECTED = {"Sentinel1": (2, 5), "Sentinel2": (9, 12)}
NODATA = 255

class ResidualConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.bn1(self.conv1(x))))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class FloodUNet(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 24, dropout: float = 0.15):
        super().__init__()
        b = base_channels
        self.enc1 = ResidualConvBlock(in_channels, b)
        self.enc2 = ResidualConvBlock(b, b * 2)
        self.enc3 = ResidualConvBlock(b * 2, b * 4, dropout=dropout * 0.5)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ResidualConvBlock(b * 4, b * 8, dilation=2, dropout=dropout)

        self.up3 = nn.Conv2d(b * 8, b * 4, kernel_size=1)
        self.dec3 = ResidualConvBlock(b * 8, b * 4, dropout=dropout * 0.5)
        self.up2 = nn.Conv2d(b * 4, b * 2, kernel_size=1)
        self.dec2 = ResidualConvBlock(b * 4, b * 2)
        self.up1 = nn.Conv2d(b * 2, b, kernel_size=1)
        self.dec1 = ResidualConvBlock(b * 2, b)
        self.head = nn.Conv2d(b, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bn = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(F.interpolate(bn, size=e3.shape[2:], mode="bilinear", align_corners=False)), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)), e1], dim=1))
        return self.head(d1).squeeze(1)

def features(raw, sensor):
    """Exact engineered channels used during training; raw is float32."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if sensor == "Sentinel1":
            vv, vh = raw
            return np.stack((vv, vh, vv-vh,
                np.clip(vv/(np.abs(vh)+1e-6), -20, 20),
                np.sqrt(vv*vv+vh*vh)))
        green, red, nir, swir = raw[1], raw[2], raw[6], raw[7]
        def index(a, b):
            return (a-b)/(np.abs(a)+np.abs(b)+1e-6)
        return np.concatenate((raw, np.stack((index(green, nir),
            index(green, swir), index(nir, red)))))


def normalize(raw, valid, sensor, stats):
    """Return normalized channels and final validity (invalid features masked)."""
    engineered = features(np.where(valid[None], raw, 0).astype(np.float32), sensor)
    valid = valid & np.all(np.isfinite(engineered), axis=0)
    arrays = {k: np.asarray(stats[k], dtype=np.float32)[:, None, None]
              for k in ("p01", "p99", "mean", "std")}
    if any(a.shape[0] != engineered.shape[0] or not np.isfinite(a).all()
           for a in arrays.values()):
        raise ValueError("Invalid checkpoint normalization statistics")
    if np.any(arrays["std"] <= 0) or np.any(arrays["p01"] > arrays["p99"]):
        raise ValueError("Invalid checkpoint normalization scale or bounds")
    x = (np.clip(np.where(valid[None], engineered, 0),
                 arrays["p01"], arrays["p99"]) - arrays["mean"]) / arrays["std"]
    return np.where(valid[None], x, 0).astype(np.float32), valid


def read_input(path, sensor):
    with rasterio.open(path) as src:
        if src.count != EXPECTED[sensor][0]:
            raise ValueError(f"{sensor} requires {EXPECTED[sensor][0]} bands, got {src.count}")
        raw = src.read().astype(np.float32)
        masks = src.read_masks() > 0
        # The SAR product uses 0 as its nodata sentinel; a zero in one
        # channel can be valid. Honor explicit masks, and treat all-zero
        # pixels as missing when masks derive only from nodata=0.
        nodata_only = src.nodata == 0 and all(
            set(flags) == {MaskFlags.nodata} for flags in src.mask_flag_enums)
        valid = (masks.any(axis=0) if nodata_only else masks.all(axis=0))
        valid &= np.isfinite(raw).all(axis=0)
        valid &= np.any(raw != 0, axis=0)
        meta = dict(width=src.width, height=src.height, crs=src.crs,
                    transform=src.transform)
    return raw, valid, meta


def load_model(checkpoint, sensor):
    """Use tensor-only deserialization and verify checkpoint identity."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ckpt["sensor"] != sensor or ckpt["in_channels"] != EXPECTED[sensor][1]:
        raise ValueError("Checkpoint does not match selected sensor")
    model = FloodUNet(ckpt["in_channels"], ckpt["base_channels"], ckpt["dropout"])
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    threshold = float(ckpt["best_threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid checkpoint threshold")
    return model.eval(), ckpt["norm_stats"], threshold


def starts(length, tile, stride):
    """Include the final window even when the dimension is not stride-aligned."""
    final = max(0, length - tile)
    positions = list(range(0, final + 1, stride))
    if positions[-1] != final:
        positions.append(final)
    return positions


@torch.inference_mode()
def probability(model, x, tile=128, overlap=32):
    """Overlapping tiled inference with the training notebook's four flips."""
    if tile < 8 or tile % 8 or not 0 <= overlap < tile:
        raise ValueError("tile must be a positive multiple of 8; 0 <= overlap < tile")
    height, width = x.shape[1:]
    total = np.zeros((height, width), np.float32)
    mass = np.zeros_like(total)
    taper = np.maximum(np.hanning(tile).astype(np.float32), 0.05)
    weight = taper[:, None] * taper[None, :]
    for row in starts(height, tile, tile-overlap):
        for col in starts(width, tile, tile-overlap):
            patch = x[:, row:row+tile, col:col+tile]
            h, w = patch.shape[1:]
            data = torch.from_numpy(np.pad(patch,
                ((0, 0), (0, tile-h), (0, tile-w)), mode="edge"))[None]
            pred = torch.sigmoid(model(data))
            for dims in ((3,), (2,), (2, 3)):
                # model removes the channel dimension, hence flip axes - 1
                pred = pred + torch.flip(torch.sigmoid(model(torch.flip(data, dims))),
                                          tuple(d-1 for d in dims))
            result = (pred[0, :h, :w] / 4).numpy()
            total[row:row+h, col:col+w] += result * weight[:h, :w]
            mass[row:row+h, col:col+w] += weight[:h, :w]
    return total/mass


def predict(image, sensor, checkpoint, output, *, tile=128, overlap=32):
    """Save georeferenced uint8 mask (0 dry, 1 flood, 255 invalid)."""
    if sensor not in EXPECTED:
        raise ValueError(f"Choose one of {tuple(EXPECTED)}")
    if Path(image).resolve() == Path(output).resolve():
        raise ValueError("Output must not overwrite input")
    if Path(checkpoint).resolve() == Path(output).resolve():
        raise ValueError("Output must not overwrite checkpoint")
    if tile < 8 or tile % 8 or not 0 <= overlap < tile:
        raise ValueError("tile must be a positive multiple of 8; 0 <= overlap < tile")
    raw, valid, meta = read_input(image, sensor)
    model, stats, threshold = load_model(checkpoint, sensor)
    x, valid = normalize(raw, valid, sensor, stats)
    result = np.full(valid.shape, NODATA, dtype=np.uint8)
    if valid.any():
        prob = probability(model, x, tile, overlap)
        if not np.isfinite(prob[valid]).all():
            raise RuntimeError("Non-finite model output")
        result[valid] = (prob[valid] >= threshold).astype(np.uint8)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", driver="GTiff", count=1, dtype="uint8",
                       nodata=NODATA, compress="deflate", **meta) as dst:
        dst.write(result, 1)
        dst.set_band_description(1, "Flood (1), non-flood (0), NoData (255)")
        dst.update_tags(sensor=sensor, threshold=str(threshold))
    return result
