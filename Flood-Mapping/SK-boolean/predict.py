"""Flood mask prediction for Sentinel-1 and Sentinel-2 GeoTIFFs (DisasterLens #144).

No training happens here. Checkpoints and architectures belong to their authors:
s4meer-dev and AKIB2005 (see Flood-Mapping/<name>/).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F

BANDS = {"s1": 2, "s2": 9}
ALIASES = {"s1": "s1", "sentinel1": "s1", "sentinel-1": "s1",
           "s2": "s2", "sentinel2": "s2", "sentinel-2": "s2"}
TILE = 128        # patch size used in training
CLIP_Z = 10.0     # clipping used in training
NODATA_OUT = 255


def _find_flood_mapping() -> Path:
    here = Path(__file__).resolve().parent
    for p in (here, *here.parents, Path.cwd(), *Path.cwd().parents):
        if (p / "s4meer-dev" / "models").is_dir():
            return p
    raise FileNotFoundError("Run this from inside the repository's Flood-Mapping folder.")


def _double_conv(i, o, dropout=0.0):
    layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
              nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
    if dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    return nn.Sequential(*layers)


class DoubleConv(nn.Module):
    def __init__(self, i, o, dropout=0.0):
        super().__init__()
        self.block = _double_conv(i, o, dropout)

    def forward(self, x):
        return self.block(x)


class UpS4meer(nn.Module):
    """Upsample, 1x1 conv, concatenate, double conv."""
    def __init__(self, i, o, dropout=0.0):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                nn.Conv2d(i, o, 1, bias=False))
        self.conv = DoubleConv(o * 2, o, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UpAkib(nn.Module):
    def __init__(self, i, o, dropout=0.0):
        super().__init__()
        self.proj = nn.Conv2d(i, o, 1, bias=False)
        self.conv = DoubleConv(o * 2, o, dropout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, self.proj(x)], dim=1))


class UNet(nn.Module):
    """4-level U-Net. Layer names follow each author so the weights load strictly."""
    def __init__(self, author, in_ch, base):
        super().__init__()
        self.author = author
        c = base
        self.enc1 = DoubleConv(in_ch, c)
        self.enc2 = DoubleConv(c, c * 2)
        self.enc3 = DoubleConv(c * 2, c * 4)
        # Dropout layers carry no weights and are inactive in eval mode, but a
        # non-zero value keeps the module indices identical to training.
        self.enc4 = DoubleConv(c * 4, c * 8, 0.1)
        self.pool = nn.MaxPool2d(2)
        up = UpS4meer if author == "s4meer-dev" else UpAkib
        blocks = [up(c * 16, c * 8, 0.1), up(c * 8, c * 4), up(c * 4, c * 2), up(c * 2, c)]
        if author == "s4meer-dev":
            self.bottleneck = DoubleConv(c * 8, c * 16, 0.1)
            self.dec4, self.dec3, self.dec2, self.dec1 = blocks
        else:
            self.bot = DoubleConv(c * 8, c * 16, 0.1)
            self.up4, self.up3, self.up2, self.up1 = blocks
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        s4 = self.author == "s4meer-dev"
        d = (self.bottleneck if s4 else self.bot)(self.pool(e4))
        ups = ("dec4", "dec3", "dec2", "dec1") if s4 else ("up4", "up3", "up2", "up1")
        for name, skip in zip(ups, (e4, e3, e2, e1)):
            d = getattr(self, name)(d, skip)
        return self.head(d)


_CACHE: dict = {}


def load_model(sensor: str, author: str = "s4meer-dev", device: str = "cpu"):
    """Return (model, mean, std) for sensor 's1' or 's2'."""
    if author not in ("s4meer-dev", "AKIB2005"):
        raise ValueError("author must be 's4meer-dev' or 'AKIB2005'")
    key = (sensor, author, device)
    if key not in _CACHE:
        number = sensor[-1]
        path = _find_flood_mapping() / author / "models" / f"unet_sentinel{number}_best.pt"
        # weights_only=False is needed for the stored NumPy stats. It can run code,
        # so only load checkpoints you trust (these come from this repository).
        ck = torch.load(path, map_location="cpu", weights_only=False)
        s4 = author == "s4meer-dev"
        model = UNet(author, int(ck["in_channels"]), int(ck["base_channels"]))
        model.load_state_dict(ck["model_state_dict"])
        mean = np.asarray(ck["channel_mean" if s4 else "mean"], np.float32)
        std = np.asarray(ck["channel_std" if s4 else "std"], np.float32)
        _CACHE[key] = (model.to(device).eval(), mean, std)
    return _CACHE[key]


def valid_pixels(img: np.ndarray, nodata=None) -> np.ndarray:
    """True where the pixel is usable. img has shape (bands, height, width)."""
    valid = np.isfinite(img).all(axis=0) & ~(img == 0).all(axis=0)
    # A declared NoData of 0 is covered by the all-zero rule: a single zero band is real data.
    if nodata is not None and np.isfinite(nodata) and nodata != 0:
        valid &= ~(img == nodata).any(axis=0)
    return valid


def preprocess(img, valid, mean, std):
    """Same order as training: fill, standardise, clip, zero the invalid pixels."""
    x = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    x = (x - mean[:, None, None]) / np.maximum(std, 1e-6)[:, None, None]
    x = np.clip(x, -CLIP_Z, CLIP_Z).astype(np.float32)
    x[:, ~valid] = 0.0
    return x


def _starts(length, stride):
    if length <= TILE:
        return [0]
    return sorted(set(range(0, length - TILE, stride)) | {length - TILE})


@torch.no_grad()
def infer(x: np.ndarray, model, overlap: int = 32, device: str = "cpu") -> np.ndarray:
    """Probability map for any image size, blending overlapping 128x128 windows."""
    if not 0 <= overlap < TILE:
        raise ValueError(f"overlap must be between 0 and {TILE - 1}")
    _, h, w = x.shape
    x = np.pad(x, ((0, 0), (0, max(TILE - h, 0)), (0, max(TILE - w, 0))))
    ramp = np.hanning(TILE + 2)[1:-1].astype(np.float32)   # never zero
    weight = np.outer(ramp, ramp)
    total = np.zeros(x.shape[1:], np.float32)
    norm = np.zeros(x.shape[1:], np.float32)
    for r in _starts(h, TILE - overlap):
        for c in _starts(w, TILE - overlap):
            patch = torch.from_numpy(x[:, r:r + TILE, c:c + TILE].copy())[None].to(device)
            prob = torch.sigmoid(model(patch))[0, 0].cpu().numpy()
            total[r:r + TILE, c:c + TILE] += prob * weight
            norm[r:r + TILE, c:c + TILE] += weight
    return (total / norm)[:h, :w]


def predict(image_path, sensor, output_path=None, *, author="s4meer-dev",
            threshold=0.5, overlap=32, device="cpu"):
    """Predict a flood mask (1 = flood, 0 = non-flood, 255 = NoData).

    Returns (mask, probability, valid). If output_path is given, the mask is saved
    as a GeoTIFF with the input's CRS, transform and size.
    """
    key = ALIASES.get(str(sensor).lower())
    if key is None:
        raise ValueError(f"Unknown sensor {sensor!r}; use 's1' or 's2'.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")

    with rasterio.open(image_path) as src:
        if src.count != BANDS[key]:
            raise ValueError(f"{key} needs {BANDS[key]} bands, but {image_path} has {src.count}.")
        img = src.read().astype(np.float32)
        nodata, crs, transform = src.nodata, src.crs, src.transform
    if crs is None:
        warnings.warn("Input has no CRS, so the mask will not be georeferenced.")

    model, mean, std = load_model(key, author, device)
    valid = valid_pixels(img, nodata)

    if valid.any():
        z = np.abs((img[:, valid] - mean[:, None]) / std[:, None])
        if (np.median(z, axis=1) > 5).any():
            warnings.warn("Input values are far from the training data. "
                          "Check units, scaling and band order.")

    prob = infer(preprocess(img, valid, mean, std), model, overlap, device)
    mask = (prob >= threshold).astype(np.uint8)
    mask[~valid] = NODATA_OUT

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", driver="GTiff", height=mask.shape[0],
                           width=mask.shape[1], count=1, dtype="uint8", crs=crs,
                           transform=transform, nodata=NODATA_OUT, compress="deflate") as dst:
            dst.write(mask, 1)
    return mask, prob, valid
