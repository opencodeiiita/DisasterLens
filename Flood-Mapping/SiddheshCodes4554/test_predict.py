from pathlib import Path
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
import torch
from predict import predict, read_input, starts

ROOT = Path(__file__).resolve().parents[1] / "PRAVIN-952006" / "models"
torch.set_num_threads(2)


def raster(path, a, nodata=None):
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[1],
                       width=a.shape[2], count=a.shape[0], dtype="float32",
                       crs="EPSG:32631", transform=from_origin(400000, 5100000, 10, 10),
                       nodata=nodata) as dst:
        dst.write(a)


@pytest.mark.parametrize("sensor,bands", [("Sentinel1", 2), ("Sentinel2", 9)])
def test_dimensions_and_invalid_pixels(tmp_path, sensor, bands):
    image = tmp_path / "in.tif"
    output = tmp_path / "out.tif"
    raw = np.full((bands, 137, 159), 0.5, np.float32)
    raw[:, 0, 0] = -9999
    raw[0, 0, 1] = np.nan
    raw[0, 0, 2] = np.inf
    raw[:, 0, 3] = 0
    raster(image, raw, -9999)
    mask = predict(image, sensor, ROOT / f"unet_{sensor.lower()}_best.pt", output)
    assert np.all(mask[0, :4] == 255)
    assert np.all(np.isin(mask[1:], [0, 1]))
    with rasterio.open(image) as src, rasterio.open(output) as dst:
        assert (dst.crs, dst.transform, dst.shape) == (src.crs, src.transform, src.shape)
        assert dst.nodata == 255 and dst.count == 1 and dst.dtypes == ("uint8",)
        assert np.array_equal(dst.read(1), mask)


def test_reject_band_mismatch(tmp_path):
    image = tmp_path / "in.tif"
    raster(image, np.ones((2, 10, 11), np.float32))
    with pytest.raises(ValueError, match="requires 9 bands"):
        predict(image, "Sentinel2", "unused", tmp_path / "out.tif")


def test_zero_per_band_sar(tmp_path):
    image = tmp_path / "in.tif"
    a = np.ones((2, 8, 8), np.float32)
    a[:, 0, 0] = 0
    a[0, 0, 1] = 0
    raster(image, a, 0)
    _, valid, _ = read_input(image, "Sentinel1")
    assert not valid[0, 0] and valid[0, 1]


def test_all_invalid(tmp_path):
    image = tmp_path / "in.tif"
    raster(image, np.zeros((2, 7, 9), np.float32), 0)
    result = predict(image, "Sentinel1", ROOT / "unet_sentinel1_best.pt", tmp_path / "out.tif")
    assert (result == 255).all()


def test_windows():
    assert starts(321, 128, 96) == [0, 96, 192, 193]
    assert starts(7, 128, 96) == [0]
