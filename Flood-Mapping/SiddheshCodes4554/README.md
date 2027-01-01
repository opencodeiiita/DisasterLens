# Flood prediction pipeline (Task #144)

Reusable inference for Sentinel-1 (2 bands, VV/VH) and Sentinel-2 (9 optical bands in the dataset order). This uses the repository's existing trained models from PRAVIN-952006's issue #124 submission, not newly trained models. All new files live in this contributor workspace.

## Reproduce

From `Flood-Mapping/SiddheshCodes4554`, create a Python environment and install `requirements.txt` (CPU PyTorch is sufficient). The sibling `../PRAVIN-952006/models/` directory must contain the two original U-Net checkpoints. Run `flood_prediction_pipeline.ipynb` top-to-bottom; the notebook retrieves exactly four image/reference pairs from the [documented dataset mirror](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping) and caches them in `../data/` (do not commit these inputs), checks checkpoint hashes, runs both sensors, and regenerates all masks and the JSON summary. The [original dataset](https://zenodo.org/records/12748983) is STURM-Flood. The selected held-out tile paths in `cases.json` come from the first test tile of each of the first two test events per sensor in the original training split (not selected by prediction quality).

For a different raster:

```python
from predict import predict
predict("new_sar.tif", "Sentinel1",
        "../PRAVIN-952006/models/unet_sentinel1_best.pt",
        "predictions/new_sar_mask.tif")
```

Use Sentinel2 and the Sentinel-2 checkpoint for 9-band imagery. Inputs must use the same band order and radiometric units as the training dataset; metadata checks alone cannot establish that. The model is CPU-only here. The sliding-window predictor handles arbitrary raster sizes, but stores the normalized array and score accumulators in RAM, so use reasonably sized inputs. Run `python -m pytest -q test_predict.py` for regression tests.

## Implementation

- Architecture reused from [original training notebook](../PRAVIN-952006/unet_flood_segmentation.ipynb); original checkpoints load with strict parameter matching and tensor-only deserialization.
- Exact training features: 5 SAR channels including difference, clipped ratio and magnitude; 12 optical channels including NDWI, MNDWI and NDVI. Freeze per-channel 1st/99th percentile clipping and z-score values from the checkpoint. No fitting on prediction inputs.
- Preserve valid single-channel SAR zeros where metadata sets zero as a sentinel, invalidate all-zero pixels, declared masks, nonzero nodata, NaN/Inf and non-finite derived features; normalized invalid pixels are set to zero and excluded from the returned mask.
- Four-way flip test-time augmentation matches the original training validation procedure; use each checkpoint's saved threshold (0.575 S1, 0.625 S2). Edge-pad small tiles, use overlapping 128-pixel windows with strictly positive tapered weights; crop back to the original raster size.
- Write a compressed single-band uint8 GeoTIFF: 0 non-flood, 1 flood, 255 NoData, preserving the exact spatial transform, CRS and dimensions. No input or checkpoint overwrite.

## Observations (actual held-out demonstration)

| Sensor / event | True flood px | Predicted flood px | IoU |
| --- | ---: | ---: | ---: |
| Sentinel-1 EMSR265 | 0 | 0 | undefined |
| Sentinel-1 EMSR268 | 445 | 4551 | 0.032231 |
| Sentinel-2 EMSR416 | 323 | 0 | 0 |
| Sentinel-2 EMSR419 | 169 | 6319 | 0.026745 |

All 4 rasters reopened and passed CRS, transform, shape, dtype, NoData and binary-value assertions. All four inputs have 16,384 valid labeled pixels; label 1 is flood and 99 ignored. The model misses one flood scene and overpredicts two others; the dry tile is correctly dry. These are illustrative tiles, not an estimate of population-wide performance. No thresholds were tuned on these results. Model calibration/generalization remains a limitation; these experimental masks are not suitable as sole evidence for emergency response.

Verification: 6 pytest tests passed (both sensors, invalid values, odd dimensions, band mismatch, all-NoData, single-band zeros and window boundaries). Direct training-source normalization agreed on valid pixels for the four actual tiles; direct four-flip model parity passed both sensors. All four notebook cells ran in a single IPython session with captured outputs; the sandbox blocks Jupyter socket setup, so a standard kernel execution was not independently verified. Python 3.12.16; torch 2.10.0+cpu, numpy 2.6.0, rasterio 1.5.2.

AI assistance: ChatGPT assisted in implementation, testing and report drafting. Results are actual model inference with publicly available checkpoints and source imagery. No model weights or dataset images are added.
