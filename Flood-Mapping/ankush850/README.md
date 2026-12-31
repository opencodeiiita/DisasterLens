# FloodMapper — Flood Prediction Pipeline (`ankush850`)

**Contributor:** [@ankush850](https://github.com/ankush850)  
**Issue:** `#8` (`#144` — *Build the Flood Prediction Pipeline*)

A self-contained, reusable GeoTIFF inference pipeline for both **Sentinel-1 (SAR, 2 bands)** and **Sentinel-2 (optical, 9 bands)** built on top of the already-trained `FloodUNet` checkpoints from [`Flood-Mapping/s4meer-dev/models/`](../s4meer-dev/models/) (no retraining performed).

---

## Approach

### Checkpoints Reused (Zero Retraining)
| Sensor | Checkpoint | Input Bands | Base Channels | Best Epoch | Best Val IoU | Best Val F1 | Size |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | [`../s4meer-dev/models/unet_sentinel1_best.pt`](../s4meer-dev/models/unet_sentinel1_best.pt) | 2 | 32 | 10 | 0.4894 | 0.6572 | 27.68 MB |
| **Sentinel-2 (Optical)** | [`../s4meer-dev/models/unet_sentinel2_best.pt`](../s4meer-dev/models/unet_sentinel2_best.pt) | 9 | 32 | 12 | 0.5826 | 0.7362 | 27.69 MB |

Checkpoints are loaded directly from `../s4meer-dev/models/` (credited to [@s4meer-dev](https://github.com/s4meer-dev)) rather than duplicated in this directory.

### Preprocessing & NoData Handling
Every step mirrors `s4meer-dev`'s training pipeline (`max |prob_diff| = 0.00e+00` verified against the original inference routine):

1. **Band-count & input validation:** Accepts `'Sentinel1'` / `'S1'` (2 bands) or `'Sentinel2'` / `'S2'` (9 bands), case-insensitive. Raises descriptive `ValueError` on band-count mismatches, unknown sensors, or invalid thresholds / `nodata_value` / window parameters, and `FileNotFoundError` for missing files.
2. **Dtype normalization:** Casts input GeoTIFF arrays to `float32` `(C, H, W)` — important because STURM-Flood Sentinel-2 tiles are stored on disk as `float64`.
3. **NoData & invalid pixel masking:**
   - Always marks non-finite values (`NaN`, `+Inf`, `-Inf`) and all-zero sensor pixels invalid (matching training).
   - Also excludes explicit non-zero GeoTIFF `nodata` sentinels (e.g., `-9999.0`, `65535`) per band.
   - Carefully handles Sentinel-1 GeoTIFFs whose metadata sets `nodata=0.0`: single-band zeros remain valid unless *all* bands equal `0.0`, preventing false masking of valid SAR pixels.
4. **Standardization & clipping:** Uses the checkpoint's train-only `channel_mean` and `channel_std`:
   `x_norm = clip((x - mean) / std, -10.0, 10.0)` with `x_norm[:, ~valid] = 0.0`.
5. **Arbitrary spatial dimensions:** Runs single-pass inference for rasters `<= tile_size`, reflect-pads non-multiple-of-16 dimensions, and switches to **overlapping sliding-window inference with 2D Hann blending** (`tile_size=128`, `overlap=32`) on larger scenes to eliminate tile-edge seams.
6. **Georeferenced output:** Writes a deflate-compressed single-band `uint8` GeoTIFF (`1 = Flood`, `0 = Non-flood`, `255 = NoData`) preserving the input's exact `CRS`, affine `transform`, `bounds`, and `(height, width)`.

---

## Usage

Open and run [`flood_prediction_pipeline.ipynb`](./flood_prediction_pipeline.ipynb), or call `predict()` directly after defining the pipeline cells:

```python
result = predict(
    image_path="path/to/new_sentinel1_scene.tif",
    sensor="Sentinel1",                        # or "S1", "Sentinel2", "S2"
    output_path="predictions/scene_pred.tif",  # optional binary uint8 GeoTIFF
    threshold=0.5,                             # optional probability cutoff in (0, 1)
    nodata_value=255,                          # optional uint8 NoData value (not 0 or 1)
    tile_size=128,                             # sliding-window size (multiple of 16)
    overlap=32,                                # Hann-blended overlap between windows
    prob_output_path=None,                     # optional float32 probability GeoTIFF
)

print(result.output_path, result.flood_pixels, f"{result.flood_area_km2:.3f} km^2")
```

To reproduce the notebook end-to-end on local STURM-Flood GeoTIFFs, set `FLOODMAPPER_DATA_DIR` to a folder containing `Sentinel1/{S1,Floodmaps}` and `Sentinel2/{S2,Floodmaps}` tiles (and optional `mosaic_EMSR424_*` mosaics).

### Dependencies
```bash
pip install torch rasterio numpy pandas matplotlib
```

---

## Verification Checks Executed

All checks in Section 4 of the notebook passed:
- **Training-inference parity:** `max |prob_diff| = 0.00e+00` on both Sentinel-1 and Sentinel-2.
- **Band-count validation:** Rejects 9-band S2 passed as `Sentinel1` and 2-band S1 passed as `Sentinel2`.
- **Error handling:** Rejects unknown sensors, missing GeoTIFFs/checkpoints, invalid thresholds, `nodata_value=1`, and `overlap >= tile_size`.
- **NoData injection (S2):** Injected `NaN`, `+Inf`, `-Inf`, all-zero, and `-9999.0` pixels (`2,960` px total) all output as `255` (and `NaN` in probabilities) with zero contamination of valid pixels.
- **Sentinel-1 `nodata=0.0` nuance:** Single-band `0.0` preserved valid; all-zero and `NaN` masked as `255`.
- **All-NoData raster (`64 × 64`):** All `4,096` pixels written cleanly as `255` with zero errors.
- **Arbitrary dimensions (`210 × 175`):** Preserved exact output shape, `CRS`, and affine `transform`.
- **Round-trip GeoTIFF assertions:** Every generated mask in [`predictions/`](./predictions/) was re-opened with `rasterio` and verified for exact `CRS`, `transform`, `bounds`, `(height, width)`, `count=1`, `dtype=uint8`, `nodata=255`, and values `⊆ {0, 1, 255}`.

---

## Generated Predictions (Unseen Test Split)

All predictions were run on unseen **test-split** events from `s4meer-dev/splits.csv` (zero overlap with training or validation events). Deflate-compressed masks total **16.07 KB** across 8 GeoTIFF files in [`predictions/`](./predictions/).

| Output GeoTIFF | Event / Scene | Sensor | Shape | CRS | Flood Area (km²) | IoU | F1 | Precision | Recall | Dry FPR | Perm. Water FPR | Size (KB) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [`s1_EMSR424_AOI03_17_16_2_1_pred.tif`](./predictions/s1_EMSR424_AOI03_17_16_2_1_pred.tif) | EMSR424 (Madagascar) | Sentinel1 | 128×128 | EPSG:32738 | 1.372 | 0.6549 | 0.7915 | 0.6554 | 0.9988 | 0.5816 | 0.9953 | 1.42 |
| [`s1_EMSR471_AOI05_12_03_1_2_pred.tif`](./predictions/s1_EMSR471_AOI05_12_03_1_2_pred.tif) | EMSR471 (Slovakia) | Sentinel1 | 128×128 | EPSG:32633 | 0.547 | 0.7727 | 0.8718 | 0.8340 | 0.9131 | 0.0577 | 0.3968 | 1.50 |
| [`s1_EMSR496_AOI01_4_2_1_2_pred.tif`](./predictions/s1_EMSR496_AOI01_4_2_1_2_pred.tif) | EMSR496 (Italy) | Sentinel1 | 128×128 | EPSG:32633 | 0.168 | 0.2444 | 0.3928 | 0.7911 | 0.2613 | 0.0305 | 0.0467 | 1.48 |
| [`s2_EMSR424_AOI02_17_08_2_2_pred.tif`](./predictions/s2_EMSR424_AOI02_17_08_2_2_pred.tif) | EMSR424 (Madagascar) | Sentinel2 | 128×128 | EPSG:32739 | 0.830 | 0.9580 | 0.9786 | 0.9836 | 0.9735 | 0.0170 | — | 1.42 |
| [`s2_EMSR465_AOI01_09_17_1_2_pred.tif`](./predictions/s2_EMSR465_AOI01_09_17_1_2_pred.tif) | EMSR465 (Greece) | Sentinel2 | 128×128 | EPSG:32634 | 0.136 | 0.2344 | 0.3798 | 0.9794 | 0.2356 | 0.0026 | — | 1.27 |
| [`s2_EMSR554_AOI03_02_06_2_1_pred.tif`](./predictions/s2_EMSR554_AOI03_02_06_2_1_pred.tif) | EMSR554 (Australia) | Sentinel2 | 128×128 | EPSG:32755 | 0.509 | 0.4624 | 0.6324 | 0.8606 | 0.4998 | 0.0530 | 0.9056 | 1.75 |
| [`s1_mosaic_EMSR424_AOI03_17_16_pred.tif`](./predictions/s1_mosaic_EMSR424_AOI03_17_16_pred.tif) | EMSR424_AOI03_17_16 (256×256) | Sentinel1 | 256×256 | EPSG:32738 | 4.444 | 0.6412 | 0.7814 | 0.6496 | 0.9803 | 0.4040 | 0.9894 | 2.77 |
| [`s2_mosaic_EMSR424_AOI02_05_18_pred.tif`](./predictions/s2_mosaic_EMSR424_AOI02_05_18_pred.tif) | EMSR424_AOI02_05_18 (256×256) | Sentinel2 | 256×256 | EPSG:32739 | 3.343 | 0.5571 | 0.7156 | 0.5696 | 0.9623 | 0.3145 | — | 4.46 |

*`—` indicates zero permanent-water pixels (classes `2–5`) in the ground-truth mask for that tile.*

### Sliding-Window Blending Comparison (`256 × 256` Mosaics)
| Sensor | Mosaic | Seam Jump (`overlap=0`) | Seam Jump (`overlap=32`) | Reduction | IoU (`overlap=0`) | IoU (`overlap=32`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sentinel-1 | `EMSR424_AOI03_17_16` | 0.1383 | 0.0217 | **-84.3%** | 0.6428 | 0.6412 |
| Sentinel-2 | `EMSR424_AOI02_05_18` | 0.2282 | 0.0540 | **-76.3%** | 0.5574 | 0.5571 |

---

## Key Observations

1. **Preprocessing parity is non-negotiable:** Matching `float32` casting, train-only `(x - mean) / std`, `[-10, 10]` clipping, and invalid-pixel zeroing reproduces training-time inference exactly (`0.00e+00` max difference).
2. **Real-world GeoTIFF metadata differs by sensor:** Sentinel-2 tiles arrive as `float64` with `nodata=None`, while Sentinel-1 tiles arrive as `float32` with `nodata=0.0`. Treating `0.0` as invalid only when *all* channels equal zero avoids silently masking valid SAR pixels.
3. **Permanent water remains the dominant false-positive source:** On scenes containing rivers/lakes (e.g., `EMSR424` S1 at `99.5%` permanent-water FPR and `EMSR554` S2 at `90.6%`), single-date models label permanent water bodies as active floodwater — clearly visible in the error maps. Adding a pre-flood image or external permanent-water layer would address this directly.
4. **Overlapping Hann windows virtually eliminate tile seams:** Using `overlap=32` cuts probability jumps across internal `128 px` boundaries by **84.3% (S1)** and **76.3% (S2)** while keeping IoU within `0.002`.
5. **Fast CPU inference & compact artifacts:** Single `128 × 128` tiles run in `~31–48 ms` on CPU (cached model) and `256 × 256` mosaics in `~323–333 ms`, producing `1.3–4.5 KB` georeferenced GeoTIFFs ready for QGIS/GDAL.

---

## Visual Outputs
- [`plots/nodata_and_edge_case_verification.png`](./plots/nodata_and_edge_case_verification.png) — Injected `NaN`, `+Inf`, `-Inf`, all-zero, and `-9999.0` pixel handling on Sentinel-2.
- [`plots/sentinel1_predictions.png`](./plots/sentinel1_predictions.png) — Unseen test-split Sentinel-1 SAR backscatter, probabilities, binary masks, and error maps.
- [`plots/sentinel2_predictions.png`](./plots/sentinel2_predictions.png) — Unseen test-split Sentinel-2 RGB composites, probabilities, binary masks, and error maps.
- [`plots/mosaic_sliding_window_predictions.png`](./plots/mosaic_sliding_window_predictions.png) — `256 × 256` mosaic predictions showing seamless Hann-blended sliding-window inference.

## Workspace Contents
- [`flood_prediction_pipeline.ipynb`](./flood_prediction_pipeline.ipynb) — Complete executed notebook containing the architecture, `predict()` function, verification tests, predictions, and visualizations.
- [`predictions/`](./predictions/) — 8 georeferenced binary flood mask GeoTIFFs (4 Sentinel-1, 4 Sentinel-2).
- [`plots/`](./plots/) — 4 visualization figures saved by the notebook.
- [`README.md`](./README.md) — Approach, API usage, verification summary, and observations.
