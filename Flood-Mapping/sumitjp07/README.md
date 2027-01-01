# Flood Prediction Pipeline - `sumitjp07`

**Issue:** `#144` (*Issue 8: Build the Flood Prediction Pipeline*)  
**Contributor:** Sumit Jitendra Patil (`sumitjp07`)

## Approach

This submission implements a reusable, georeferenced `predict()` inference pipeline in [`flood_prediction_pipeline.ipynb`](./flood_prediction_pipeline.ipynb) that reuses the pre-trained PyTorch `FloodUNet` checkpoints from [`../s4meer-dev/models/`](../s4meer-dev/models/) (**no retraining**):

- **Sentinel-1 (SAR):** `unet_sentinel1_best.pt` (`in_channels=2`: VV, VH; `base_channels=32`; `best_val_iou=0.4894`)
- **Sentinel-2 (Optical):** `unet_sentinel2_best.pt` (`in_channels=9` spectral bands; `base_channels=32`; `best_val_iou=0.5826`)

### Pipeline Guarantees
1. **Sensor & band validation:** Accepts `"Sentinel1"` / `"s1"` (2 bands) and `"Sentinel2"` / `"s2"` (9 bands); raises `ValueError` on invalid sensors or band count mismatches.
2. **Training-consistent preprocessing:** Applies the exact checkpoint-stored `(x - channel_mean) / channel_std` normalization clipped to `[-10.0, 10.0]` by default (`pre_normalized=False`). An explicit `pre_normalized=True` flag supports externally z-scored GeoTIFF chips (such as the Sentinel-1 tiles in STURM-Fusion-24).
3. **NoData & invalid pixel handling:** Masks `src.nodata`, `NaN`/`Inf`, and all-zero sensor pixels prior to inference and writes `255` (`nodata`) in the output `uint8` GeoTIFF mask.
4. **Arbitrary spatial dimensions:** Uses direct forward pass for `128x128` chips, reflection padding for smaller tiles, and overlapping sliding-window averaging (`tile_size=128`, `stride=64`) for larger rasters.
5. **Georeferencing preservation:** Exports LZW-compressed `uint8` GeoTIFF binary masks (`1 = Flood`, `0 = Non-flood`, `255 = NoData`) preserving the input's exact `CRS`, affine `transform`, and `(height, width)`.

## Usage

```python
result = predict(
    input_path="path/to/new_sentinel2_scene.tif",
    sensor="Sentinel2",
    output_path="predictions/scene_pred.tif",
    threshold=0.5,
    pre_normalized=False,  # True only for externally z-scored chips
    tile_size=128,
    stride=64,
    return_probs=True,
)
print(result["crs"], result["shape"], f"flood={result['flood_pct']:.2f}%")
```

## Sample Data Attribution

Unseen `test`-split Copernicus EMS tiles (`EMSR424`, `EMSR465`, `EMSR554`) were read temporarily via HTTP Range from the public CC-BY-4.0 [STURM-Fusion-24](https://huggingface.co/datasets/taylor-millin-reade/STURM-fusion-24) archive (built on STURM-Flood Zenodo `12748983`). Raw satellite input GeoTIFFs are **not** committed to Git; only the generated binary prediction masks (`1.4 KB` to `5.7 KB` each) and plots are stored.

## Results (Unseen Test Events)

All 6 saved GeoTIFF masks were reopened with `rasterio` and verified to match the input `CRS`, `transform`, `(128, 128)` dimensions, `uint8` dtype, and allowed pixel values `{0, 1, 255}`:

| Sensor | Tile | Country | Norm Mode | CRS | GT Flood % | Pred Flood % | IoU | F1 | Precision | Recall | Accuracy |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sentinel-2 | `EMSR424_AOI02_17_08_2_2.tif` | Madagascar | `train_stats` | `EPSG:32739` | 51.21% | 50.68% | **0.9580** | **0.9786** | 0.9836 | 0.9735 | 0.9781 |
| Sentinel-2 | `EMSR554_AOI03_05_08_2_2.tif` | Australia | `train_stats` | `EPSG:32755` | 64.50% | 59.28% | **0.8751** | **0.9334** | 0.9745 | 0.8956 | 0.9175 |
| Sentinel-2 | `EMSR465_AOI01_08_06_2_2.tif` | Greece | `train_stats` | `EPSG:32634` | 61.90% | 97.59% | 0.6342 | 0.7762 | 0.6342 | 1.0000 | 0.6431 |
| Sentinel-1 | `EMSR424_AOI02_17_08_2_2.tif` | Madagascar | `pre_normalized` | `EPSG:32739` | 51.61% | 29.84% | **0.5782** | **0.7327** | 1.0000 | 0.5782 | 0.7823 |
| Sentinel-1 | `EMSR554_AOI03_05_08_2_2.tif` | Australia | `pre_normalized` | `EPSG:32755` | 64.32% | 7.75% | 0.0402 | 0.0773 | 0.3595 | 0.0433 | 0.3350 |
| Sentinel-1 | `EMSR465_AOI01_08_06_2_2.tif` | Greece | `pre_normalized` | `EPSG:32634` | 61.90% | 0.72% | 0.0116 | 0.0230 | 1.0000 | 0.0116 | 0.3882 |

*Full metrics:* [`metrics_summary.csv`](./metrics_summary.csv).

## Key Observations

1. **Sentinel-2 matches training distribution closely:** Using `s4meer-dev`'s exact training statistics yielded strong unseen-event accuracy (`IoU 0.9580` Madagascar, `0.8751` Australia, `0.6342` Greece), with Greece showing flood over-prediction (`97.59%` vs `61.90%` GT).
2. **Preprocessing consistency matters for Sentinel-1:** `STURM-Fusion-24` stores Sentinel-1 chips pre-standardized per tile (`mean=0, std=1`), unlike the raw STURM-Flood scale (`VV mean=0.459, VH mean=0.281`) used during `s4meer-dev` training. Running raw training normalization on z-scored `EMSR424` S1 collapses IoU from `0.5782` down to `0.0232`. The explicit `pre_normalized=True` flag prevents double-normalization when chips arrive pre-standardized.
3. **SAR sensitivity on sparse/shifted backscatter:** Even with `pre_normalized=True`, Sentinel-1 achieved `1.0000` precision but low recall on `EMSR465` (`0.0116`) and `EMSR554` (`0.0433`), reflecting per-tile z-scoring suppressing dark water contrast when floodwater covers >60% of a tile.
4. **Automated edge-case tests passed:** Invalid sensor names, band-count mismatches (`S2->S1`, `S1->S2`), corrupted strips (`NaN`, `Inf`, all-zero, `-9999` NoData -> `255`), and `256x256` sliding-window mosaic inference all passed with exact CRS/transform/shape preservation.

## Workspace Contents

- `flood_prediction_pipeline.ipynb` - Executed end-to-end inference, evaluation, and verification notebook
- `predictions/` - 6 verified binary GeoTIFF prediction masks (`3` Sentinel-1 + `3` Sentinel-2)
- `plots/` - Qualitative prediction maps (`sentinel1_predictions.png`, `sentinel2_predictions.png`) and robustness figure (`edge_case_verification.png`)
- `metrics_summary.csv` - Per-tile metrics and georeferencing verification log
- `README.md` - Approach, usage, results, and observations

## AI Usage Disclosure

Antigravity was used to help draft the notebook code, run the HTTP Range sample extraction and `nbconvert` execution, and verify the generated GeoTIFF masks and plots. All outputs and metrics were verified locally before submitting.
