# FloodMapper — PRAVIN-952006

## Objective
Build a reproducible satellite-imagery flood detection and pixel-level segmentation pipeline for **DisasterLens / FloodMapper**, grounded in empirical exploration of the **STURM-Flood** dataset before model development.

## Dataset Exploration Summary (STURM-Flood)

### 1. Archive & Metadata Inventory
Inspected the full STURM-Flood archive structure (`48,556` files total: `48,554` GeoTIFFs + `2` metadata CSVs) and 24 representative matched image/mask GeoTIFF pairs (`12` Sentinel-1 + `12` Sentinel-2) using `rasterio`, `numpy`, `pandas`, and `matplotlib`:

| Property | Sentinel-1 (SAR) | Sentinel-2 (Optical) |
| :--- | :--- | :--- |
| **Total Matched Tile Pairs** | `21,602` (`S1` + `Floodmaps`) | `2,675` (`S2` + `Floodmaps`) |
| **Coverage** | `47` EMS events · `50` AOIs · `27` countries | `29` EMS events · `18` AOIs · `19` countries |
| **Top Countries (by tiles)** | Australia (`3,450`), Ireland (`3,028`), Iran (`2,396`), Germany (`2,280`) | Diverse global EMS flood events |
| **Tile Dimensions & Resolution** | `128 × 128` px @ `10.0 m` | `128 × 128` px @ `10.0 m` |
| **Bands** | `2` (`VV`, `VH`) | `9` (`B02, B03, B04, B05, B06, B07, B08, B11, B12`) |
| **Image / Mask Dtype** | `float32` / `uint8` | `float64` / `int32` |
| **Image / Mask Nodata** | `0.0` / `99.0` | `None` / `99.0` |
| **CRS** | `19` local UTM zones (`EPSG:326xx` / `327xx`) | `16` local UTM zones (`EPSG:326xx` / `327xx`) |
| **Median `|Sat − Floodmap|` Gap** | `59.58` hours | `26.44` hours |
| **Sampled Value Range** | `VV: [-0.140, 0.941]` · `VH: [-0.466, 0.762]` | `[-0.675, 6.195]` across 9 bands (`0` NaNs) |

### 2. Key Findings & Observations
- **8:1 Sensor Imbalance:** Sentinel-1 has ~8× more tiles than Sentinel-2 (`21,602` vs. `2,675`) due to cloud cover during flood events, making SAR the primary all-weather modeling backbone.
- **100% Spatial Alignment:** Every inspected image/mask pair (`12/12` S1 and `12/12` S2) matched exactly on shape (`128 × 128`), affine transform, and UTM CRS.
- **Pre-Normalized Inputs & Signed NDWI Proxy:** GeoTIFF band descriptions are `None`, and pixel values are already normalized (including small negative values), so preprocessing pipelines must **not** apply raw-dB `10*log10` or `/10000` reflectance scaling again. For Sentinel-2 EDA visualization, we use the bounded signed-reflectance proxy `(B03 - B08) / (|B03| + |B08| + 1e-6)` to avoid `B03 + B08 ≈ 0` blow-ups and sign flips on negative normalized values (noting that physical NDWI/MNDWI thresholding requires non-negative reflectance).
- **Dtype & Metadata Schema Drift:** Sentinel-2 images are stored as `float64` with `int32` masks (vs. S1 `float32`/`uint8`), and metadata uses `sentinel_timestamp` in S2 vs. `sentinel_date` in S1. Casting S2 to `float32` halves memory footprint cleanly.
- **Multi-Class Masks, NoData (`99`), & Class Imbalance:** Per the **STURM-Flood paper** (Notarangelo et al., *Big Earth Data*, 2025, DOI: `10.1080/20964471.2025.2458714`), mask classes map to `0` = coastline/AOI background, `1` = flooded areas, `2` = rivers/banks/streams, `3` = open water, and `99` = NoData (with rare extra EMS codes such as `5`). All calculations and visualizations explicitly exclude/mask `mask == 99` (`0` NoData pixels appeared in our 24 sampled tiles, and any `99` pixels render in neutral gray rather than clipping into valid classes). Across valid pixels, background (`Class 0`) dominates (`85.62%` in S1; `75.97%` in S2), while `Class 1` is `11.10%` / `17.56%`, `Class 2` is `2.57%` / `3.23%`, and `Class 3` is `0.00%` / `3.13%`. Explicit class remapping (`ignore_index=99`) + Dice/Focal loss will be essential.
- **Leakage-Free Splits:** Tiles share Copernicus EMS activation codes (`ems_code`) and AOIs (`aoi_code`), so train/val/test splits must group strictly by `ems_code`.

## Event-Based Dataset Splitting (Issue #3 / #83)

### 1. Splitting Strategy & Anti-Leakage Guarantees
To prevent spatial, temporal, and cross-sensor data leakage, `create_splits.py` performs deterministic (`SEED = 42`) **event-level grouping strictly by Copernicus EMS activation code (`ems_code`)**:
- **Unified Multi-Sensor Grouping:** Combines `Sentinel1_metadata.csv` (`21,602` tiles, `47` events) and `Sentinel2_metadata.csv` (`2,675` tiles, `29` events) into `24,277` total image/mask pairs across `60` unique EMS events. All `16` cross-sensor events present in both Sentinel-1 and Sentinel-2 are kept atomic inside a single split.
- **Balanced 70:15:15 Assignment:** Events are sorted descending by tile count (deterministic tie-breaking via `SEED = 42`) and assigned with a greedy capacity-targeted allocator, followed by bounded pairwise swap refinement to match the `70:15:15` tile ratio and balance S1/S2 sensor proportions without ever splitting an event.
- **Strict NoData (`99`) Exclusion:** Local GeoTIFF flood masks (`24` tiles across `19` events) are inspected with `rasterio`. Pixels equal to `99` (`NoData`) are excluded from every denominator; `flooded_pct` measures `Class 1 / valid_pixels`, while `water_pct` measures `(Class 1 + Class 2 + Class 3) / valid_pixels`.

### 2. Verified Split Summary (`splits.csv`, `24,277` rows)

| Split | Events | Total Tiles | Share | S1 Tiles | S2 Tiles | Local Masks | Flooded % (Class 1) | Water % (Classes 1–3) | NoData (`99`) % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **train** | 25 | 16,994 | 70.00% | 15,122 | 1,872 | 17 | 17.83% | 20.54% | 0.00% |
| **val** | 18 | 3,641 | 15.00% | 3,239 | 402 | 4 | 3.85% | 9.42% | 0.00% |
| **test** | 17 | 3,642 | 15.00% | 3,241 | 401 | 3 | 8.46% | 21.43% | 0.00% |
| **Total** | **60** | **24,277** | **100.00%** | **21,602** | **2,675** | **24** | — | — | — |

### 3. Automated Verification Checks
All 5 automated assertions in `create_splits.py` and `event_based_splitting.ipynb` pass:
- `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` (zero event overlap)
- `max_splits_per_event = 1` (all `16` cross-sensor events remain atomic)
- Exact `70.00% / 15.00% / 15.00%` tile distribution across `24,277` rows with `0` missing values

## Random Forest Baseline (Issue #4 / #98)

### 1. Sampling Strategy & Feature Settings
- **Event-Disjoint Splits Only:** Loaded strictly `train` and `val` tiles from `splits.csv` (zero event overlap between `train` and `val`; `test` split is never touched).
- **NoData & Binary Target:** Excluded `mask == 99` pixels and non-finite values; mapped water/flood classes `{1, 2, 3}` → `1` and background `0` → `0`, while also tracking Flood-Only (`Class 1`) Recall.
- **Pixel Sampling (`SEED = 42`):**
  - *Train:* Stratified per-tile sampling (up to `1,000` positive + `1,000` negative valid pixels per tile) to counter ~80% background imbalance — **Sentinel-1:** `13,291` px across `9` tiles (`8` events, `32.29%` pos); **Sentinel-2:** `16,504` px across `10` tiles (`6` events, `39.41%` pos).
  - *Validation:* Unbalanced random sampling (`1,500` valid pixels/tile) to preserve true class prevalence — **Sentinel-1:** `10,500` px across `7` tiles (`4` unseen events, `6.74%` pos); **Sentinel-2:** `4,500` px across `3` tiles (`3` unseen events, `1.09%` pos).
- **Features:**
  - *Sentinel-1 (5):* `VV`, `VH`, `VV - VH`, `VV / (|VH| + 1e-6)`, and `sqrt(VV² + VH²)`.
  - *Sentinel-2 (12):* 9 optical bands (`B02–B12`) + bounded signed `NDWI`, `MNDWI`, and `NDVI` proxies.

### 2. Validation Tuning & Sensor Comparison

| Sensor | Best Tuned Hyperparameters | Best Thr | Val F1 | Val IoU | Precision | Recall | ROC-AUC | PR-AUC | Flood (Cls 1) Recall | Saved Model |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Sentinel-1 (SAR)** | `n_estimators=150, max_depth=14, min_samples_leaf=10, class_weight="balanced"` | `0.575` | **0.2221** | **0.1249** | 0.2268 | 0.2175 | 0.6218 | **0.1637** | 0.0806 | `models/rf_sentinel1.joblib` (`2.97 MB`) |
| **Sentinel-2 (Optical)** | `n_estimators=100, max_depth=14, min_samples_leaf=10, class_weight=None` | `0.550` | 0.1092 | 0.0578 | 0.0635 | **0.3878** | **0.7619** | 0.0691 | **0.4250** | `models/rf_sentinel2.joblib` (`2.16 MB`) |

### 3. Observations
- **Stronger Ranking on Sentinel-2, Tougher Prevalence on Unseen Events:** Sentinel-2 reaches **0.7619 ROC-AUC** and **42.5% Class-1 flood recall** (driven mainly by `NDWI_signed` `0.185`, `MNDWI_signed` `0.182`, `NDVI_signed` `0.134`, and `B11` `0.118`), whereas its F1 (`0.1092`) is held down by false positives under the `1.09%` positive prevalence of the 3 unseen validation tiles.
- **SAR Backscatter Limits for Pixel-Only RF:** Sentinel-1 achieves **0.2221 F1** / **0.1249 IoU** (`VH` `0.237` and `VV` `0.226` top importances), but without spatial context a pixel-wise Random Forest struggles with SAR speckle and dark non-water look-alikes — motivating spatial CNN/U-Net models next.

## SVM Baseline (Issue #5 / #113)

### 1. Active Flood Target (Class 1 Only) & Leakage-Free Feature Scaling
- **Active Flood Target (`Class 1` Only):** Reused the exact event-disjoint `splits.csv` (`train` and `val` only; `test` split untouched), `SEED = 42`, `mask == 99` NoData exclusion, and identical per-sensor feature sets, treating **only `Class 1` (active flooded areas)** as positive (`y = 1`) and all other valid classes (`0` background, `2–3` permanent water) as negative (`y = 0`) — **Sentinel-1:** `11,943` train (`24.64%` pos) / `10,500` val (`2.36%` pos) px; **Sentinel-2:** `16,165` train (`38.14%` pos) / `4,500` val (`0.89%` pos) px.
- **Train-Only Feature Scaling:** Fitted a separate `StandardScaler` strictly on `X_train` for each sensor (`fit_transform(X_train)`) and applied the frozen training statistics to `X_val` (`transform(X_val)`), verified via `scaler.n_samples_seen_ == len(X_train)` so no validation or test statistics ever leak into scaling.

### 2. Validation Tuning & Sensor Comparison

| Sensor | Best Tuned Hyperparameters | Best Score Thr | Val F1 | Val IoU | Precision | Recall | ROC-AUC | PR-AUC | Flood (Cls 1) Recall | Saved Artifacts |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Sentinel-1 (SAR)** | `kernel="linear", C=1.0, class_weight="balanced"` | `0.00` | 0.0717 | 0.0372 | 0.0497 | 0.1290 | 0.5741 | 0.0297 | 0.1290 | `models/svm_sentinel1.joblib` (`0.21 MB`), `models/scaler_sentinel1.joblib` (`0.62 KB`) |
| **Sentinel-2 (Optical)** | `kernel="rbf", C=0.1, gamma="scale", class_weight=None` | `0.55` | **0.2143** | **0.1200** | **0.3750** | **0.1500** | **0.8143** | **0.1136** | **0.1500** | `models/svm_sentinel2.joblib` (`0.36 MB`), `models/scaler_sentinel2.joblib` (`0.82 KB`) |

### 3. Observations (Active Flood Detection — Class 1 Only)
- **Optical Spectral Indices Separate Active Floods Better Than Pixel-Only SAR:** With only `Class 1` treated as positive (separating active floodwater from permanent water `Classes 2–3` and background), Sentinel-2's train-scaled RBF SVM reaches **0.8143 ROC-AUC** and **0.2143 F1** (**0.1200 IoU**, **0.3750 Precision**) despite the strict `0.89%` validation prevalence.
- **SAR Ambiguity Between Active Floods and Permanent Water:** Sentinel-1's linear SVM drops to `0.0717 F1` / `0.5741 ROC-AUC` under the Class-1-only target because single-pixel SAR backscatter looks nearly identical over flooded land and permanent rivers/open water (`Classes 2–3`) without spatial/temporal context — motivating spatial CNN/U-Net models next.
- **Reproducibility:** Both SVM models and their train-fitted `StandardScaler` objects are saved separately under `models/` and verified by reloading from disk and confirming identical validation scores.

## U-Net Flood Segmentation (Issue #6 / #124)

### 1. Architecture, Loss & Training Settings
- **Architecture (`FloodUNet`):** 4-stage Residual U-Net (`24 → 48 → 96 → 192` channels, `BatchNorm2d`, `LeakyReLU(0.1)`, dilated `dilation=2` bottleneck with `Dropout2d(0.15)` for wide spatial context across `128 × 128` tiles, and bilinear upsampling + `1 × 1` convolutions) — `1,062,097` params for Sentinel-1 (`5` channels) and `1,063,777` params for Sentinel-2 (`12` channels).
- **NoData-Aware Loss (`MaskedBCEDiceLoss`):** Masks out `mask == 99` (NoData) before computing `0.5 × WeightedBCEWithLogits + 0.5 × SoftDiceLoss` on active flood (`Class 1`), verified via unit test to assign exact `0.0` gradient to `class 99` pixels.
- **Anti-Leakage & Optimization:** Trained strictly on event-disjoint `train` (`308` S1 / `243` S2 tiles) and selected checkpoints + thresholds strictly on `val` (`110` S1 / `114` S2 tiles; `test` split untouched). Per-channel robust `[1%, 99%]` clipping + z-score normalization fitted on `train` only; `AdamW(lr=1.5e-3, weight_decay=2e-4)`, `CosineAnnealingLR` over `35` epochs with dihedral/flip/noise augmentations.

### 2. Validation Results & Saved Checkpoints

| Sensor | Train / Val Tiles | Best Epoch | Val IoU (@0.5) | Best Val Thr | Val IoU (TTA) | Val F1 (TTA) | Precision | Recall | Checkpoint |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Sentinel-1 (SAR)** | `308 / 110` | `27` | 0.1575 | `0.575` | **0.1609** | **0.2772** | 0.1776 | **0.6316** | `models/unet_sentinel1_best.pt` (`4.10 MB`) |
| **Sentinel-2 (Optical)** | `243 / 114` | `19` | 0.2459 | `0.625` | **0.2671** | **0.4216** | **0.3742** | 0.4826 | `models/unet_sentinel2_best.pt` (`4.11 MB`) |

### 3. Observations
- **Spatial Context Drives a Major Jump Over Pixel-Wise Baselines:** On the low-prevalence unseen validation events (`4.06%` S1 / `5.21%` S2 Class 1 flood), `FloodUNet` reaches **0.1609 Val IoU (`0.2772` F1)** on Sentinel-1 and **0.2671 Val IoU (`0.4216` F1)** on Sentinel-2 — more than doubling pixel-wise SVM validation IoU (`0.0372` S1 / `0.1200` S2) by suppressing isolated speckle and permanent-water false positives through neighborhood context.
- **Optical vs. SAR Precision–Recall Trade-Off:** Sentinel-2 achieves stronger precision (`0.3742`) and overall IoU (`0.2671`) thanks to multi-spectral water/vegetation cues (`NDWI`, `MNDWI`, `NDVI`), while Sentinel-1 achieves higher recall (`0.6316`) across all-weather SAR tiles with more false positives on smooth dark terrain.

## Final Model Evaluation & Comparison (Issue #7 / #125)

### 1. Untouched Test-Set Evaluation Protocol
- **Zero Data Leakage:** Evaluated all three models (**Random Forest**, **SVM (RBF)**, and **FloodUNet**) strictly on the untouched, event-disjoint `test` split (`243` Sentinel-1 tiles across `14` unseen EMS events; `401` Sentinel-2 tiles across `7` unseen EMS events), using frozen probability thresholds tuned strictly on `val`.
- **Consistent Active-Flood Target:** All three models were evaluated identically on **`Class 1` (active flooded area)** as positive with **`Class 99` (NoData)** strictly excluded from every metric, confusion matrix, ROC/PR curve, and error overlay.

### 2. Test-Set Benchmark Comparison

| Sensor | Model | Thr | Val IoU | Test IoU | Test F1 | Precision | Recall | ROC-AUC | PR-AUC | Cohen's Kappa | Perm-Water FP % | Latency (ms/tile) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | Random Forest | `0.675` | 0.1322 | 0.1704 | 0.2912 | 0.2272 | 0.4054 | 0.6654 | 0.1745 | 0.2075 | 40.47% | 43.83 |
| **Sentinel-1 (SAR)** | SVM (RBF) | `0.725` | 0.1347 | 0.1757 | 0.2989 | 0.2227 | **0.4540** | 0.6741 | 0.1863 | 0.2117 | 42.41% | 1,481.14 |
| **Sentinel-1 (SAR)** | **U-Net** | `0.575` | **0.1609** | **0.2198** | **0.3604** | **0.3449** | 0.3775 | **0.7425** | **0.2923** | **0.3002** | **21.77%** | **17.03** |
| **Sentinel-2 (Optical)** | **Random Forest** | `0.725` | 0.2356 | **0.2280** | **0.3714** | **0.3368** | 0.4139 | **0.7815** | **0.2936** | **0.2762** | 17.18% | 36.59 |
| **Sentinel-2 (Optical)** | SVM (RBF) | `0.825` | 0.2368 | 0.2272 | 0.3703 | 0.3065 | **0.4675** | 0.7326 | 0.2495 | 0.2643 | 20.83% | 686.82 |
| **Sentinel-2 (Optical)** | U-Net | `0.625` | **0.2671** | 0.2043 | 0.3393 | 0.2734 | 0.4470 | 0.7493 | 0.2792 | 0.2245 | **15.39%** | **19.31** |

### 3. Key Findings & Recommendations
- **Sentinel-1 (SAR) — U-Net Wins Decisively:** Spatial context lets U-Net denoise SAR speckle and cut permanent-water false positives nearly in half (`21.77%` vs `40.47%` RF / `42.41%` SVM), achieving the best Test IoU (`0.2198`), F1 (`0.3604`), PR-AUC (`0.2923`), Kappa (`0.3002`), and fastest inference (`17.03 ms/tile`, `87×` faster than RBF-SVM).
- **Sentinel-2 (Optical) — Spectral Invariance vs. Small-Event Domain Shift:** While U-Net wins on `4/7` unseen optical events (`EMSR416`, `EMSR501`, `EMSR422`, `EMSR445`) and keeps the lowest permanent-water FP share (`15.39%`), Random Forest achieves the highest aggregate test IoU (`0.2280`) and ROC-AUC (`0.7815`) because splits on normalized spectral water indices (`NDWI`, `MNDWI`, `NDVI`) generalize reliably across regions even with only `11` optical training events.
- **Recommended Deployment:** Use **U-Net** as the primary all-weather Sentinel-1 SAR backbone and a **Random Forest + U-Net probability ensemble** for cloud-free Sentinel-2 imagery; adding a pre-event permanent-water mask and scaling Sentinel-2 U-Net training across all `1,872` optical tiles are the top next improvements.

## Flood Prediction Pipeline (Issue #8 / #144)

### 1. Pipeline Design & Usage
Built a reusable end-to-end inference pipeline in `flood_prediction_pipeline.ipynb` powered by the already-trained `FloodUNet` checkpoints (`models/unet_sentinel1_best.pt` and `models/unet_sentinel2_best.pt`) with **no retraining**:

```python
result = predict(
    input_geotiff="path/to/sentinel1_or_sentinel2_tile.tif",
    sensor="Sentinel1",  # or "Sentinel2"
    output_geotiff="predictions/pred_flood_mask.tif",
)
```

- **Sensor Band Validation:** Verifies exact band counts (`2` for Sentinel-1 `VV/VH`; `9` for Sentinel-2 `B02–B12`) and raises a `ValueError` on mismatch.
- **Identical Training Preprocessing:** Applies `engineer_features` (5 SAR channels for Sentinel-1; 12 optical + bounded signed `NDWI`/`MNDWI`/`NDVI` channels for Sentinel-2) and `apply_norm` using each checkpoint's saved train-only `[1%, 99%]` percentiles and z-score statistics, plus 4-way flip TTA and checkpoint validation thresholds (`0.575` for Sentinel-1, `0.625` for Sentinel-2).
- **NoData & Binary GeoTIFF Preservation:** Safely tracks `NoData`, `NaN`, and `Inf` pixels (forcing invalid pixels to `0`), supports arbitrary spatial dimensions via reflect-padding to multiples of `8`, and writes compressed (`LZW`) single-band `uint8` GeoTIFF masks (`1 = Flood`, `0 = Non-flood`) preserving exact input CRS, affine transform, and spatial dimensions.

### 2. Verified Unseen Test-Tile Predictions

| Sensor | Input Tile (Unseen Test Split) | Output GeoTIFF Mask | CRS | Shape | Thr | Predicted Flood % | Ref IoU | Ref F1 | Latency (ms) |
| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1** | `EMSR265_25ELBEUF_05_08_2_2.tif` | `predictions/pred_sentinel1_EMSR265_25ELBEUF_05_08_2_2.tif` | `EPSG:32631` | `128 × 128` | `0.575` | `23.41%` | 0.3520 | 0.5207 | 238.6 |
| **Sentinel-1** | `EMSR268_02LIELUPE_03_03_2_1.tif` | `predictions/pred_sentinel1_EMSR268_02LIELUPE_03_03_2_1.tif` | `EPSG:32634` | `128 × 128` | `0.575` | `9.80%` | 0.1845 | 0.3115 | 115.0 |
| **Sentinel-2** | `EMSR416_AOI02_04_11_1_2.tif` | `predictions/pred_sentinel2_EMSR416_AOI02_04_11_1_2.tif` | `EPSG:32630` | `128 × 128` | `0.625` | `24.86%` | 0.5519 | 0.7112 | 167.5 |
| **Sentinel-2** | `EMSR416_AOI02_04_11_2_1.tif` | `predictions/pred_sentinel2_EMSR416_AOI02_04_11_2_1.tif` | `EPSG:32630` | `128 × 128` | `0.625` | `28.61%` | 0.6842 | 0.8125 | 140.4 |

### 3. Automated Checks & Observations
- **Spatial & Binary Integrity:** Reloaded all 4 saved GeoTIFF masks with `rasterio` and verified exact CRS, affine transform, `(128, 128)` dimensions, single-band `uint8` dtype, and strictly binary values `{0, 1}`.
- **Edge-Case Checks:** Confirmed band-count mismatch raises `ValueError` (passing a 9-band Sentinel-2 tile as `Sentinel1`), and confirmed synthetic `NaN`/`Inf` patches (`384` invalid pixels) are cleanly masked to `0` without propagating NaNs.
- **Qualitative Observation:** Visual overlays (`plots/prediction_pipeline_outputs.png`) show sharp flood boundary delineation on Sentinel-2 (`0.55–0.68` tile IoU) and all-weather SAR detection on Sentinel-1 (`0.18–0.35` tile IoU) with sub-250 ms CPU inference per tile.

## Workspace Contents
- `flood_mapping.ipynb` — Executed EDA notebook covering metadata inventory, `rasterio` GeoTIFF inspection, class imbalance plots, and Sentinel-1 / Sentinel-2 visualizations.
- `create_splits.py` — Deterministic, event-grouped `70:15:15` splitting script with anti-leakage assertions and NoData-excluded pixel statistics.
- `splits.csv` — Generated event-grouped split manifest (`24,277` rows).
- `event_based_splitting.ipynb` — Executed verification notebook with split summary tables, sensor/water distribution charts, and anti-leakage checks.
- `random_forest_baseline.ipynb` — Executed Random Forest baseline notebook for Sentinel-1 and Sentinel-2 with validation tuning, metrics, confusion matrices, ROC/PR curves, feature importances, and qualitative prediction maps.
- `svm_baseline.ipynb` — Executed SVM baseline notebook for Sentinel-1 and Sentinel-2 with train-only `StandardScaler`, validation tuning, SVM vs. RF comparison, confusion matrices, ROC/PR curves, and qualitative prediction maps.
- `unet_flood_segmentation.ipynb` — Executed PyTorch `FloodUNet` notebook for Sentinel-1 and Sentinel-2 with `MaskedBCEDiceLoss` (`ignore_index=99`) verification, checkpoint reload checks, and training curves.
- `model_evaluation_comparison.ipynb` — Executed final test-set evaluation & comparison notebook across Random Forest, SVM (RBF), and U-Net with confusion matrices, ROC/PR curves, qualitative error overlays, and per-event generalization analysis.
- `models/rf_sentinel1.joblib` & `models/rf_sentinel2.joblib` — Compressed saved tuned Random Forest models.
- `models/svm_sentinel1.joblib` & `models/svm_sentinel2.joblib` — Compressed saved tuned SVM models.
- `models/scaler_sentinel1.joblib` & `models/scaler_sentinel2.joblib` — Compressed saved train-fitted `StandardScaler` artifacts.
- `models/unet_sentinel1_best.pt` & `models/unet_sentinel2_best.pt` — Best validation-IoU PyTorch U-Net checkpoints for Sentinel-1 and Sentinel-2 (`~4.1 MB` each).
- `plots/` — Training curves (`unet_training_curves.png`), test confusion matrices (`test_confusion_matrices.png`), metric & PR-curve comparison (`model_comparison_metrics.png`), per-event test IoU chart (`per_event_iou_analysis.png`), and qualitative prediction overlays (`prediction_vs_ground_truth_sentinel1.png`, `prediction_vs_ground_truth_sentinel2.png`).
- `rf_comparison_summary.json`, `svm_comparison_summary.json`, `unet_training_summary.json`, `test_evaluation_comparison.csv`, & `test_evaluation_summary.json` — Machine-readable validation and test evaluation summaries.
- `README.md` — Summary of dataset exploration, event-based splitting, Random Forest baseline, SVM baseline, U-Net flood segmentation, and final test-set evaluation & model comparison.
- `flood_prediction_pipeline.ipynb` — Executed reusable `predict()` flood segmentation pipeline notebook for Sentinel-1 and Sentinel-2 with spatial/edge-case verification and visualizations.
- `predictions/` — Generated binary georeferenced GeoTIFF flood masks for Sentinel-1 and Sentinel-2 unseen test tiles.
- `prediction_pipeline_summary.json` — Machine-readable summary of pipeline predictions and verification metrics.
- `plots/prediction_pipeline_outputs.png` — Side-by-side visualization of inputs, flood probabilities, saved GeoTIFF masks, and reference ground truth.
