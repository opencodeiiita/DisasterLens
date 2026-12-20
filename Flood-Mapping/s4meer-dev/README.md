# FloodMapper — Random Forest Baseline (`s4meer-dev`)

**Contributor:** Sameer ([@s4meer-dev](https://github.com/s4meer-dev))  
**Issue:** `#98` — Train the Random Forest Baseline

---

## 1. Dataset Sources & Target Definition

All models are trained and evaluated locally using the **STURM-Flood** Sentinel-1 (SAR) and Sentinel-2 (Optical) dataset (`128×128` tiles at 10 m resolution):

- **Kaggle:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo – STURM-Flood Dataset](https://zenodo.org/records/12748983)

> No raw GeoTIFF images or datasets are committed to Git.

### Mask Label Handling
STURM-Flood masks use 6 valid classes plus `99` for NoData:
- `0` = Dry land / non-water
- `1` = Flooded areas
- `2` = Rivers & streams, `3` = Open water, `4` = Reservoirs, `5` = Lakes
- `99` = NoData (strictly excluded from sampling, split statistics, and evaluation)

For binary flood/water segmentation, all valid water classes (`1`–`5`) are mapped to `1` (water) and `0` stays `0` (land), while `99` (NoData) and S1 all-zero `(VV=0, VH=0)` / non-finite pixels are filtered out before sampling or scoring.

---

## 2. Leakage-Free Event-Based Splits (`splits.csv`)

To prevent spatial or temporal leakage between adjacent patches from the same flood, all **24,277 tiles** across **60 unique `ems_code` flood events** were partitioned strictly at the **`ems_code` event level** (`SEED = 187`, selected across 400 candidate seeds using only tile balance and water prevalence—never model results):

| Split | Events | Total Tiles | Share | Sentinel-1 | Sentinel-2 | Water % (excl. `99`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 33 | 16,964 | 69.88% | 15,165 | 1,799 | 27.51% |
| `val` | 7 | 3,734 | 15.38% | 3,337 | 397 | 36.88% |
| `test` | 20 | 3,579 | 14.74% | 3,100 | 479 | 28.43% |

- **Overlap check:** `0` shared `ems_code` events across `train`, `val`, and `test`.
- **Leakage rule:** Only `train` is used for fitting and only `val` is used for tuning; `test` remains untouched.

---

## 3. Feature Engineering & Sampling Strategy

### Engineered Features (Computed Per Tile)
- **Sentinel-1 (9 features):** `VV`, `VH`, `VV - VH`, `VH / (|VV| + 1e-6)`, `sqrt(VV^2 + VH^2)`, plus `3×3` local `uniform_filter` mean and standard deviation of `VV` and `VH` to reduce SAR speckle and capture smooth-water texture.
- **Sentinel-2 (15 features):** All 9 spectral bands (`B02`, `B03`, `B04`, `B05`, `B06`, `B07`, `B08`, `B11`, `B12`), water/vegetation indices (`NDWI`, `MNDWI`, `NDVI`), and `3×3` local means on Green, NIR, and SWIR1.

### Pixel Sampling Settings
- **Training Split (`train`):** Stratified capped sampling from every training tile (`max 35 px/tile` for Sentinel-1 → `530,775` pixels at `52.80%` water; `max 220 px/tile` for Sentinel-2 → `395,780` pixels at `50.42%` water). Up to half of each tile's budget is drawn from water pixels and the rest from land (filling unused budget if a tile is mostly one class) so rare flood pixels in mostly-dry tiles are not missed and huge events do not dominate.
- **Validation Split (`val`):** **Uniform (unstratified)** random sampling across every validation tile (`150 px/tile` for Sentinel-1 → `500,550` pixels at `38.34%` water; `500 px/tile` for Sentinel-2 → `198,500` pixels at `24.60%` water) to keep class balance completely natural and validation scores honest.

---

## 4. Hyperparameter Tuning & Validation Results

Six configurations were tested per sensor on `val` (`random_state=42`) and ranked by **water-class F1 and IoU** (saved in [`rf_tuning_results.csv`](./rf_tuning_results.csv)):

### Best Models Comparison (`rf_validation_comparison.csv`)

| Sensor | `n_estimators` | `max_depth` | `min_samples_leaf` | `class_weight` | Accuracy | Precision | Recall | F1 | IoU | ROC-AUC | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sentinel-1 (SAR)** | 60 | 10 | 15 | `balanced` | 0.8389 | 0.7781 | 0.8109 | **0.7942** | **0.6586** | 0.8816 | 3.31 MB |
| **Sentinel-2 (Optical)** | 60 | 10 | 15 | `balanced` | 0.8922 | 0.7328 | 0.8840 | **0.8013** | **0.6685** | 0.9381 | 2.96 MB |

---

## 5. Key Observations & Limitations

1. **Regularization Prevents Event Overfitting:** In both sensors, `max_depth=10` outperformed deeper trees (`max_depth=12` and `16`) on unseen validation flood events (e.g., Sentinel-1 F1 dropped from `0.7942` at depth `10` to `0.7760` at depth `16`). Deeper trees memorize training-event backscatter/reflectance quirks instead of generalizing.
2. **Optical vs. SAR Trade-off:** Sentinel-2 achieved higher overall Accuracy (`0.8922`), Recall (`0.8840`), F1 (`0.8013`), IoU (`0.6685`), and ROC-AUC (`0.9381`) because `NDWI` and `MNDWI` cleanly separate open water from land. Sentinel-1 achieved higher Precision (`0.7781` vs `0.7328`) and has ~8× more tiles (`21,602` vs `2,675`) because SAR penetrates cloud cover during active storms.
3. **Pixel-Level Limits:** Error overlays on unseen validation tiles show that pixel-level Random Forests still miss thin river channels (`S1`) and turbid/sediment-heavy river sections (`S2`), motivating spatial deep learning models (such as U-Net) next.

---

## 6. Files Included

- [`random_forest_baseline.ipynb`](./random_forest_baseline.ipynb) — Executed notebook with split verification, feature extraction, tuning results, ROC curves, confusion matrices, and prediction overlays.
- [`splits.csv`](./splits.csv) — Event-level train/val/test assignments across all 24,277 tiles (`0` event overlap).
- [`rf_tuning_results.csv`](./rf_tuning_results.csv) — All 12 hyperparameter tuning runs across Sentinel-1 and Sentinel-2.
- [`rf_validation_comparison.csv`](./rf_validation_comparison.csv) — Summary comparison of the two winning validation models.
- [`models/rf_sentinel1.joblib`](./models/rf_sentinel1.joblib) — Saved best Sentinel-1 Random Forest (`3.31 MB`).
- [`models/rf_sentinel2.joblib`](./models/rf_sentinel2.joblib) — Saved best Sentinel-2 Random Forest (`2.96 MB`).
