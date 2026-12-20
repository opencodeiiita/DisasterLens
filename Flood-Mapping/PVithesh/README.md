# FloodMapper Workspace ΓÇö PVithesh

## Overview
This workspace contains my experiments and notebooks for the **DisasterLens ΓÇö FloodMapper** module, focused on detecting and mapping flooded regions from Sentinel-1 SAR satellite imagery using classical Machine Learning baselines and Deep Learning segmentation models.

## Dataset Sources
All experiments use the official FloodMapper dataset without committing raw rasters or model weights to the repository:

- **Kaggle Mirror:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo ΓÇö Flood Dataset (Record 12748983)](https://zenodo.org/records/12748983)

## Planned Approach
1. **Exploratory Data & Geospatial Inspection:** Load Sentinel-1 GeoTIFF tiles and corresponding flood masks using `rasterio` and `numpy` to inspect band count, spatial dimensions, CRS metadata, NaN/no-data pixels, and class imbalance.
2. **Preprocessing & Feature Engineering:** Normalize SAR backscatter bands (VV/VH), handle missing/invalid values cleanly, and derive pixel/neighborhood features (e.g., VV/VH ratio, difference, and local spatial statistics) to separate permanent water and radar shadows from active flooding.
3. **Classical ML Baseline (Random Forest / SVM):** Train a pixel-level Random Forest classifier with stratified / scene-aware train-validation splits to establish a reproducible benchmark before moving to deeper models.
4. **Deep Learning Segmentation (U-Net):** Train an encoder-decoder segmentation model on multi-channel image patches to capture broader spatial context across riverbanks and floodplains.
5. **Evaluation & Visualization:** Track IoU (Jaccard), Dice / F1-score, Precision, Recall, and confusion matrices, alongside side-by-side plots of SAR inputs, ground-truth masks, and predicted flood overlays.

## Workspace Contents
- `flood_mapping.ipynb` ΓÇö Starter notebook for dataset loading, geospatial inspection, class-distribution analysis, and visualization.
- `README.md` ΓÇö Approach documentation and dataset references.

## Repository Hygiene
- Raw satellite imagery, large datasets, and trained model checkpoints are excluded from version control.

---

# FloodMapper - Random Forest Baseline (`PVithesh`)

## Overview
This workspace establishes reproducible pixel-level **Random Forest** baselines for flood-extent mapping on the **STURM-Flood** dataset, training and tuning separate models for **Sentinel-1 (SAR, 2 bands)** and **Sentinel-2 (Optical, 9 bands)** under strict event-based splits.

Training separate sensor-specific models is necessary because Sentinel-1 and Sentinel-2 capture fundamentally different physical signals (radar backscatter vs. multi-spectral reflectance), have different band dimensions (2 vs. 9 channels), and cover different event footprints across the dataset.

## Dataset & Event-Based Splitting
- **Dataset:** STURM-Flood ([Kaggle Mirror](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping) | [Zenodo Record 12748983](https://zenodo.org/records/12748983))
- **Event Splits:** `Flood-Mapping/PRAVIN-952006/splits.csv` (credit: `PRAVIN-952006`)
- **Total Matched Pairs:** 24,277 tiles (`21,602` Sentinel-1, `2,675` Sentinel-2)
- **Leakage Check:** Verified `0` overlapping `event_id` values across `train`, `val`, and `test`. The `test` split was kept completely untouched throughout sampling, training, and hyperparameter tuning.

## Pixel Sampling Strategy
Rather than sampling pixels uniformly at random across all tiles (which biases the dataset toward flood events with the highest tile counts), tiles were selected using **event-stratified proportional sampling** with a fixed random seed (`42`):

- **Training subset:** up to `900` tiles per sensor, `200` valid pixels per tile (up to `180,000` training pixels per sensor)
- **Validation subset:** up to `300` tiles per sensor, `250` valid pixels per tile (`75,000` validation pixels per sensor)
- **Mask filtering & binarization:** excluded NoData (`99`) and non-finite pixels; mapped class `1` to **Flood (`1`)** and all other valid classes (`0, 2, 3, 4, 5`) to **Non-Flood (`0`)**
- **Natural validation balance preserved:** validation pixels were never oversampled or rebalanced, keeping validation metrics faithful to real-world class imbalance (`6.78%` flood pixels in Sentinel-1 validation; `9.12%` flood pixels in Sentinel-2 validation)

## Hyperparameter Tuning & Best Models
Six Random Forest configurations were evaluated per sensor on the validation split, varying `n_estimators` (`100â€“200`), `max_depth` (`10â€“18`), `min_samples_leaf` (`4â€“8`), and `class_weight` (`None`, `balanced`, `balanced_subsample`), with `max_features="sqrt"` and selection by **Validation Flood F1-Score**. Full per-configuration logs are saved in `rf_tuning_results.csv`.

### Validation Comparison (Best Model per Sensor)

| Sensor | Best Config | Hyperparameters | Accuracy | Precision | Recall | F1-Score | IoU (Jaccard) | PR-AUC | Train Time | Model Size |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sentinel-1 (SAR, 2 bands)** | `rf_d10_leaf5_none` | `n_estimators=100, max_depth=10, min_samples_leaf=5, class_weight=None` | 0.8542 | 0.2180 | 0.4453 | 0.2927 | 0.1715 | 0.1700 | 12.26 s | 2.70 MB |
| **Sentinel-2 (Optical, 9 bands)** | `rf_d10_leaf5_none` | `n_estimators=100, max_depth=10, min_samples_leaf=5, class_weight=None` | 0.9204 | 0.5727 | 0.5027 | 0.5354 | 0.3656 | 0.5162 | 23.19 s | 3.17 MB |

### Validation Confusion Matrices (`75,000` sampled pixels each)
- **Sentinel-1:** `TN = 61,802 (88.4%)`, `FP = 8,116 (11.6%)`, `FN = 2,819 (55.5%)`, `TP = 2,263 (44.5%)`
- **Sentinel-2:** `TN = 65,590 (96.2%)`, `FP = 2,567 (3.8%)`, `FN = 3,403 (49.7%)`, `TP = 3,440 (50.3%)`

## Key Observations
1. **Optical multi-band richness beats 2-band SAR at pixel level:** Sentinel-2 achieved nearly **2x the F1-Score** (`0.5354` vs. `0.2927`), **2.1x the IoU** (`0.3656` vs. `0.1715`), and **3x the PR-AUC** (`0.5162` vs. `0.1700`). With only two SAR backscatter channels and no spatial neighborhood context, Sentinel-1 struggles to separate floodwater from smooth dry surfaces, radar shadows, and permanent waterâ€”resulting in an `11.6%` non-flood false-positive rate and low precision (`0.2180`).
2. **Shallower, unweighted trees generalized best to unseen events:** For both sensors, `rf_d10_leaf5_none` (`max_depth=10`, `min_samples_leaf=5`, `class_weight=None`) outperformed deeper trees (`max_depth=14/18`) and balanced class weights on event-disjoint validation tiles. Deeper trees overfit event-specific backscatter/reflectance distributions, while `balanced` weighting sharply inflated false positives under the ~7â€“9% flood prevalence, hurting overall F1 and IoU.
3. **Band importance aligns with water physics:** On Sentinel-1, both polarizations contributed substantially (`Band 1 ~ 0.59`, `Band 2 ~ 0.41`). On Sentinel-2, `Band 8` carried the highest Gini importance (`~0.31`), followed by `Band 1 (~0.17)`, `Band 7 (~0.15)`, and `Band 2 (~0.12)`, reflecting strong infrared water absorption relative to land and vegetation.
4. **Why spatial models come next:** Because pixel-wise Random Forests classify every pixel independently, predicted maps exhibit speckled false positives and broken flood boundaries. Moving to spatial architectures (e.g., U-Net) or adding local spatial/textural features and water indices (such as NDWI/MNDWI for Sentinel-2 and VV/VH ratios for Sentinel-1) is the clear next stepâ€”especially for Sentinel-1, which remains indispensable during cloud-covered storm events.

## Workspace Files
- `random_forest_baseline.ipynb` â€” End-to-end training, tuning, evaluation, and visualization notebook (with outputs).
- `sentinel1_rf.joblib` â€” Best tuned Sentinel-1 Random Forest model (`joblib`, `compress=3`, 2.70 MB).
- `sentinel2_rf.joblib` â€” Best tuned Sentinel-2 Random Forest model (`joblib`, `compress=3`, 3.17 MB).
- `rf_tuning_results.csv` â€” Full validation metrics across all tuned configurations for both sensors.
- `rf_validation_comparison.csv` â€” Side-by-side summary of the best Sentinel-1 and Sentinel-2 models.
- `README.md` â€” Methodology, sampling settings, validation comparison, and analysis.

## Repository Hygiene
Raw GeoTIFF imagery and large dataset archives are excluded from version control. Only the reproducible notebook, compact compressed `.joblib` baseline models, evaluation CSVs, and documentation are committed.

