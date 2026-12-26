# FloodMapper — SVM Baseline (`SriRamkunamsetty`)

## Issue #5 (`#113`) — Train the SVM Baseline (Sentinel-1 & Sentinel-2)

- **Contributor:** `@SriRamkunamsetty`
- **Issue:** [opencodeiiita/DisasterLens#113](https://github.com/opencodeiiita/DisasterLens/issues/113)
- **Dataset:** STURM-Flood ([Zenodo Record 12748983](https://zenodo.org/records/12748983) / [Kaggle](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping))
- **Event Splits:** Reuses the verified event-disjoint `70:15:15` split manifest (`../parvarh26/splits.csv`, `RANDOM_SEED = 42`). Pairwise event overlap is strictly zero (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`), and the **`test` split is never read, scaled, or touched**.

## Approach & Settings

1. **Leakage-Free Pixel Sampling (matching Issue #4):**
   - **Train:** class-stratified capped sampling (`<= 600` valid pixels/tile: up to `300` water + `300` non-water).
   - **Validation:** uniform random sampling (`<= 2,500` valid pixels/tile) to preserve natural unseen-event class prevalence.
   - **NoData Exclusion:** masks out `mask == 99`, `mask.nodata`, S1 `(VV == 0.0 & VH == 0.0)`, and non-finite pixel values prior to feature engineering.
   - **Binary Target:** official STURM-Flood water convention (`mask > 0`), while also reporting `Class 1` (flooded areas) recall separately.

   | Sensor | Split | Tiles | EMS Events | Sampled Pixels | Water % (`> 0`) | Flood-Only % (`Class 1`) |
   | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
   | **Sentinel-1 (SAR)** | `train` | 145 | 29 | 83,300 | 49.63% | 22.22% |
   | **Sentinel-1 (SAR)** | `val` | 36 | 9 | 90,000 | 19.36% | 10.94% |
   | **Sentinel-2 (Optical)** | `train` | 60 | 12 | 35,302 | 49.01% | 31.17% |
   | **Sentinel-2 (Optical)** | `val` | 28 | 7 | 70,000 | 20.80% | 20.08% |

2. **Feature Engineering:**
   - **Sentinel-1 (SAR, 5 features):** `VV`, `VH`, `VV_minus_VH`, `VH_over_VV`, `SAR_mag`.
   - **Sentinel-2 (Optical, 12 features):** `B2`, `B3`, `B4`, `B5`, `B6`, `B7`, `B8`, `B11`, `B12`, plus bounded signed `NDWI`, `MNDWI`, and `NDVI` (using `|b_i| + |b_j| + 1e-6` denominators for numerical stability on pre-normalized tiles).

3. **Strict Training-Only Feature Scaling (`StandardScaler`):**
   - Separate `StandardScaler` objects for Sentinel-1 and Sentinel-2 are fitted **exclusively on training pixels** (`fit_transform(X_train)`). Validation pixels are transformed only via `transform(X_val)`.
   - Verified numerically: training features are standardized to `mean = 0, std = 1`, while unseen validation events intentionally retain distribution shift (e.g., Sentinel-1 `VV`: `val_scaled_mean = -0.275, std = 2.003`; Sentinel-2 `B11`: `val_scaled_mean = +0.794, std = 1.101`).

4. **Hyperparameter Tuning & Reproducibility:**
   - Deterministic `10,000`-pixel training subsample (`RANDOM_SEED = 42`, `max_iter = 5000`, `cache_size = 512`) for fast, bounded RBF/linear `SVC` tuning across 10 scaled configurations (`kernel ∈ {linear, rbf}`, `C ∈ {0.1, 0.5, 1.0, 3.0, 10.0}`, `gamma ∈ {"scale", 0.1}`, `class_weight ∈ {None, "balanced"}`) plus 1 unscaled `RBF C=1.0` ablation per sensor.
   - Best model per sensor selected by **Validation F1**, followed by PR-curve decision threshold analysis and round-trip `joblib` reload parity verification.

## Validation Results

### Best Tuned SVM Models (Default Margin Threshold `decision_function >= 0.0`)

| Sensor | Best Config | Support Vectors | Val Accuracy | Val Precision | Val Recall | Val F1 | Val IoU | Val ROC-AUC | Val PR-AUC | Class-1 Recall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | `rbf`, `C=1.0`, `gamma=0.1`, `cw=None` | 6,011 | 0.8833 | 0.6804 | 0.7494 | **0.7132** | **0.5543** | 0.8616 | **0.6953** | 0.7423 |
| **Sentinel-2 (Optical)** | `linear`, `C=0.1`, `cw=None` | 5,898 | **0.8988** | **0.7491** | **0.7721** | **0.7604** | **0.6134** | **0.8651** | 0.6541 | **0.7832** |

### Threshold-Tuned Validation F1 (PR Curve)

| Sensor | Optimal Margin Threshold | Tuned F1 | Tuned Precision | Tuned Recall |
| :--- | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | `0.4792` | **0.7328** | 0.7830 | 0.6886 |
| **Sentinel-2 (Optical)** | `0.1628` | **0.7648** | 0.7836 | 0.7468 |

### Unscaled vs. Scaled Ablation (`SVC(kernel='rbf', C=1.0, gamma='scale')` vs. Best Scaled SVM)

| Sensor | Unscaled F1 | Best Scaled F1 | Δ F1 | Unscaled IoU | Best Scaled IoU | Δ IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | 0.6240 | **0.7132** | **+0.0892** | 0.4535 | **0.5543** | **+0.1008** |
| **Sentinel-2 (Optical)** | 0.5438 | **0.7604** | **+0.2166** | 0.3734 | **0.6134** | **+0.2400** |

## Key Observations

1. **Feature scaling is decisive under unseen-event shifts:** Fitting `StandardScaler` on training data alone improved F1 by **+0.0892** on Sentinel-1 and **+0.2166** on Sentinel-2 (IoU +0.1008 and +0.2400 respectively). Optical bands span much wider raw variance than bounded indices (`NDWI`/`MNDWI`/`NDVI`), so unscaled RBF kernels heavily distort distances across bands.
2. **Stronger regularization generalizes best across unseen flood events:** On both sensors, heavily regularized margins beat higher-complexity settings. For Sentinel-2, `linear` with `C=0.1` (`F1=0.7604`, `IoU=0.6134`) decisively outperformed all RBF configs (best RBF `F1=0.6147`), showing that the engineered spectral indices (`NDWI`, `MNDWI`, `NDVI`) plus normalized bands are largely linearly separable across events. For Sentinel-1, smooth `rbf` (`C=1.0, gamma=0.1`, `F1=0.7132`, `PR-AUC=0.6953`) captured nonlinear VV/VH backscatter interactions.
3. **Stratified train sampling beats `class_weight="balanced"`:** Because stratified per-tile train sampling already balances water to ~49%, adding `class_weight="balanced"` over-penalized non-water pixels and lowered F1 on both sensors (e.g., S1 linear `C=1.0`: `0.4185` vs `C=0.1` un-weighted `0.7021`; S2 RBF `C=1.0`: `0.3755` vs `0.5282`).
4. **Comparison with Issue #4 Random Forest baseline:** Relative to the event-split Random Forest baseline in `../parvarh26/` (S1 `F1=0.6831, IoU=0.5187`; S2 `F1=0.5625, IoU=0.3913`), the properly scaled SVM achieves stronger validation F1 and IoU on both sensors under the same per-tile sampling strategy, while keeping artifacts compact (`152 KB` S1, `324 KB` S2).
5. **Known limitations:** The `max_iter=5000` cap in `SVC` triggers early-stopping warnings on some configs, and pixel-only SVMs still lack spatial context for SAR speckle and narrow stream boundaries—motivating convolutional / U-Net segmentation models next.

## Saved Artifacts & Workspace Structure

- `svm_baseline.ipynb` — Complete reproducible implementation (split leakage checks, sampling, training-only scaling audit, unscaled ablation, 10-config sweep, threshold tuning, ROC/PR/confusion matrices, and qualitative full-tile flood maps).
- `models/svm_sentinel1.joblib` (`152.3 KB`) & `models/scaler_sentinel1.joblib` (`0.5 KB`) — Tuned Sentinel-1 SVM and train-fitted `StandardScaler`.
- `models/svm_sentinel2.joblib` (`324.1 KB`) & `models/scaler_sentinel2.joblib` (`0.7 KB`) — Tuned Sentinel-2 SVM and train-fitted `StandardScaler`.
- `svm_tuning_results.csv` — Full ablation and 10-config hyperparameter tuning logs for both sensors.
- `svm_validation_comparison.csv` — Side-by-side summary metrics table including PR-curve threshold tuning.
- `svm_comparison_summary.json` — Machine-readable metadata, sampling counts, best configs, and metrics.
- `README.md` — Documentation of methodology, settings, results, and observations.

## How to Reproduce

```bash
pip install rasterio scikit-learn pandas numpy matplotlib joblib
export STURM_FLOOD_ROOT="/path/to/STURM-Flood"
jupyter execute Flood-Mapping/SriRamkunamsetty/svm_baseline.ipynb
```
