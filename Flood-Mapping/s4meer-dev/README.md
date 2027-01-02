# FloodMapper Workspace — `s4meer-dev`

**Contributor:** Sameer ([@s4meer-dev](https://github.com/s4meer-dev))  
**Current Task:** Issue `#7` (`#125` — *Evaluate and Compare the Flood Models*)

---

## Dataset & Problem Framing

All experiments use the **STURM-Flood** Sentinel-1 / Sentinel-2 flood mapping dataset (`128 × 128` tiles at 10 m resolution) referenced in [`Flood-Mapping/README.md`](../README.md):

- **Kaggle Mirror:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo – STURM-Flood Dataset](https://zenodo.org/records/12748983)

### Target Definition & NoData Handling
- **Positive class (`1`):** `mask == 1` (active floodwater only).
- **Negative class (`0`):** `{0, 2, 3, 4, 5}` (dry land `0` plus permanent water bodies `2–5`: rivers, open water, reservoirs, lakes).
- **Ignored pixels:** `mask == 99` (NoData), non-finite values (`NaN` / `Inf`), and all-zero sensor pixels are excluded from training, loss computation, and evaluation.

---

## Leakage-Free Event Splits (`splits.csv`)

Tiles are partitioned strictly by flood event (`ems_code`) across all `24,277` tiles (`60` events total), with **zero shared events** between `train`, `val`, and `test`:

| Split | Events | Total Tiles | Sentinel-1 Tiles | Sentinel-2 Tiles | Flood % (Class 1) | Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | 33 | 16,964 | 15,165 | 1,799 | 21.70% | Model fitting & train-only stats |
| `val` | 7 | 3,734 | 3,337 | 397 | 25.43% | Hyperparameter & checkpoint selection |
| `test` | 20 | 3,579 | 3,100 | 479 | 12.91% | **Final unseen evaluation only** |

---

## Final Test Evaluation & Model Comparison (`model_evaluation.ipynb`)

### Evaluation Setup & Consistency
- **Same target & splits across all models:** Random Forest (`rf_sentinel1.joblib`, `rf_sentinel2.joblib`), RBF SVM (`svm_sentinel1.joblib`, `svm_sentinel2.joblib` + train-fitted `StandardScaler`), and U-Net (`unet_sentinel1_best.pt`, `unet_sentinel2_best.pt`) are all trained for `mask == 1` active floodwater using the exact same `train` / `val` splits.
- **Matched-pixel comparison across all 3,579 test tiles:** All three models are scored on the **exact same valid pixel coordinates** (`310,000` pixels across `3,100` Sentinel-1 tiles; `143,700` pixels across `479` Sentinel-2 tiles) with `mask == 99` strictly excluded.
- **Full-tile cross-verification:** Random Forest and U-Net are additionally verified across **100% of valid test pixels** (`50,790,400` Sentinel-1 pixels; `7,847,296` Sentinel-2 pixels), matching the matched-pixel scores within `0.001` IoU.

### Test Set Results (Unseen Flood Events)

| Sensor | Model | Accuracy | Precision | Recall | Specificity | F1 Score | IoU | ROC-AUC | PR-AUC | Speed (ms/tile) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | Random Forest | **0.7577** | **0.2755** | 0.6106 | **0.7781** | 0.3797 | 0.2343 | 0.7376 | 0.2291 | 55.19 ms |
| **Sentinel-1 (SAR)** | SVM (RBF) | 0.7132 | 0.2640 | **0.7620** | 0.7065 | **0.3922** | **0.2439** | 0.7609 | **0.2834** | 2,203.22 ms |
| **Sentinel-1 (SAR)** | U-Net (PyTorch) | 0.7357 | 0.2657 | 0.6675 | 0.7451 | 0.3801 | 0.2347 | **0.7636** | 0.2333 | **3.10 ms** |
| **Sentinel-2 (Optical)** | Random Forest | 0.7971 | 0.4612 | 0.8442 | 0.7870 | 0.5965 | 0.4250 | 0.8625 | 0.4871 | 55.54 ms |
| **Sentinel-2 (Optical)** | SVM (RBF) | 0.8275 | 0.5086 | **0.8525** | 0.8221 | **0.6371** | **0.4675** | **0.8866** | 0.5438 | 2,187.13 ms |
| **Sentinel-2 (Optical)** | U-Net (PyTorch) | **0.8301** | **0.5152** | 0.7373 | **0.8501** | 0.6066 | 0.4353 | 0.8839 | **0.5904** | **3.69 ms** |

**100% Full-Tile Verification (RF vs. U-Net):**
- **Sentinel-1 (`50,790,400` valid px):** Random Forest `IoU = 0.2355` (`F1 = 0.3812`) vs. U-Net `IoU = 0.2365` (`F1 = 0.3826`).
- **Sentinel-2 (`7,847,296` valid px):** Random Forest `IoU = 0.4252` (`F1 = 0.5967`) vs. U-Net `IoU = 0.4362` (`F1 = 0.6074`).

---

### Key Observations: Model Strengths & Limitations

1. **Sentinel-2 consistently outperforms Sentinel-1 across all three models:**
   - Optical spectral bands plus water indices (`NDWI`, `MNDWI`, `NDVI`) separate floodwater from land far more cleanly (`0.4250–0.4675` IoU, `0.8625–0.8866` ROC-AUC) than noisy single-date SAR backscatter (`0.2343–0.2439` IoU, `0.7376–0.7636` ROC-AUC). However, Sentinel-1 remains essential under heavy cloud cover where optical imagery fails.
2. **Precision/Specificity vs. Recall trade-off between SVM and U-Net:**
   - **SVM (RBF)** achieved the highest recall (`0.7620` S1, `0.8525` S2), giving it the highest hard-threshold IoU on the test split (`0.2439` S1, `0.4675` S2). Its drawback is **extreme inference latency** (`~2.2–2.7 s` per `128 × 128` tile across 12 CPU threads due to ~5,000 support vectors) and noisy pixel-level borders.
   - **U-Net (PyTorch)** achieved the highest **Accuracy (`0.8301`)**, **Precision (`0.5152`)**, **Specificity (`0.8501`)**, and **PR-AUC (`0.5904`)** on Sentinel-2, the highest **ROC-AUC (`0.7636`)** on Sentinel-1, and runs at **`3.10–3.69 ms/tile`** on GPU (**~600–700× faster** than RBF SVM) with smooth, spatially coherent flood masks.
   - **Random Forest** sits cleanly in the middle—fast to train, compact (`~4.1–4.5 MB`), and competitive on dry-land precision (`9.4%` dry-land FPR on S1), though its predictions show visible salt-and-pepper speckle on heterogeneous SAR scenes.

---

### Common Errors & Failure Analysis

1. **Permanent Water (`classes 2–5`) Confusion is the #1 Source of False Positives:**
   - Breaking down false positives separately on **Dry Land (`class 0`)** vs. **Permanent Water (`classes 2–5`: rivers, lakes, reservoirs)** reveals why precision drops on unseen events:
     - **Sentinel-1 Dry Land FPR:** RF `9.4%`, U-Net `12.1%`, SVM `13.9%` — **Permanent Water FPR:** RF `75.1%`, U-Net `80.8%`, SVM `93.1%`.
     - **Sentinel-2 Dry Land FPR:** U-Net `10.8%`, SVM `13.5%`, RF `17.2%` — **Permanent Water FPR:** U-Net `80.7%`, SVM `85.8%`, RF `86.2%`.
   - With single-date imagery alone (no pre-flood reference image or permanent water layer), rivers and lakes look physically identical to active floodwater. U-Net has the lowest dry-land and permanent-water FPR on Sentinel-2 (`10.8%` / `80.7%`), and visibly suppresses river false alarms on scenes like `EMSR471`.
2. **Test Set Class-Prevalence Shift (`val` 25.43% → `test` 12.91% flood):**
   - Because floodwater is roughly half as common in the `test` split as in `val` (and several test events such as `EMSR460` at `0.33%` and `EMSR471` at `1.20%` have sparse floodwater), false positives on dry land/rivers penalize IoU and Precision much more heavily than on validation.
3. **Hard Events (`ems_code`):**
   - Large, clear riverine floods like `EMSR554` (`32.44%` flood, S2 IoU `0.63–0.73`) and `EMSR424` (`21–23%` flood, S1 IoU `0.36–0.41`, S2 IoU `0.42–0.46`) score well across all models, whereas sparse or SAR-shadow-heavy events like `EMSR460`, `EMSR518`, and `EMSR438` (`<5%` flood or dominated by permanent water) remain challenging without pre-flood baselines.

---

### Evaluation Visuals
- [`plots/eval_metrics_comparison.png`](./plots/eval_metrics_comparison.png) — Side-by-side test metrics for Random Forest, SVM, and U-Net across both sensors.
- [`plots/eval_confusion_matrices.png`](./plots/eval_confusion_matrices.png) — Normalized (%) and raw-count confusion matrices for all 6 sensor × model pairs.
- [`plots/eval_roc_pr_curves.png`](./plots/eval_roc_pr_curves.png) — Overlaid ROC and Precision-Recall curves on the unseen test split.
- [`plots/eval_error_breakdown.png`](./plots/eval_error_breakdown.png) — False positive breakdown: Dry Land (`class 0`) vs. Permanent Water (`classes 2–5`).
- [`plots/eval_per_event_iou.png`](./plots/eval_per_event_iou.png) — Per-event IoU comparison across unseen test `ems_code` activations.
- [`plots/eval_qualitative_s1.png`](./plots/eval_qualitative_s1.png) & [`plots/eval_qualitative_s2.png`](./plots/eval_qualitative_s2.png) — Full-tile prediction-vs-ground-truth maps for all 3 models on Sentinel-1 and Sentinel-2 test scenes.

---

## Workspace Contents

- [`model_evaluation.ipynb`](./model_evaluation.ipynb) — Complete executed evaluation and comparison notebook for Issue `#7` (`#125`).
- [`test_evaluation_metrics.csv`](./test_evaluation_metrics.csv), [`test_full_tile_verification.csv`](./test_full_tile_verification.csv), [`test_per_event_metrics.csv`](./test_per_event_metrics.csv) — Logged test metrics, 100%-pixel cross-checks, and per-event scores.
- [`unet_segmentation.ipynb`](./unet_segmentation.ipynb), [`unet_training_history.csv`](./unet_training_history.csv), [`unet_validation_comparison.csv`](./unet_validation_comparison.csv) — U-Net training notebook and logs (Issue `#6` / `#124`).
- [`svm_baseline.ipynb`](./svm_baseline.ipynb), [`svm_tuning_results.csv`](./svm_tuning_results.csv), [`svm_validation_comparison.csv`](./svm_validation_comparison.csv) — SVM baseline notebook and logs (Issue `#5` / `#113`).
- [`splits.csv`](./splits.csv) — Leakage-free event-based train/val/test split manifest (`24,277` tiles across `60` events).
- [`models/`](./models/) — Trained models for all 3 families (`rf_*.joblib`, `svm_*.joblib`, `scaler_*.joblib`, `unet_*_best.pt`).
- [`plots/`](./plots/) — All test evaluation, confusion matrix, ROC/PR, error analysis, and qualitative overlay figures.
- [`flood_mapping.ipynb`](./flood_mapping.ipynb) — Initial workspace setup notebook from Issue `#1`.
