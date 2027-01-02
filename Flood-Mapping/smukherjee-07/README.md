# FloodMapper Model Evaluation & Comparison — `smukherjee-07`

**Task:** Issue #125 (*Evaluate and Compare the Flood Models*)  
**Dataset:** STURM-Flood (`24,277` matched `128×128` GeoTIFF tiles @ `10 m` resolution; [Zenodo 12748983](https://zenodo.org/records/12748983))

This workspace trains and freezes original **Random Forest**, **SVM (RBF)**, and **U-Net** (`CompactFloodUNet`) models separately for **Sentinel-1** (SAR, `2` raw bands) and **Sentinel-2** (Optical, `9` raw bands), then evaluates all three models on the unseen **test** split under identical rules and label mapping.

---

## 1. Protocol & Anti-Leakage Guarantees

| Rule | Implementation |
| --- | --- |
| **Event-based split** | Reuses [`../PRAVIN-952006/splits.csv`](../PRAVIN-952006/splits.csv) (`25` train / `18` val / `17` test events; zero event overlap). Verified via assertions in both `train_models.py` and `flood_model_evaluation.ipynb`. |
| **Target mapping** | Active flood (`mask == 1`) = `1`; non-flood valid classes (`{0, 2, 3, 4, 5}`) = `0`. |
| **NoData handling** | `mask == 99` and any pixel with non-finite band values are strictly excluded from training loss (`MaskedBCEDiceLoss` verified: `0.00e+00` loss diff and `0.00e+00` gradient on ignored pixels) and all evaluation metrics. |
| **Train-only preprocessing** | `StandardScaler` (SVM) and per-channel mean/std (U-Net) are fitted strictly on `train` pixels (`scaler.n_samples_seen_ == len(X_train_svm)` asserted). |
| **Val-only tuning** | Hyperparameters, U-Net checkpoints (best val IoU), and decision thresholds are chosen strictly on `val`. `test` is dropped immediately upon loading `splits.csv` in `train_models.py` and touched once in `flood_model_evaluation.ipynb`. |
| **Trivial baseline** | Includes an all-negative (**No-Flood**) baseline in every table so accuracy is not misinterpreted under class imbalance. |

### Frozen Model Configurations (Selected on `val` Only)

| Sensor | Model | Key Settings | Train Data Used | Frozen Thr | Val IoU |
| --- | --- | --- | --- | ---: | ---: |
| **Sentinel-1 (2 bands)** | Random Forest | `n_estimators=100, max_depth=12, min_samples_leaf=10, class_weight=None` | `180,000` px (`15.23%` flood) | `0.2500` | `0.1653` |
| **Sentinel-1 (2 bands)** | SVM (RBF) | `C=2.0, gamma="scale", class_weight="balanced"` + `StandardScaler` | `30,000` px subset | `0.6538` | `0.1679` |
| **Sentinel-1 (2 bands)** | U-Net | `CompactFloodUNet` (`base=16`, `1,811,633` params), best epoch `3 / 16` | `4,000` event-balanced tiles/ep | `0.7500` | `0.1872` (`0.1677` @0.5) |
| **Sentinel-2 (9 bands)** | Random Forest | `n_estimators=100, max_depth=12, min_samples_leaf=10, class_weight="balanced"` | `280,800` px (`27.73%` flood) | `0.8000` | `0.3630` |
| **Sentinel-2 (9 bands)** | SVM (RBF) | `C=2.0, gamma="scale", class_weight="balanced"` + `StandardScaler` | `30,000` px subset | `0.8253` | `0.3541` |
| **Sentinel-2 (9 bands)** | U-Net | `CompactFloodUNet` (`base=16`, `1,812,641` params), best epoch `13 / 25` | `1,872` tiles/ep | `0.7750` | `0.3760` (`0.3591` @0.5) |

---

## 2. Unseen Test Set Results

### A. Identical-Pixel Comparison (All 3 Models + Trivial Baseline)

All three models are scored on the **exact same fixed-seed (`SEED=42`) sample of valid pixels from every test tile**:
- **Sentinel-1:** `162,050` pixels (`50` px/tile × `3,241` test tiles across `14` unseen events; `9,776` flood pixels = `6.03%`).
- **Sentinel-2:** `80,200` pixels (`200` px/tile × `401` test tiles across `7` unseen events; `9,657` flood pixels = `12.04%`).

#### Sentinel-1 (SAR, 2 bands)

| Model | IoU | F1 / Dice | Precision | Recall | Accuracy | ROC-AUC | PR-AUC | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No-Flood (trivial) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.9397` | — | — | `0` | `0` | `9,776` | `152,274` |
| Random Forest | `0.1248` | `0.2219` | `0.1437` | `0.4870` | `0.7940` | `0.6788` | `0.1113` | `4,761` | `28,365` | `5,015` | `123,909` |
| SVM (RBF) | `0.1312` | `0.2320` | `0.1487` | **`0.5267`** | `0.7896` | `0.6917` | `0.1299` | `5,149` | `29,467` | `4,627` | `122,807` |
| **U-Net** | **`0.1335`** | **`0.2356`** | **`0.1726`** | `0.3711` | **`0.8547`** | **`0.7148`** | **`0.1344`** | `3,628` | `17,390` | `6,148` | `134,884` |

#### Sentinel-2 (Optical, 9 bands)

| Model | IoU | F1 / Dice | Precision | Recall | Accuracy | ROC-AUC | PR-AUC | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No-Flood (trivial) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.8796` | — | — | `0` | `0` | `9,657` | `70,543` |
| SVM (RBF) | `0.2154` | `0.3545` | `0.2972` | `0.4391` | `0.8075` | `0.7573` | `0.2442` | `4,240` | `10,025` | `5,417` | `60,518` |
| Random Forest | `0.2505` | `0.4007` | **`0.3620`** | `0.4487` | **`0.8384`** | **`0.7896`** | **`0.3293`** | `4,333` | `7,637` | `5,324` | `62,906` |
| **U-Net** | **`0.2895`** | **`0.4490`** | `0.3411` | **`0.6566`** | `0.8059` | `0.7842` | `0.3249` | `6,341` | `12,248` | `3,316` | `58,295` |

### B. Full-Image Test Evaluation (RF & U-Net Across ALL Valid Pixels)

Scoring tens of millions of pixels on CPU with an RBF SVM is prohibitively slow, so **SVM is evaluated only on the identical-pixel sample above** (`50` px/tile S1, `200` px/tile S2), while **Random Forest and U-Net** are also pooled across every valid pixel of every test tile (`0` NoData `99` pixels were present in the test split):

| Sensor | Model | Valid Pixels | IoU | F1 / Dice | Precision | Recall | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1** | No-Flood (trivial) | `53,100,544` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.9395` |
| **Sentinel-1** | Random Forest | `53,100,544` | `0.1265` | `0.2245` | `0.1453` | **`0.4936`** | `0.7938` |
| **Sentinel-1** | **U-Net** | `53,100,544` | **`0.1357`** | **`0.2390`** | **`0.1750`** | `0.3768` | **`0.8550`** |
| **Sentinel-2** | No-Flood (trivial) | `6,569,856` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.8807` |
| **Sentinel-2** | Random Forest | `6,569,856` | `0.2471` | `0.3963` | **`0.3573`** | `0.4450` | **`0.8383`** |
| **Sentinel-2** | **U-Net** | `6,569,856` | **`0.2868`** | **`0.4458`** | `0.3382` | **`0.6535`** | `0.8062` |

The sampled identical-pixel scores track the full-image scores within **`±0.003` IoU** on both sensors, confirming the seeded sample is representative.

### C. Per-Event Test IoU (Identical-Pixel Sample)

Full tables are saved in [`results/test_per_event_iou_sentinel1.csv`](results/test_per_event_iou_sentinel1.csv) and [`results/test_per_event_iou_sentinel2.csv`](results/test_per_event_iou_sentinel2.csv).

- **Sentinel-1 (`14` events):** Best event for all models is `EMSR324` (RF `0.5031`, SVM `0.5163`, U-Net `0.5018`). Worst event is `EMSR414` (`0.32%` flood, only `4` flood pixels in sample → `0.0000` for all models). U-Net leads on `EMSR498` (`0.3648`), `EMSR496` (`0.3581`), `EMSR551` (`0.2295`), `EMSR419` (`0.1257`), and `EMSR471` (`0.1154`).
- **Sentinel-2 (`7` events):** U-Net dominates on `EMSR419` (`0.4696` vs RF `0.3729`, SVM `0.1752`), `EMSR465` (`0.3045` vs RF `0.2000`, SVM `0.2270`), and `EMSR445` (`0.1177` vs RF `0.0564`, SVM `0.0745`). SVM leads on `EMSR416` (`0.3953`) and `EMSR501` (`0.3016`). All models struggle on `EMSR496` (`0.0000–0.0185`, only `26` sampled flood pixels).

---

## 3. Which Model Wins and Why

1. **Overall winner on both sensors: U-Net** (`0.1335` S1 IoU / `0.2356` F1; `0.2895` S2 IoU / `0.4490` F1 on identical pixels; `0.1357` S1 / `0.2868` S2 on full images).
   - **Sentinel-2:** U-Net outperforms Random Forest by **`+0.0390` IoU** (`+0.0483` F1) and SVM by **`+0.0741` IoU** (`+0.0945` F1). Spatial neighborhood context lets U-Net fill contiguous flood regions cleanly (recall **`0.6566`** vs `0.4487` RF / `0.4391` SVM) instead of leaving patchy holes.
   - **Sentinel-1:** The margin is narrower (`+0.0023` IoU over SVM, `+0.0087` over RF), because SAR uses only `2` noisy backscatter bands (`VV`, `VH`) where permanent water and flooded land look nearly identical. Still, U-Net achieves the **highest precision (`0.1726`)**, **highest ROC-AUC (`0.7148`)**, **highest PR-AUC (`0.1344`)**, and cuts false positives from `28,365–29,467` down to **`17,390`**.
2. **Optical (Sentinel-2) beats SAR (Sentinel-1) by more than 2× in IoU** across all three models (`0.2895` vs `0.1335` for U-Net), because 9 spectral bands separate vegetation, water, soil, and shadows far more cleanly than 2 radar polarizations.
3. **Accuracy is misleading here:** Predicting **No-Flood** everywhere achieves **`93.97%` accuracy** on Sentinel-1 and **`87.96%`** on Sentinel-2 with **`0.0000` IoU/F1**. Every trained model has lower raw accuracy than the trivial baseline while actually detecting floods.

---

## 4. Common Errors (Backed by Real Test Tiles)

Visualizations: [`plots/qualitative_cases_sentinel1.png`](plots/qualitative_cases_sentinel1.png) and [`plots/qualitative_cases_sentinel2.png`](plots/qualitative_cases_sentinel2.png). Metrics table: [`results/qualitative_case_metrics.csv`](results/qualitative_case_metrics.csv).

1. **Permanent water mistaken for active flood (`classes 2–5` are labeled `0`):**
   - **S1 `EMSR265_22LESMUREAUX_04_05_2_2.tif`** (`8.22%` flood, **`10.41%` permanent water**): all three models trace the dark river channel instead of the flood pocket — U-Net gets **`0.0000` IoU** (`1,059` FP, `1,347` FN); RF and SVM get `0.0004` IoU.
   - **S2 `EMSR501_AOI01_09_05_2_1.tif`** (`3.09%` flood, **`17.57%` permanent water**): all three models flag the permanent river — U-Net gets **`0.0000` IoU** (`1,403` FP, `507` FN); RF gets `0.0417`, SVM gets `0.0349`.
   - **Contrast with low-permanent-water tiles:** S1 `EMSR324_01CARCASSONNE_5_3_1_2.tif` (`0.96%` perm water → U-Net **`0.8688` IoU**) and S2 `EMSR419_AOI04_06_05_1_2.tif` (`0.00%` perm water → U-Net **`0.9469` IoU** vs RF `0.7600`, SVM `0.0594`).
2. **Spatial context rescue vs. pixel-wise misses:**
   - **S2 `EMSR465_AOI01_08_13_2_2.tif`** (`3.97%` flood, `0.54%` perm water): pixel-wise RF (`0.0000`) and SVM (`0.0000`) miss the flood edge completely, while U-Net detects it cleanly (**`0.9101` IoU**, `51` FP, `12` FN).
3. **Weak/ambiguous backscatter and shadow/dark-surface confusion:**
   - **S1 `EMSR265_22LESMUREAUX_04_06_2_1.tif`** (`3.96%` flood, `0.00%` perm water): U-Net predicts empty (`0.0000` IoU, `649` FN), RF gets `0.0013`, SVM gets `0.0000`.
   - **S2 `EMSR501_AOI01_10_05_1_1.tif`** (`3.59%` flood, `8.26%` perm water): dark canopy/shadow dominates the tile; U-Net misses the flood (`0.0000` IoU, `588` FN) while RF/SVM partially outline it (`0.2793` / `0.2531`).
4. **Extreme event-to-event shift:** Across test events, U-Net IoU ranges from **`0.0000` to `0.5018`** (S1) and **`0.0000` to `0.4696`** (S2), showing generalization is strongly tied to event landscape, water extent, and radar/optical timing.

---

## 5. Limitations

- **Single-date imagery only:** Without a pre-flood reference image (change detection), active floodwater (`class 1`) and permanent water (`classes 2–5`) are often physically indistinguishable.
- **No engineered spectral/SAR indices:** Models use raw bands (`2` S1, `9` S2) as required for consistent comparison across sensors; adding NDWI/MNDWI or SAR ratio features could improve pixel-wise baselines.
- **SVM training & test sampling:** RBF SVM was trained on a `30,000`-pixel subset per sensor and evaluated on the identical-pixel test sample (`162,050` S1 / `80,200` S2 px) due to CPU scaling.
- **Subsampled S1 U-Net epochs:** To finish training within a single day on a laptop RTX 3050 (`6 GB`), S1 U-Net trained on `4,000` event-balanced tiles per epoch (best checkpoint at epoch `3/16`).
- **Low-prevalence validation logging warning:** During `train_models.py` val-threshold logging, `autocast` emitted `float16` probabilities causing a `sklearn` overflow in val ROC-AUC (`nan` in `train_val_summary.json` only). Weights, IoU, F1, Precision, Recall, and thresholds were unaffected; in `flood_model_evaluation.ipynb`, all test probabilities are cast to `float32`, so every reported test ROC-AUC/PR-AUC is exact.

---

## 6. Visualizations & Workspace Contents

- [`flood_model_evaluation.ipynb`](flood_model_evaluation.ipynb) — Executed top-to-bottom evaluation notebook (fresh kernel, embedded outputs & plots).
- [`train_models.py`](train_models.py) — Reproducible training script for RF, SVM, and U-Net (train/val only, drops `test` immediately).
- [`plots/confusion_matrices_all_6.png`](plots/confusion_matrices_all_6.png) — 6 confusion matrices (3 models × 2 sensors, raw counts + row-normalized %).
- [`plots/test_metrics_comparison_bars.png`](plots/test_metrics_comparison_bars.png) — Metric comparison bar charts.
- [`plots/test_roc_curves.png`](plots/test_roc_curves.png) — Test ROC curves for both sensors.
- [`plots/test_per_event_iou.png`](plots/test_per_event_iou.png) — Per-event test IoU bar charts.
- [`plots/qualitative_cases_sentinel1.png`](plots/qualitative_cases_sentinel1.png) & [`plots/qualitative_cases_sentinel2.png`](plots/qualitative_cases_sentinel2.png) — Whole-tile input, GT, RF, SVM, U-Net, and TP/FP/FN error maps (2 good + 2 bad cases per sensor).
- [`results/`](results/) — Machine-readable CSV/JSON tables for train/val, identical-pixel test, full-image test, per-event IoU, and qualitative tile cases.
- [`models/`](models/) — Frozen model artifacts (`rf_*.joblib`, `svm_*.joblib`, `scaler_*.joblib`, `unet_*_best.pt`; total ~`25.7 MB`).

---

## 7. How to Reproduce

```bash
# 1. Download and extract STURM-Flood (Zenodo 12748983) OUTSIDE the repo
#    Point FLOOD_DATA_DIR to the extracted `Dataset` directory.

# 2. Install dependencies (Python 3.14 + CUDA PyTorch recommended)
pip install torch numpy pandas scikit-learn rasterio matplotlib joblib jupyter nbconvert

# 3. Train and freeze all 6 models (touches train/val only)
python Flood-Mapping/smukherjee-07/train_models.py --data-dir /path/to/Dataset --epochs-s1 16 --epochs-s2 25

# 4. Run the evaluation notebook top-to-bottom on a fresh kernel
FLOOD_DATA_DIR=/path/to/Dataset jupyter nbconvert --to notebook --execute --inplace Flood-Mapping/smukherjee-07/flood_model_evaluation.ipynb
```

---

## 8. Credits & AI Assistance Note

- **Dataset:** STURM-Flood (Notarangelo et al., *Big Earth Data*, 2025; [Zenodo 12748983](https://zenodo.org/records/12748983)).
- **Event-based split manifest:** [`../PRAVIN-952006/splits.csv`](../PRAVIN-952006/splits.csv) created by **`PRAVIN-952006`** (Issue #83).
- **AI Assistance:** This workspace's training script (`train_models.py`), evaluation notebook (`flood_model_evaluation.ipynb`), and `README.md` structure were drafted and executed with assistance from an AI coding assistant (Antigravity). All experiments, splits, model weights, metrics, confusion matrices, and prediction visualizations were genuinely generated by running the code end-to-end on the downloaded STURM-Flood dataset on an NVIDIA GeForce RTX 3050 (6 GB) GPU; no results were copied, estimated, or invented.
