# FloodMapper Workspace — `s4meer-dev`

**Contributor:** Sameer ([@s4meer-dev](https://github.com/s4meer-dev))  
**Current Task:** Issue `#6` (`#124` — *Build and Train the U-Net*)

---

## Dataset & Problem Framing

All experiments use the **STURM-Flood** Sentinel-1 / Sentinel-2 flood mapping dataset (`128 × 128` tiles at 10 m resolution) referenced in [`Flood-Mapping/README.md`](../README.md):

- **Kaggle Mirror:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo – STURM-Flood Dataset](https://zenodo.org/records/12748983)

### Target Definition & NoData Handling
- **Positive class (`1`):** `mask == 1` (active floodwater only).
- **Negative class (`0`):** `{0, 2, 3, 4, 5}` (dry land and permanent water bodies).
- **Ignored pixels:** `mask == 99` (NoData), non-finite values (`NaN` / `Inf`), and all-zero sensor pixels are masked out in both training loss computation and validation metrics.

---

## Leakage-Free Event Splits (`splits.csv`)

Tiles are partitioned by flood event (`ems_code`) across all `24,277` tiles (`60` events total), with **zero shared events** between `train`, `val`, and `test`. The `test` split stays completely untouched during preprocessing, training, and checkpoint selection.

| Split | Events | Total Tiles | Sentinel-1 Tiles | Sentinel-2 Tiles | Flood % (Class 1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 33 | 16,964 | 15,165 | 1,799 | 21.70% |
| `val` | 7 | 3,734 | 3,337 | 397 | 25.43% |
| `test` | 20 | 3,579 | 3,100 | 479 | 12.91% |

---

## Deep Learning: U-Net Segmentation (`unet_segmentation.ipynb`)

### 1. Approach & Preprocessing
- **Separate Sensor Models:** Sentinel-1 (`2` SAR channels: `VV`, `VH`) and Sentinel-2 (`9` optical bands: `B02`–`B12`) have distinct physical modalities and band counts, so each sensor has its own dedicated `FloodUNet` model and normalization statistics.
- **Train-Only Standardization:** Per-channel `mean` and `std` are computed strictly from valid pixels in `train`, standardized and clipped to `[-10, 10]` to guard against extreme reflectance spikes, and zeroed at invalid locations. The saved statistics are stored inside each `.pt` checkpoint.
- **Spatial Augmentation (`train` only):** Random horizontal flips, vertical flips, and `90°` rotations (D4 symmetries) are applied identically to inputs, targets, and valid masks.

### 2. Architecture (`FloodUNet`)
- **4-Level Encoder:** Channels progress `32 → 64 → 128 → 256` with a `512`-channel bottleneck (`8 × 8` spatial resolution). Each stage uses two `3 × 3` `Conv2d` (`bias=False`) + `BatchNorm2d` + `ReLU` layers, with `Dropout2d` (`0.075` in encoder-4/decoder-4, `0.15` in bottleneck) to curb overfitting.
- **Decoder & Skip Connections:** Bilinear `2×` upsampling followed by a `1 × 1` projection and skip-connection concatenation (`256 → 128 → 64 → 32`), avoiding transposed-convolution checkerboard artifacts.
- **Parameter Count:** `7,240,033` (Sentinel-1, `in_channels=2`) and `7,242,049` (Sentinel-2, `in_channels=9`).

### 3. NoData-Masked Loss & Training Settings
- **Loss Function (`MaskedBCEDiceLoss`):** `0.5 × Masked Pos-Weighted BCE (pos_weight=2.5) + 0.5 × Masked Soft Dice`. Both terms multiply pixel maps by `valid_mask` (`mask != 99` and finite/non-zero), verified via a unit test showing `0.00e+00` loss change and `0.00e+00` gradient at `class 99` locations.
- **Optimizer & Schedule:** `AdamW(lr=5e-4, weight_decay=1e-4)` with `CosineAnnealingLR(eta_min=1e-6)`, gradient norm clipping (`1.0`), `SEED = 42`, and mixed precision (`AMP`) on an `NVIDIA GeForce RTX 4050 Laptop GPU`.
- **Training Budget:** `20` epochs (`batch_size=64`) for Sentinel-1; `35` epochs (`batch_size=32`) for Sentinel-2.
- **Checkpointing:** Best model per sensor saved strictly on highest global validation IoU (`models/unet_sentinel1_best.pt`, `models/unet_sentinel2_best.pt`).

### 4. Validation Results & Comparison with SVM Baseline

| Sensor | Model | Best Epoch | Accuracy | Precision | Recall | F1 Score | IoU | ROC-AUC |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | SVM (RBF Baseline) | — | 0.7463 | 0.5129 | **0.8105** | 0.6283 | 0.4580 | 0.8282 |
| **Sentinel-1 (SAR)** | **U-Net (PyTorch)** | 10 / 20 | **0.7969** | **0.5941** | 0.7352 | **0.6572** | **0.4894** | **0.8593** |
| **Sentinel-2 (Optical)** | SVM (RBF Baseline) | — | 0.8401 | 0.5123 | 0.7031 | 0.5927 | 0.4212 | 0.8643 |
| **Sentinel-2 (Optical)** | **U-Net (PyTorch)** | 12 / 35 | **0.9100** | **0.7145** | **0.7593** | **0.7362** | **0.5826** | **0.9189** |

### Observations
- **Multi-scale spatial context helps most on optical imagery:** Sentinel-2 U-Net jumped by **+0.1614 IoU** (`0.4212 → 0.5826`) and **+0.1435 F1** (`0.5927 → 0.7362`) over the pixel-wise RBF SVM, cleanly separating flooded fields from shadows and dark surfaces using spatial neighborhood structure.
- **Noise suppression on SAR backscatter:** On Sentinel-1, U-Net raised validation IoU (`0.4580 → 0.4894`), precision (`0.5129 → 0.5941`), and accuracy (`0.7463 → 0.7969`), trading a small amount of raw recall for much cleaner, contiguous flood boundaries with fewer isolated speckle false positives.
- **Balancing class imbalance (`pos_weight=2.5`):** Because active floodwater makes up ~`21.7%` of training pixels, weighting positive pixels in masked BCE alongside Soft Dice kept precision and recall well balanced at the standard `0.5` probability threshold.
- **Best-IoU checkpoint selection is critical:** Sentinel-2 (`1,799` train tiles across `33` events, `397` val tiles across `7` events) peaks at epoch `12` (`0.5826` IoU) before oscillating and overfitting to training events in later epochs, making validation-IoU checkpointing essential.

### U-Net Visuals
- [`plots/unet_training_curves.png`](./plots/unet_training_curves.png) — Train/validation loss, IoU, and F1 curves across epochs with best-IoU checkpoints marked.
- [`plots/unet_vs_svm_comparison.png`](./plots/unet_vs_svm_comparison.png) — Side-by-side validation metric comparison against the SVM baseline.
- [`plots/unet_qualitative_overlays.png`](./plots/unet_qualitative_overlays.png) — Qualitative flood probability, binary prediction, and TP/FP/FN error maps on unseen validation events.

---

## SVM Baseline Summary (`svm_baseline.ipynb`)

1. Balanced stratified training sampling (`8,000` training pixels per sensor) and full-tile unstratified validation sampling (`200,220` S1 pixels; `119,100` S2 pixels) with `9` SAR features (`S1`) and `15` optical/spectral features (`S2`).
2. `StandardScaler` fitted strictly on training pixels; `SVC(kernel='rbf', C=0.1, gamma='scale')` selected on validation F1/IoU.
3. Saved models, scalers, and plots reside under `models/`, `plots/`, `svm_tuning_results.csv`, and `svm_validation_comparison.csv`.

---

## Workspace Contents

- [`unet_segmentation.ipynb`](./unet_segmentation.ipynb) — End-to-end executed Jupyter notebook for Sentinel-1 and Sentinel-2 U-Net training, validation, and visualization.
- [`unet_training_history.csv`](./unet_training_history.csv) — Epoch-by-epoch training and validation metrics for both sensors.
- [`unet_validation_comparison.csv`](./unet_validation_comparison.csv) — Final validation metrics and checkpoint metadata for both U-Net models.
- [`svm_baseline.ipynb`](./svm_baseline.ipynb) — Executed Jupyter notebook from Issue `#113` (SVM baseline).
- [`splits.csv`](./splits.csv) — Leakage-free event-based train/val/test split manifest (`24,277` tiles across `60` events).
- [`models/`](./models/) — Saved U-Net checkpoints (`unet_sentinel1_best.pt`, `unet_sentinel2_best.pt`) and SVM/scaler artifacts.
- [`plots/`](./plots/) — U-Net training curves, model comparison charts, qualitative overlays, and SVM baseline plots.
- [`flood_mapping.ipynb`](./flood_mapping.ipynb) — Initial workspace setup notebook from Issue `#1`.
