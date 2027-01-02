# FloodMapper Workspace — `AKIB2005`

Individual contributor workspace for **DisasterLens — FloodMapper** using the [STURM-Flood](https://zenodo.org/records/12748983) dataset (`128 × 128` GeoTIFF tiles at `10 m` resolution).

**Completed Task:** Issue `#124` (Issue 6: *Build and Train the U-Net*)

---

## Dataset & Label Mapping

- **Original Dataset (Zenodo):** [STURM-Flood](https://zenodo.org/records/12748983) (`Dataset.zip`, MD5 `0e4172e74a4cf2e4c608c14d1588d1d9`, `3.99 GB`, `24,277` matched image/mask pairs across `60` Copernicus EMS flood events).
- **Reference Paper:** Notarangelo, N., Wirion, C., & van Winsen, F. (2025). *STURM-Flood: a curated dataset for deep learning-based flood extent mapping leveraging Sentinel-1 and Sentinel-2 imagery*. *Big Earth Data* (DOI: `10.1080/20964471.2025.2458714`).
- **Raw data excluded:** Neither `Dataset.zip` nor extracted GeoTIFFs are committed to this repository.

### Binary Target Mapping & NoData Handling
- **Positive (`1`):** `mask == 1` (active floodwater only).
- **Negative (`0`):** `mask ∈ {0, 2, 3, 4, 5}` (dry land and permanent water bodies).
- **Ignored (`valid_mask = 0`):** `mask == 99` (NoData), unexpected labels outside `{0..5}`, non-finite image values (`NaN`/`Inf`), and all-zero sensor pixels are strictly excluded from loss computation, gradients, normalization statistics, and evaluation metrics.

---

## Leakage-Free Event-Disjoint Splits (`splits.csv`)

Generated deterministically (`seed = 42`) by [`create_splits.py`](./create_splits.py), grouping strictly by Copernicus EMS activation code (`ems_code`) across both sensors so cross-sensor tiles from the same flood event stay together. Assertions verify **zero shared events** across `train`, `val`, and `test`.

| Split | Sentinel-1 | Sentinel-2 | Total Tiles | Share | EMS Events |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 15,122 | 1,872 | 16,994 | 70.0% | 26 |
| `val` | 3,240 | 401 | 3,641 | 15.0% | 17 |
| `test` *(untouched)* | 3,240 | 402 | 3,642 | 15.0% | 17 |

The `test` split was **never loaded or inspected** during standardization, training, or checkpoint selection.

---

## U-Net Implementation (`unet_flood_segmentation.ipynb`)

### 1. Approach & Preprocessing
- **Separate Sensor Models:** Sentinel-1 (`2` SAR channels: `VV`, `VH`) and Sentinel-2 (`9` optical bands: `B02–B12`) are trained independently with sensor-specific normalization stats stored inside each `.pt` checkpoint.
- **Train-Only Standardization:** Per-channel `mean` and `std` are computed strictly over valid pixels in `train`, standardized and clipped to `[-10, 10]`, and zeroed at invalid locations.
- **Augmentation (`train` only):** Random D4 spatial symmetries (horizontal flip, vertical flip, 90° rotations) applied identically to image, raw mask, and valid mask.

### 2. Architecture (`FloodUNet`)
- **4-Level Encoder:** `24 → 48 → 96 → 192` channels (`MaxPool2d(2)` downsampling) with a `384`-channel bottleneck (`8 × 8` feature map for `128 × 128` input).
- **Blocks & Regularization:** Each stage uses two `3 × 3` `Conv2d` (`bias=False`) + `BatchNorm2d` + `ReLU` layers, with `Dropout2d(0.10)` in encoder/decoder level 4 and `Dropout2d(0.20)` in the bottleneck.
- **Decoder:** Bilinear `2×` upsampling → `1 × 1` channel projection → skip-connection concatenation (avoids transposed-conv checkerboard artifacts) → `1 × 1` logit head.
- **Parameter Counts:** `4,073,737` (Sentinel-1, `in_channels=2`) and `4,075,249` (Sentinel-2, `in_channels=9`).

### 3. NoData-Masked Loss & Verification
- **Loss (`MaskedBCEDiceLoss`):** `0.5 × Masked Pos-Weighted BCE + 0.5 × Masked Soft Dice`, computed in `float32` for AMP stability.
- **Unit Test Results (verified in notebook):**
  - Loss delta under extreme perturbation (`logit = 999.0`) on `class 99` pixels: **`0.00e+00`**
  - Max `|gradient|` at `class 99` pixels: **`0.00e+00`**
  - Confusion matrix invariance when `class 99` predictions change: **`True`**

### 4. Training Configuration
- **Framework / Hardware:** `PyTorch 2.16.0+cu132`, mixed precision (`AMP`), `NVIDIA GeForce RTX 4060 Laptop GPU`
- **Optimizer & Schedule:** `AdamW(lr=5e-4, weight_decay=1e-4)` + `CosineAnnealingLR(eta_min=1e-6)`, gradient norm clipping (`1.0`), `seed = 42`
- **Sentinel-1:** `20` epochs, `batch_size = 64`, `pos_weight = 2.7326` (from `26.79%` train flood rate), `843.6s`
- **Sentinel-2:** `35` epochs, `batch_size = 32`, `pos_weight = 2.8405` (from `26.04%` train flood rate), `291.4s`
- **Model Selection:** Best checkpoint saved strictly by global **validation IoU** at fixed threshold `0.5`.

---

## Validation Results (Test Set Untouched)

| Sensor | Train / Val Tiles | Train / Val Flood % | Best Epoch | Val IoU | Val F1 | Precision | Recall | Accuracy | Ckpt Size | Reload `|ΔIoU|` |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | 15,122 / 3,240 | 26.79% / 6.87% | 19 / 20 | **0.1470** | 0.2563 | 0.1878 | 0.4038 | 0.8390 | 15.60 MB | `0.00e+00` |
| **Sentinel-2 (Optical)** | 1,872 / 401 | 26.04% / 23.65% | 2 / 35 | **0.6266** | **0.7705** | **0.7737** | **0.7673** | **0.8919** | 15.60 MB | `0.00e+00` |

### Observations & Error Analysis
- **Strong Optical Generalization (Sentinel-2):** Train (`26.04%`) and validation (`23.65%`) flood prevalence are well aligned, yielding balanced precision (`0.7737`) and recall (`0.7673`) with **`0.6266` validation IoU**. Validation IoU peaked early at epoch `2` and declined toward `~0.49` afterward while training loss kept dropping (`0.54 → 0.41`), showing why best-IoU checkpointing prevents overfitting to training events. Qualitative overlays show crisp flood boundaries (`EMSR554` IoU `0.69`, `EMSR416` IoU `0.56`) alongside expected permanent-water false positives (`EMSR496` lake boundary).
- **Severe Cross-Event Prior Shift & Speckle (Sentinel-1):** Despite training on `15,122` SAR tiles across `21` events, the `13` disjoint validation events contain only **`6.87%`** active flood pixels vs. **`26.79%`** in `train` (**`3.90×` shift**). Combined with 2-band SAR speckle and `pos_weight=2.7326` calibrated for the higher training rate, global validation shows `6,371,789` false positives vs. `1,472,943` true positives (`Precision=0.1878`, `IoU=0.1470`). On clearly imaged flood tiles (e.g., `EMSR324`, IoU `0.82`), the model captures the flood region cleanly.
- **Exact Checkpoint Verification:** Both saved checkpoints were reloaded from disk and reproduced their recorded validation IoU with **`0.00e+00` difference**.

### Next Steps / Limitations
- Explore **event-stratified** or **flood-ratio-aware** splitting (keeping events disjoint) to reduce S1 train/val prevalence skew.
- Evaluate post-hoc threshold calibration on validation, speckle filtering / spatial texture features for S1, and stronger regularization / focal loss / data augmentation for S2.
- Run final untouched `test`-set evaluation and compare against RF/SVM baselines in follow-up work.

---

## Visual Results

- **Training Curves:** [`plots/unet_training_curves.png`](./plots/unet_training_curves.png)
- **Sentinel-1 Validation Flood Maps:** [`plots/unet_sentinel1_predictions.png`](./plots/unet_sentinel1_predictions.png)
- **Sentinel-2 Validation Flood Maps:** [`plots/unet_sentinel2_predictions.png`](./plots/unet_sentinel2_predictions.png)

---

## Workspace Structure

```text
Flood-Mapping/AKIB2005/
├── create_splits.py                    # Deterministic 70:15:15 event-disjoint splitter
├── splits.csv                          # 24,277 matched tiles across 60 EMS events
├── unet_flood_segmentation.ipynb       # Executed end-to-end U-Net notebook (Issue #124)
├── flood_mapping.ipynb                 # Initial workspace setup notebook
├── models/
│   ├── unet_sentinel1_best.pt          # Best S1 checkpoint + train stats (15.60 MB)
│   └── unet_sentinel2_best.pt          # Best S2 checkpoint + train stats (15.60 MB)
├── plots/
│   ├── unet_training_curves.png        # Loss, Val IoU, Precision/Recall/F1 curves
│   ├── unet_sentinel1_predictions.png  # S1 qualitative flood maps & error overlays
│   └── unet_sentinel2_predictions.png  # S2 qualitative flood maps & error overlays
├── unet_training_history.csv           # Per-epoch metrics for both sensors
├── unet_validation_comparison.csv      # Concise validation summary table
├── unet_validation_summary.json        # Full hyperparameters, stats & confusion counts
└── README.md                           # Documentation & observations
```

---

## Reproduction

1. Download and extract [STURM-Flood](https://zenodo.org/records/12748983) (`Dataset.zip`) locally (default path: `<repo_root>/data/sturm-flood/Dataset/`, or set `STURM_FLOOD_DIR`).
2. Install dependencies into a Python environment:
   ```bash
   pip install torch rasterio numpy pandas matplotlib scikit-learn jupyter nbconvert
   ```
3. (Optional) Regenerate event-disjoint splits:
   ```bash
   python Flood-Mapping/AKIB2005/create_splits.py --data-dir data/sturm-flood/Dataset --out Flood-Mapping/AKIB2005/splits.csv
   ```
4. Execute `Flood-Mapping/AKIB2005/unet_flood_segmentation.ipynb` from top to bottom (reuses `splits.csv`, runs the `class 99` unit test, trains both sensors, verifies reloaded checkpoints, and saves all plots/logs).
