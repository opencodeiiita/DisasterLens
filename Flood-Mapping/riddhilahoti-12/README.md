# FloodMapper | Satellite-Based Flood Detection and Segmentation

**An Experimental Machine Learning and Deep Learning Approach to Flood Inundation Mapping**

**Contributor:** `riddhilahoti-12`  
**Parent Project:** [DisasterLens](https://github.com/opencodeiiita/DisasterLens)  
**Contribution:** Individual Contributor Workspace  
**Issue:** [#1 – Create Individual Contributor Workspace for FloodMapper](https://github.com/opencodeiiita/DisasterLens/issues/1)

---

## 1. Project Overview

FloodMapper explores the application of machine learning, deep learning, and satellite remote sensing for detecting and delineating flood-affected regions.

Floods are dynamic natural disasters that can rapidly alter the geographical distribution of water. Identifying inundated regions accurately is essential for disaster assessment, emergency response, infrastructure protection, and recovery planning.

This contribution aims to develop an experimental workflow that processes satellite imagery, identifies flood-affected pixels, generates flood extent masks, and evaluates model performance across different geographical regions and imaging conditions.

The primary focus is on **pixel-level flood segmentation**, with additional investigation into change detection using pre-event and post-event imagery.

## 2. Problem Statement

Traditional flood mapping often requires manual interpretation of satellite imagery and reference information. This can become challenging when large geographical regions must be assessed quickly.

Automated flood mapping introduces several technical challenges:

- Distinguishing floodwater from permanent water bodies.
- Identifying inundated regions under different land-cover conditions.
- Handling cloud cover and variations in satellite acquisition conditions.
- Processing differences between Synthetic Aperture Radar (SAR) and optical imagery.
- Producing accurate pixel-level flood boundaries.
- Ensuring models generalize to flood events and geographical regions not encountered during training.

**Research objective:**

To investigate whether machine learning and deep learning models can reliably identify flood-affected regions from satellite imagery while maintaining performance across different flood events and geographical conditions.

## 3. Dataset Selection and Research Sources

The experiments will use complementary datasets and national geospatial resources rather than depending on a single imagery source.

Each dataset has a distinct role in the experimental workflow. Differences in sensor characteristics, spatial resolution, image formats, and annotation schemes will be considered before combining or comparing their results.

### 3.1 Primary Dataset – Copernicus-Bench Flood-S1 (TACO)

**Data source:** [Copernicus-Bench Flood-S1 (TACO) – Hugging Face](https://huggingface.co/datasets/isp-uv-es/copernicus-bench-flood-s1-taco)

TACO provides Sentinel-1 SAR observations, elevation information, and flood-related annotations for flood mapping research.

**Key characteristics:**

- Contains pre-event and post-event Sentinel-1 observations.
- Provides VV and VH polarization information.
- Includes Digital Elevation Model (DEM) data.
- Provides flood-related labels and validity masks.
- Distinguishes permanent water from floodwater.

**Purpose in FloodMapper:**

This will be the primary dataset for developing and evaluating the initial machine-learning and deep-learning models.

Its temporal SAR observations will also support experiments involving pre-event and post-event change detection.

### 3.2 Independent Validation Dataset – STURM-Flood

**Data source:** [STURM-Flood – Zenodo](https://zenodo.org/records/12748983)

STURM-Flood provides satellite imagery and water masks covering multiple flood events.

**Key characteristics:**

- Contains Sentinel-1 and Sentinel-2 imagery.
- Includes 128 × 128 pixel tiles.
- Provides water-related reference masks.
- Covers multiple geographical regions and flood events.

**Purpose in FloodMapper:**

This dataset will be investigated as an independent evaluation resource to examine model generalization across different flood events and satellite observations.

Its water-mask definitions will be checked before comparing results directly with TACO flood labels.

### 3.3 Urban Flood Benchmark – UrbanSARFloods

**Data source:** [UrbanSARFloods – GitHub](https://github.com/jie666-6/UrbanSARFloods)  
**Research paper:** [UrbanSARFloods – CVPR Workshop](https://doi.org/10.1109/CVPRW63382.2024.00047)

UrbanSARFloods is a Sentinel-1-based dataset designed for studying flood mapping in urban and open areas.

**Key characteristics:**

- Contains multi-temporal SAR information.
- Includes intensity and interferometric coherence features.
- Provides urban and open-area flood annotations.
- Supports investigation of flood mapping in complex environments.

**Purpose in FloodMapper:**

This dataset will be used for optional urban flood segmentation and advanced change-detection experiments.

Its larger storage requirements make it a secondary research resource rather than the initial training dataset.

### 3.4 Indian Flood Case Studies – India EOS-RS Flood Maps

**Data source:** [India EOS-RS Flood Proxy Maps](https://yashveeeeeeer.github.io/india-geodata/datasets/env-flood-proxies/)

This resource provides satellite-derived flood proxy maps for selected Indian flood events.

**Key characteristics:**

- Includes selected Indian flood-event references.
- Provides geospatial flood-map products.
- Supports regional flood visualization and analysis.

**Purpose in FloodMapper:**

This resource will support Indian flood-event case studies and geographical visualization.

It will not be treated as a primary supervised training dataset because the available flood-map products are not a complete collection of paired satellite imagery and ground-truth masks.

### 3.5 National Disaster-Management Reference – NDEM

**Official portal:** [National Database for Emergency Management (NDEM)](http://ndem.nrsc.gov.in/#/)  
**Organization:** [National Remote Sensing Centre (NRSC), ISRO](https://www.nrsc.gov.in/)

The National Database for Emergency Management (NDEM) is a national geospatial initiative supporting disaster preparedness, assessment, and emergency response in India.

**Purpose in FloodMapper:**

- Provide an official Indian disaster-management reference.
- Understand the application of satellite-derived geospatial information in disaster response.
- Explore the relevance of flood mapping outputs to Indian disaster-management workflows.

NDEM will be treated as a national reference resource, not as a directly downloadable model-training dataset. Any data usage will follow applicable access conditions and permissions.

### 3.6 Dataset Usage Strategy

| Dataset / Resource | Imagery / Information | Intended role |
|---|---|---|
| TACO | Sentinel-1 SAR, DEM | Primary training and evaluation |
| STURM-Flood | Sentinel-1 and Sentinel-2 | Independent validation |
| UrbanSARFloods | Multi-temporal Sentinel-1 SAR | Urban flood and change-detection experiments |
| India EOS-RS | Indian flood-map products | Regional case studies |
| NDEM | National geospatial disaster information | Official national reference |

**Important considerations:**

- Dataset formats and label definitions will be inspected before preprocessing.
- Training and testing partitions will be designed to avoid geographical and event-level data leakage.
- SAR and optical datasets will initially be evaluated separately.
- Cross-dataset evaluation will only be performed when input features, spatial alignment, and annotation definitions are sufficiently compatible.
- Large datasets and downloaded imagery archives will not be committed to the repository.

## 4. Proposed Technical Methodology

The development process will follow a structured experimental pipeline.

### Stage 1 – Dataset Exploration

- Inspect image dimensions, bands, data types, and spatial metadata.
- Understand the available flood annotations and label definitions.
- Visualize representative images and corresponding masks.
- Identify missing values, invalid pixels, and class imbalance.
- Examine geographical and event-level dataset distribution.

TACO will be the primary dataset for initial exploration. STURM-Flood and UrbanSARFloods will be examined for additional evaluation and experimental opportunities.

### Stage 2 – Satellite Image Preprocessing

- Load satellite imagery using suitable image and geospatial libraries.
- Handle different image formats and spectral bands.
- Apply appropriate normalization and preprocessing.
- Align imagery with corresponding reference masks.
- Prepare image tiles or patches where required.
- Create training, validation, and testing partitions.

SAR and optical imagery will use sensor-appropriate preprocessing rather than assuming identical input characteristics.

### Stage 3 – Traditional Machine Learning Baselines

Traditional ML models will establish a reference point for evaluating the benefits of deep learning.

**Random Forest**

- Extract relevant spectral, backscatter, and texture features.
- Perform pixel-level or patch-level classification.
- Establish a baseline for flood and non-flood identification.

**Support Vector Machine (SVM)**

- Investigate feature-based classification.
- Compare performance with Random Forest on manageable subsets.
- Examine the effect of different feature representations.

TACO will be used for initial baseline experiments, with additional evaluation on compatible subsets of STURM-Flood and UrbanSARFloods where appropriate.

### Stage 4 – Deep Learning-Based Flood Segmentation

Deep learning will be the primary modelling approach because the objective requires spatially detailed flood predictions.

**A. U-Net – Primary Architecture**

U-Net is an encoder-decoder segmentation architecture with skip connections.

Planned experiments:

- Train a baseline U-Net.
- Generate pixel-level flood predictions.
- Evaluate its ability to identify irregular flood boundaries.
- Compare predictions against reference masks.

TACO will be the primary training dataset, while STURM-Flood will support independent evaluation.

**B. U-Net with ResNet34 Encoder – Improved Architecture**

A ResNet34 encoder will be investigated as a feature-extraction component for U-Net.

Planned experiments:

- Explore pretrained encoder weights where appropriate.
- Compare convergence and segmentation performance.
- Evaluate whether richer feature extraction improves results over baseline U-Net.

**C. DeepLabV3+ – Comparative Architecture**

DeepLabV3+ will be investigated as an alternative semantic-segmentation architecture.

Its multi-scale feature extraction capabilities make it useful for studying flood regions with varying spatial structures.

The architecture will be compared against U-Net using consistent evaluation criteria. UrbanSARFloods may additionally support experiments involving urban and open-area flood regions.

### Stage 5 – Advanced Change Detection

**Siamese U-Net / Pre-event and Post-event Change Detection**

Flooding can be understood as a change in surface conditions between pre-event and post-event imagery.

An advanced experimental direction is to investigate a Siamese network that processes paired images and learns their differences.

The intended objectives are:

- Identify newly inundated regions.
- Reduce confusion between permanent water and floodwater.
- Explore change-based flood segmentation.
- Investigate the usefulness of paired satellite observations.

TACO will be the primary resource for this experiment because it provides pre-event and post-event SAR observations. UrbanSARFloods will be explored as an additional resource for temporal SAR change analysis.

This experiment will depend on the availability of compatible pre-event and post-event imagery and suitable reference annotations.

## 5. Proposed Experimental Comparison

The experiments will be organized progressively rather than implementing every architecture simultaneously.

| Experiment | Model | Purpose |
|---|---|---|
| 1 | Random Forest | Traditional ML baseline |
| 2 | SVM | Additional ML comparison |
| 3 | U-Net | Primary segmentation baseline |
| 4 | U-Net + ResNet34 | Improved feature extraction |
| 5 | DeepLabV3+ | Alternative segmentation architecture |
| 6 | Siamese U-Net | Advanced change detection |

The initial experiments will use a manageable subset of TACO. STURM-Flood will support independent evaluation, while UrbanSARFloods will be considered for urban flood and advanced temporal experiments.

India EOS-RS and NDEM will provide supporting regional and national references.

More computationally intensive experiments will be introduced only after establishing reliable baselines.

## 6. Evaluation Methodology

Model performance will be assessed using metrics suitable for imbalanced pixel-level segmentation tasks.

| Metric | Purpose |
|---|---|
| Precision | Measures the proportion of predicted flood pixels that are correct |
| Recall | Measures the proportion of actual flood pixels detected |
| F1-score | Balances precision and recall |
| Dice Coefficient | Measures overlap between predicted and reference masks |
| Intersection over Union (IoU) | Measures spatial overlap between predicted and actual flood regions |
| Confusion Matrix | Identifies classification errors |

In addition to numerical evaluation, visual comparisons will be performed using:

- Original satellite imagery.
- Ground-truth flood masks.
- Predicted flood masks.
- Overlay visualizations.
- False-positive and false-negative regions.

Evaluation will prioritize event-level or geographical separation where possible to provide a more realistic assessment of generalization.

Cross-dataset comparisons will account for differences in sensor characteristics, spatial resolution, and label definitions.

## 7. Key Research Challenges

The following challenges will be considered throughout experimentation.

**Permanent Water vs. Floodwater:** Existing rivers and lakes can be incorrectly classified as newly inundated regions.

**Cloud Cover:** Optical satellite imagery can be affected by clouds and atmospheric conditions.

**Class Imbalance:** Flood pixels may represent only a small proportion of the total image.

**Sensor Differences:** SAR and optical imagery have different physical characteristics and require different preprocessing strategies.

**Geographical Generalization:** A model trained in one region may not perform equally well in another.

**Annotation Quality:** Reference flood masks may contain uncertainty, missing labels, or inconsistent boundaries.

**Temporal Compatibility:** Pre-event and post-event observations must be sufficiently compatible for meaningful change detection.

**Computational Constraints:** Large satellite imagery datasets and segmentation models require careful memory and compute management.

## 8. Technology Stack

| Category | Tools and Libraries |
|---|---|
| Programming | Python |
| Experimentation | Google Colab / Jupyter Notebook |
| Numerical Computing | NumPy |
| Data Analysis | Pandas |
| Visualization | Matplotlib |
| Image Processing | OpenCV |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Segmentation | Torchvision / segmentation-models-pytorch |
| Geospatial Processing | Rasterio, GeoPandas |
| Satellite Data | Sentinel-1 and Sentinel-2 imagery |

Google Colab will be the primary experimentation environment, with GPU acceleration used when available.

The final library selection will depend on dataset formats and implementation requirements.

## 9. Expected Outcomes

The intended outcomes of this contribution are:

1. A documented and reproducible satellite-image exploration workflow.
2. A preprocessing pipeline for flood-related imagery.
3. Traditional ML baselines for flood classification.
4. Deep learning models for pixel-level flood segmentation.
5. Comparative evaluation of different segmentation architectures.
6. Investigation of pre-event and post-event change detection.
7. Visualizations of predicted flood-affected regions.
8. Investigation of cross-event and cross-region generalization.
9. Indian flood-event case-study references and visualizations.
10. Documentation of experimental observations, limitations, and future improvements.

These are planned research and development outcomes. Results will be reported only after the corresponding experiments have been implemented and evaluated.

## 10. Repository Structure

```text
Flood-Mapping/
└── riddhilahoti-12/
    ├── README.md
    └── flood_mapping_exploration.ipynb
```

The Jupyter Notebook will contain dataset inspection, preprocessing, exploratory visualizations, and subsequent model experiments.

Large datasets, downloaded imagery archives, checkpoints, and trained model weights will remain outside the Git repository.

## 11. Current Progress

| Component | Status |
|---|---|
| Individual contributor workspace | Completed |
| Initial research and dataset identification | Completed |
| Dataset acquisition and inspection | Pending |
| Exploratory data analysis | Pending |
| Image preprocessing | Pending |
| Traditional ML baselines | Pending |
| U-Net implementation | Pending |
| Comparative segmentation experiments | Pending |
| Change-detection experiments | Planned |
| Evaluation and visualization | Pending |

## 12. References

1. [Copernicus-Bench Flood-S1 (TACO) – Dataset](https://huggingface.co/datasets/isp-uv-es/copernicus-bench-flood-s1-taco)
2. [STURM-Flood – Dataset](https://zenodo.org/records/12748983)
3. [STURM-Flood – Research Paper](https://doi.org/10.1080/20964471.2025.2458714)
4. [UrbanSARFloods – Dataset Repository](https://github.com/jie666-6/UrbanSARFloods)
5. [UrbanSARFloods – Research Paper](https://doi.org/10.1109/CVPRW63382.2024.00047)
6. [India EOS-RS Flood Proxy Maps](https://yashveeeeeeer.github.io/india-geodata/datasets/env-flood-proxies/)
7. [National Database for Emergency Management (NDEM)](http://ndem.nrsc.gov.in/#/)
8. [National Remote Sensing Centre (NRSC)](https://www.nrsc.gov.in/)
9. [ISRO](https://www.isro.gov.in/)
10. [DisasterLens – Parent Repository](https://github.com/opencodeiiita/DisasterLens)

---

*This workspace represents an independent experimental contribution to the DisasterLens FloodMapper initiative. The proposed methodology and model selection will be refined based on dataset suitability, experimental findings, and computational feasibility.*

---

## 13. Issue #124 (Issue #6) — U-Net Flood Segmentation (Sentinel-1 & Sentinel-2)

- **Notebook:** [`unet_segmentation.ipynb`](./unet_segmentation.ipynb) (executed end-to-end with `PyTorch 2.16.0+cpu`, `RANDOM_SEED = 42`)
- **Split Manifest:** Reuses event-disjoint `70:15:15` splits from [`../parvarh26/splits.csv`](../parvarh26/splits.csv) (`train`/`val` only; `test` split excluded, zero shared `ems_code` events):
  - **Sentinel-1:** `60` train tiles (`29` events) | `25` val tiles (`9` events)
  - **Sentinel-2:** `36` train tiles (`12` events) | `21` val tiles (`7` events)

### Architecture, Loss & Leakage Prevention
- **U-Net Architecture (`UNet`):** 3-level encoder-decoder (`16 -> 32 -> 64 -> 128`) with `Conv2d` + `BatchNorm2d` + `ReLU` double-convolution blocks, `MaxPool2d(2)` downsampling, bilinear upsampling, and skip connections (`in_channels=2` for S1, `9` for S2).
- **Masked Loss (`MaskedBCEDiceLoss`):** `0.5 * MaskedBCEWithLogits + 0.5 * MaskedSoftDice` with `pos_weight` computed strictly from training valid pixels (`5.00` for S1, `2.93` for S2). Pixels with `mask == 99` (NoData), non-finite values, or S1 `(0.0, 0.0)` NoData are **strictly ignored** during both loss and validation IoU computation.
- **Train-Only Normalization:** Per-channel mean and standard deviation are computed exclusively on valid pixels of the training tiles and applied to validation tiles.
- **Training Settings:** `15` epochs, `batch_size = 8`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, random horizontal/vertical flip augmentations on `train`. Best checkpoint saved per sensor by **validation IoU**.

### Actual Validation Results

| Sensor | Best Epoch | Val IoU | Val F1 | Precision | Recall | Accuracy | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Sentinel-1 (SAR)** | 9 | **0.3158** | 0.4800 | 0.3473 | 0.7765 | 0.8997 | `[[349577, 35615], [5454, 18954]]` |
| **Sentinel-2 (Optical)** | 3 | **0.5741** | **0.7295** | **0.6249** | **0.8761** | 0.8359 | `[[211455, 45707], [10765, 76137]]` |

### Observations & Limitations
- **Spatial context helps segmentation:** On Sentinel-2, the U-Net captures spatial water boundaries (`Val IoU = 0.5741`, `Val F1 = 0.7295`, `Recall = 0.8761`), while early stopping at Epoch 3 (via best-IoU checkpointing) prevents overfitting to training events (validation IoU declines from `0.5741` at Epoch 3 to `0.4501` by Epoch 15).
- **Sentinel-1 speckle & class imbalance:** Sentinel-1 reaches `0.7765` recall (`Val IoU = 0.3158` at Epoch 9) with `pos_weight=5.00`, though SAR speckle and lower flood prevalence (`11.03%` train) produce more false positives (`Precision = 0.3473`).
- **Sensor comparison caveat:** Sentinel-1 and Sentinel-2 are evaluated on different validation events/tiles (`9` vs `7` events), and models were trained on a `60`-tile S1 / `36`-tile S2 subset on CPU.

### Saved Artifacts & Reproduction
- **Checkpoints (`models/`):** [`models/unet_sentinel1.pt`](./models/unet_sentinel1.pt) (`1,795.1 KB`) & [`models/unet_sentinel2.pt`](./models/unet_sentinel2.pt) (`1,799.2 KB`)
- **Training Curves (`plots/`):** [`plots/unet_training_curves.png`](./plots/unet_training_curves.png) (`219.9 KB`)
- **To reproduce:** Set `FLOOD_DATA_DIR` to the extracted [STURM-Flood](https://zenodo.org/records/12748983) `Dataset/` folder, install `torch rasterio pandas numpy matplotlib`, and run all cells in [`unet_segmentation.ipynb`](./unet_segmentation.ipynb).

---

## 14. Issue #125 (Issue #7) — Test-Set Evaluation & Model Comparison

- **Notebook:** [`model_evaluation.ipynb`](./model_evaluation.ipynb) (executed end-to-end with `RANDOM_SEED = 42`)
- **Metrics Table:** [`test_metrics_summary.csv`](./test_metrics_summary.csv)
- **Evaluation Protocol:**
  - Strict event-disjoint `train` / `val` / `test` splits from [`../parvarh26/splits.csv`](../parvarh26/splits.csv) (`0` shared `ems_code` events across splits).
  - Consistent label mapping across **Random Forest**, **SVM (`LinearSVC`)**, and **U-Net**: active floodwater (`mask == 1`) = `1`, `{0, 2, 3, 4, 5}` = `0`, with `mask == 99` (NoData), non-finite pixels, and Sentinel-1 `(0.0, 0.0)` NoData **strictly ignored**.
  - Full-tile inference on every valid pixel of `25` Sentinel-1 test tiles (`409,600` px, `9` unseen events, `8.44%` flood) and `21` Sentinel-2 test tiles (`344,064` px, `10` unseen events, `13.88%` flood).

### Test-Set Results Comparison

| Sensor | Model | Accuracy | Precision | Recall | F1 Score | IoU | ROC-AUC | Speed (ms/tile) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1** | Random Forest (`depth=8, None`) | 0.8204 | 0.1691 | 0.2887 | 0.2133 | 0.1194 | **0.6114** | 108.56 |
| **Sentinel-1** | SVM (`LinearSVC C=0.1, None`) | **0.8292** | **0.1726** | 0.2701 | 0.2106 | 0.1177 | 0.6074 | **3.90** |
| **Sentinel-1** | U-Net (`base=16, Epoch 9`) | 0.7704 | 0.1674 | **0.4331** | **0.2415** | **0.1373** | 0.6035 | 60.22 |
| **Sentinel-2** | Random Forest (`depth=8, balanced`) | 0.7481 | 0.2261 | 0.3364 | 0.2704 | 0.1563 | 0.5572 | 140.17 |
| **Sentinel-2** | SVM (`LinearSVC C=1.0, balanced`) | **0.8031** | **0.3634** | **0.5574** | **0.4400** | **0.2820** | **0.7509** | **18.58** |
| **Sentinel-2** | U-Net (`base=16, Epoch 3`) | 0.7786 | 0.3241 | 0.5485 | 0.4075 | 0.2559 | 0.7089 | 71.11 |

### Observations & Common Errors
- **Spatial context vs. limited training data:** On Sentinel-1 (`25` test tiles), **U-Net** achieved the highest `IoU (0.1373)`, `F1 (0.2415)`, and `Recall (0.4331)`, reducing isolated SAR speckle gaps compared to pixel-wise RF/SVM. On Sentinel-2 (`21` test tiles), **SVM** with signed spectral indices (`NDWI`, `MNDWI`, `NDVI`) achieved the strongest `IoU (0.2820)`, `F1 (0.4400)`, and `ROC-AUC (0.7509)`, outperforming the `36`-tile U-Net (`IoU 0.2559`) which overfit slightly to training-event illumination.
- **Inference efficiency:** `LinearSVC` is **15–27× faster** than RF and **4–15× faster** than CPU U-Net (`3.90 ms/tile` on S1, `18.58 ms/tile` on S2).
- **Common error modes:** (1) SAR speckle false positives and dark non-water look-alikes on Sentinel-1; (2) thin flood channels missed by pixel-wise models; (3) domain shift on unseen flood events (`8.44%` / `13.88%` test flood prevalence vs higher training ratios).

### Saved Visualizations & Artifacts
- [`plots/test_metrics_comparison.png`](./plots/test_metrics_comparison.png) — Grouped bar chart of IoU, F1, Precision, Recall, and ROC-AUC.
- [`plots/test_confusion_matrices.png`](./plots/test_confusion_matrices.png) — `2 × 3` test confusion matrices across both sensors and all three models.
- [`plots/test_prediction_overlays.png`](./plots/test_prediction_overlays.png) — Qualitative prediction-vs-ground-truth overlays on unseen test events (`EMSR438` & `EMSR279`).
- [`models/`](./models/) — Evaluated `rf_sentinel*.joblib`, `svm_sentinel*.joblib`, `scaler_sentinel*.joblib`, and `unet_sentinel*.pt`.
