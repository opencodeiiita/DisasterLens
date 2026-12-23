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

## 13. Issue #113 — SVM Baselines (Sentinel-1 & Sentinel-2)

- **Notebook:** [`svm_baseline.ipynb`](./svm_baseline.ipynb) (executed end-to-end with `RANDOM_SEED = 42`)
- **Split Manifest:** Reuses event-disjoint `70:15:15` splits from [`../parvarh26/splits.csv`](../parvarh26/splits.csv) (`train`/`val` only; `test` split excluded immediately upon loading, zero shared `ems_code` events).

### Dataset, Sampling & Leakage Prevention
- **Target & NoData:** Excludes `mask == 99`, non-finite pixels, and Sentinel-1 `(0.0, 0.0)` NoData; maps active floodwater (`mask == 1`) -> `1` and `{0, 2, 3, 4, 5}` -> `0`.
- **Issue #4 / #98 Pixel Sampling:** Round-robin tile selection across `ems_code` events:
  - **Sentinel-1:** `60` train tiles (`29` events) -> `8,000` stratified pixels (`32.98%` flood); `25` val tiles (`9` events) -> `37,500` uniform pixels (`6.04%` flood).
  - **Sentinel-2:** `36` train tiles (`12` events) -> `8,000` stratified pixels (`39.89%` flood); `21` val tiles (`7` events) -> `31,500` uniform pixels (`24.98%` flood).
- **Features:**
  - **Sentinel-1 (`5`):** `VV`, `VH`, `VV_minus_VH`, `VH_over_VV`, `SAR_mag`.
  - **Sentinel-2 (`12`):** `B2–B8, B11, B12` plus bounded signed indices `NDWI`, `MNDWI`, `NDVI` (`|A + B| + 1e-6` denominator).
- **Train-Only Scaling:** Separate `StandardScaler` per sensor fitted **exclusively** on `X_train` (`float64`), with assertions verifying zero mutation during `X_val` transform.
- **Hyperparameter Search:** Evaluates `LinearSVC` and `SVC(kernel="rbf", gamma="scale")` across `C ∈ {0.1, 1.0}` and `class_weight ∈ {None, "balanced"}` on validation F1-score.

### Actual Validation Results

| Sensor | Best Config | Accuracy | Precision | Recall | F1 Score | IoU | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Sentinel-1 (SAR)** | `LinearSVC(C=0.1, class_weight=None)` | **0.9385** | **0.4927** | 0.5944 | **0.5388** | **0.3687** | `[[33847, 1387], [919, 1347]]` |
| **Sentinel-2 (Optical)** | `LinearSVC(C=1.0, class_weight="balanced")` | 0.7304 | 0.4698 | **0.6176** | 0.5337 | 0.3639 | `[[18149, 5483], [3009, 4859]]` |

### Observations & Limitations
- **Linear margins generalized better than RBF across unseen events:** On both sensors, `LinearSVC` outperformed `SVC(kernel="rbf")` (`0.5388` vs `0.4801` F1 on S1; `0.5337` vs `0.4847` F1 on S2), as RBF kernels overfit training-event backscatter/reflectance distributions.
- **Class weighting depends on validation prevalence:** On Sentinel-1 (`6.04%` val flood), `class_weight="balanced"` boosted recall to `0.8575` (Linear) / `0.7992` (RBF) but dropped precision to `0.2185` / `0.2790`. On Sentinel-2 (`24.98%` val flood), `class_weight="balanced"` was essential to recover recall (`0.6176` vs `0.4372`).
- **Sensor comparison caveat:** Sentinel-1 and Sentinel-2 are evaluated on different validation tiles and event mixes, and pixel-wise SVMs lack spatial neighborhood context.
- **Broader FloodMapper plan:** Copernicus-Bench Flood-S1 (TACO) and UrbanSARFloods/India EOS-RS remain documented in Sections 3.1–3.4 as next-stage multi-temporal/deep-learning resources.

### Saved Artifacts & Reproduction
- **Saved models & scalers (`models/`):**
  - [`models/svm_sentinel1.joblib`](./models/svm_sentinel1.joblib) (`0.56 KB`) & [`models/scaler_sentinel1.joblib`](./models/scaler_sentinel1.joblib) (`0.54 KB`)
  - [`models/svm_sentinel2.joblib`](./models/svm_sentinel2.joblib) (`0.63 KB`) & [`models/scaler_sentinel2.joblib`](./models/scaler_sentinel2.joblib) (`0.73 KB`)
- **To reproduce:** Download [STURM-Flood](https://zenodo.org/records/12748983) (`Dataset.zip`) outside the repo, set `FLOOD_DATA_DIR` to `Dataset/`, install `rasterio scikit-learn joblib pandas numpy`, and run all cells in [`svm_baseline.ipynb`](./svm_baseline.ipynb).
