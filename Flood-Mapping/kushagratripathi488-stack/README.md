# FloodMapper – Flood Detection Using Satellite Imagery

## 1. Introduction

FloodMapper is an ML/DL-based project focused on detecting and mapping flooded regions using satellite imagery.

The main objective is to identify water-covered regions from satellite images and generate pixel-level flood segmentation maps.

## 2. Problem Statement

Floods can affect large geographical areas. Manually identifying and mapping flooded regions from satellite images can be difficult and time-consuming.

This project aims to automate flood detection by:
- Identifying flooded and non-flooded regions.
- Segmenting flooded areas at the pixel level.
- Generating visual representations of flood regions.
- Comparing different Machine Learning and Deep Learning approaches.

## 3. Dataset

**Proposed dataset:** STURM-Flood

**Dataset source:** https://doi.org/10.5281/zenodo.12748983

The project explores satellite imagery from:

- Sentinel-1: Synthetic Aperture Radar (SAR) imagery.
- Sentinel-2: Multispectral optical imagery.

The available images, annotations and dataset structure will be explored before finalizing the preprocessing pipeline.

## 4. Proposed Methodology

### Step 1: Data Understanding and Exploration

- Understand the dataset directory structure.
- Inspect satellite images and their corresponding masks.
- Explore image dimensions and available bands.
- Examine flooded and non-flooded pixel distributions.
- Visualize sample images and masks.

### Step 2: Data Preprocessing

- Handle invalid and missing pixel values.
- Normalize input features where required.
- Prepare image patches for training.
- Align satellite images with corresponding masks.
- Extract suitable features for traditional ML models.

### Step 3: Model Development

**A. Random Forest**

- Extract useful pixel-level features.
- Train a classifier to distinguish flooded and non-flooded pixels.
- Generate segmentation predictions.

**B. Support Vector Machine (SVM)**

- Use extracted satellite-image features.
- Train a binary classifier.
- Compare predictions with Random Forest.

**C. U-Net**

- Implement a CNN-based image segmentation model.
- Use satellite image patches as input.
- Predict pixel-level flood masks.

### Step 4: Model Evaluation

The models will be evaluated using:

- Precision
- Recall
- F1-score
- Intersection over Union (IoU)
- Dice Coefficient

The results will be compared to understand the strengths and limitations of each approach.

### Step 5: Visualization

- Display original satellite images.
- Display ground-truth flood masks.
- Display predicted flood masks.
- Compare predictions with actual annotations.

## 5. Expected Outcome

The expected outcome is a flood segmentation pipeline capable of identifying flooded regions from satellite imagery and generating interpretable flood maps.

## 6. Future Scope

- Experiment with improved segmentation architectures.
- Explore different satellite data combinations.
- Improve model generalization to unseen flood events.
- Investigate geographical visualization of flood extent.

## 7. Tools and Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- OpenCV
- Scikit-learn
- PyTorch
- Jupyter Notebook
- Rasterio

## 8. Current Status

This document describes the proposed approach. Dataset exploration, preprocessing, model development and evaluation are planned future steps.

## 9. References

- STURM-Flood Dataset: https://doi.org/10.5281/zenodo.12748983
- Sentinel-1: https://sentinels.copernicus.eu/web/sentinel/missions/sentinel-1
- Sentinel-2: https://sentinels.copernicus.eu/web/sentinel/missions/sentinel-2