# FloodMapper - Aman Kumar

## Project Objective

My objective is to understand how satellite imagery
can be used to identify flood-affected regions.

I plan to begin with dataset exploration before
moving towards machine learning and deep learning
models for flood detection and segmentation.

## Dataset Sources

- Kaggle: https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping

- Original source: https://zenodo.org/records/12748983

The STURM-Flood dataset will be used for the
planned exploration and experiments.

## Understanding Satellite Images

### Sentinel-1

Sentinel-1 uses radar imagery. It can observe
the Earth's surface during cloudy conditions
and at night, making it useful for flood mapping.

### Sentinel-2

Sentinel-2 provides multispectral optical imagery.
Different spectral bands can help distinguish
water, vegetation and other land surfaces.

Cloud cover may affect the visibility of flooded
regions in optical images.

### Flood Masks

Masks provide reference labels for identifying
flooded and non-flooded pixels.

Before using the masks for training, I intend
to inspect their unique values, dimensions and
alignment with the corresponding satellite images.

## Proposed Approach

### 1. Dataset Exploration

I plan to use Rasterio to read the GeoTIFF files
and inspect:

- Image dimensions
- Number of bands
- Data types
- Pixel value ranges
- Missing and invalid values
- Coordinate reference systems
- Mask labels
- Image and mask alignment

I will also visualize representative Sentinel-1,
Sentinel-2 and mask samples.

### 2. Preprocessing

- Match images with their corresponding masks.
- Check spatial alignment before processing.
- Handle missing and invalid pixel values.
- Normalize imagery based on its value distribution.
- Resize images only when necessary.
- Use nearest-neighbor interpolation when resizing
  categorical masks to preserve their labels.

I plan to split the dataset by geographical region
or flood event where possible, rather than randomly
splitting nearby image patches, to reduce data leakage.

### 3. Model Selection

I intend to begin with a simple machine learning
baseline before experimenting with deep learning.

- Random Forest: A baseline for pixel classification.
- CNN: To understand spatial feature extraction.
- U-Net: For pixel-level flood segmentation.

The final model choice will depend on the dataset
properties and experimental results.

## Evaluation Metrics

- Accuracy: Overall proportion of correct predictions.
- Precision: Proportion of predicted flood pixels
  that are actually flooded.
- Recall: Proportion of actual flood pixels detected.
- F1-Score: Harmonic mean of precision and recall.
- IoU: Overlap between predicted and reference
  flood regions divided by their union.

Accuracy alone may be misleading when non-flooded
pixels dominate the dataset. Therefore, I plan to
pay particular attention to flood-class IoU,
precision, recall and F1-score.

## Tools and Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Rasterio
- Jupyter Notebook
- Scikit-learn
- PyTorch or TensorFlow for future experiments

## Current Progress

- [x] Individual contributor workspace created.
- [x] Jupyter Notebook created.
- [x] Python environment verified through notebook execution.
- [x] Dataset sources documented.
- [x] Proposed experimental approach documented.
- [ ] Dataset acquisition and exploration.
- [ ] Image and mask visualization.
- [ ] Data preprocessing.
- [ ] Model training and evaluation.
- [ ] Flood map generation.

This submission is limited to the initial workspace
setup for Issue #1.

Dataset exploration will be completed separately
under Issue #41.

No datasets or model weights are included.

## Contributor

- Name: Aman Kumar
- GitHub: https://github.com/aman13-oss
