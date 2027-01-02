# Flood Mapping

## Objective

To identify and map flood-affected areas using satellite imagery and machine learning.

## Proposed Approach

* Collect satellite images of flood-affected regions.
* Preprocess the images and prepare the dataset.
* Train a U-Net segmentation model to identify flooded areas.
* Evaluate the model using IoU and Dice Score.
* Visualize the predicted flood regions.

## Dataset Source

I plan to use the STURM-Flood dataset specified by the DisasterLens project, which uses Sentinel-1 and Sentinel-2 satellite imagery for flood mapping.

Project reference: https://github.com/opencodeiiita/DisasterLens

## Tools and Technologies

* Python
* Jupyter Notebook
* NumPy
* Matplotlib
* PyTorch

## Contributor

GitHub: thenix09



\## Dataset Exploration



\### Dataset: STURM-Flood



The dataset was downloaded locally and explored using Python and Jupyter Notebook. Representative images were accessed directly from the ZIP archive to avoid unnecessary extraction.



\### Dataset Statistics



| Category | Count |

|---|---:|

| Sentinel-1 images | 21,602 |

| Sentinel-2 images | 2,675 |

| Sentinel-1 flood masks | 21,602 |

| Sentinel-2 flood masks | 2,675 |

| Total matched pairs | 24,277 |

| Total TIFF files | 48,554 |



\### Image Properties



\- Sample image dimensions: 128 × 128 pixels.

\- Sentinel-1: 2 bands, float32.

\- Sentinel-2: 9 bands, float64.

\- Both sample flood masks contain a single band.

\- Mask NoData value: 99.



\### Key Findings



\- Satellite images and their corresponding masks were matched using filenames.

\- Different satellite bands show different levels of contrast.

\- The selected Sentinel-1 mask contains classes 0, 2 and 5.

\- The selected Sentinel-2 mask contains classes 0, 1 and 2.

\- Class 0 occupies 77.09% and 83.47% of the respective sample masks, showing class imbalance in these samples.



\### Libraries Used



\- NumPy

\- Rasterio

\- Matplotlib

\- Zipfile

\- Pathlib



\### How to Run



1\. Download the STURM-Flood dataset from the link provided in the main Flood-Mapping README.

2\. Place archive.zip on your Desktop or update zip\_path in the notebook.

3\. Open flood\_mapping.ipynb in Jupyter Notebook.

4\. Run all cells.



\### Conclusion



The dataset structure, image properties, pixel values and flood masks were explored successfully. Satellite bands and corresponding masks were visualized to understand the data before model development.



No model training was performed, and the dataset is not included in the repository.



\## Random Forest Baseline



\### Objective



Train and compare separate Random Forest classifiers for flood detection using Sentinel-1 and Sentinel-2 satellite imagery.



\### Dataset Splitting



The event-based splits from `PRAVIN-952006/splits.csv` were reused. Event overlap and image-mask paths were independently verified before training.

The test split was not used for training or hyperparameter tuning.



\### Sampling Strategy



Random seed: 42

Training tiles: 1,000 per sensor

Validation tiles: 300 per sensor

Maximum sampled pixels per tile: 200

Sentinel-1 features: 2 bands

Sentinel-2 features: 9 bands

Class 1 was treated as flooded.

Classes 0, 2, 3, 4 and 5 were treated as non-flooded.

Reservoirs and lakes are included as non-flood samples. NoData (99) and other unsupported mask values are excluded.

Non-finite feature values were removed.



| Sensor | Training pixels | Validation pixels |

|---|---:|---:|

| Sentinel-1 | 200000 | 60000 |

| Sentinel-2 | 200000 | 60000 |



\### Model Training



Three Random Forest configurations were evaluated for each sensor using different numbers of trees and maximum depths.

Balanced class weights were used to address class imbalance. The minimum samples per leaf was set to 5. The best models were selected using validation F1 score.



| Sensor | Trees | Maximum depth |

|---|---:|---:|

| Sentinel-1 | 50 | 10 |

| Sentinel-2 | 100 | 20 |



\### Validation Results



| Metric | Sentinel-1 | Sentinel-2 |

|---|---:|---:|

| Accuracy | 0.7426 | 0.8976 |

| Precision | 0.2196 | 0.4165 |

| Recall | 0.8349 | 0.5472 |

| F1 Score | 0.3478 | 0.4730 |

| IoU | 0.2105 | 0.3097 |



\### Observations



Sentinel-2 achieved a higher F1 score and IoU on its sampled validation set. Sentinel-1 achieved higher recall but generated more false positives.

Increasing model complexity reduced Sentinel-1 validation performance, while Sentinel-2 showed a small improvement.

The validation sets contained fewer flooded pixels than the training sets. Therefore, accuracy alone was not sufficient for model selection.

The results are based on sampled pixels from separate sensor validation sets and do not establish performance on unseen test events.



\### Saved Models



`models/sentinel1\_rf.joblib`

`models/sentinel2\_rf.joblib`

Both models were reloaded and their predictions were verified against the original trained models.



\### Reproduction



1.Download the STURM-Flood dataset.

2.Place `archive.zip` on the Desktop or update the dataset path.

3.Install NumPy, Pandas, Rasterio, Matplotlib, Scikit-learn and Joblib.

4.Open `random\_forest\_baseline.ipynb`.

5.Run all cells in order.



\### References

Dataset: https://zenodo.org/records/12748983

Research paper: https://doi.org/10.1080/20964471.2025.2458714

Event-based splits: `Flood-Mapping/PRAVIN-952006/splits.csv`


## Issue 5: SVM Baseline

### Approach

I trained separate linear SVM models for Sentinel-1 and Sentinel-2 using the same pixel sampling strategy and event-based splits as the Random Forest baseline.

### Configuration

- Random seed: 42
- Training tiles: Up to 1000 per sensor
- Validation tiles: Up to 300 per sensor
- Pixels sampled per tile: 200
- Model: LinearSVC
- Feature scaling: StandardScaler
- C values tested: 0.1, 1 and 10
- Class weights: Balanced
- Model selection: Validation F1 score

Class 1 was treated as flooded, while classes 0, 2, 3, 4 and 5 were treated as non-flooded. Other mask values and non-finite features were excluded.

The scalers were fitted only on training data and then applied to validation data. No test pixels were used for training or evaluation.

### Validation Results

| Sensor | Best C | Accuracy | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|---|
| Sentinel-1 | 0.1 | 0.8146 | 0.2838 | 0.8240 | 0.4222 | 0.2675 |
| Sentinel-2 | 0.1 | 0.8183 | 0.2561 | 0.6108 | 0.3609 | 0.2201 |

### Observations

- Sentinel-1 achieved higher precision, recall, F1 and IoU than Sentinel-2.
- Changing C had very little effect on the results.
- SVM achieved a Sentinel-1 F1 of 0.4222 compared to Random Forest's 0.3478.
- Random Forest achieved a better F1 score on Sentinel-2.
- A linear SVM was selected to keep training efficient with approximately 200,000 training pixels per sensor.
- Nonlinear kernels were not evaluated.

### Saved Files

- `svm_baseline.ipynb`
- `svm_tuning_results.csv`
- `svm_validation_comparison.csv`
- `models/sentinel1_svm.joblib`
- `models/sentinel2_svm.joblib`
- `models/sentinel1_scaler.joblib`
- `models/sentinel2_scaler.joblib`

Both saved models and scalers were reloaded and verified against the original validation predictions.





## U-Net Baseline

### Objective

Train separate U-Net segmentation models for Sentinel-1
and Sentinel-2 satellite imagery.

### Architecture

A lightweight U-Net with three encoder and decoder levels,
skip connections, batch normalization and ReLU activation.
The final layer generates two segmentation classes.

### Training Configuration

- Framework: PyTorch
- Device: CPU
- Sentinel-1 input channels: 2
- Sentinel-2 input channels: 9
- Training tiles: 1000 per sensor
- Validation tiles: 300 per sensor
- Epochs: 5
- Batch size: 8
- Optimizer: Adam
- Learning rate: 0.001
- Random seed: 42
- Loss: Weighted CrossEntropyLoss
- Ignore index: 99
- Model selection: Best validation flood IoU

### Data Processing

The existing event-based splits were reused. Flood class 1
was mapped to the positive class, while classes 0 and 2-5
were mapped to the negative class.

NoData and non-finite pixels were excluded from loss and
evaluation. Normalization statistics were calculated using
only training images.

The test set was not used during training or model selection.

### Validation Results

| Sensor | Best Epoch | Validation Flood IoU |
|---|---:|---:|
| Sentinel-1 | 2 | 0.275382 |
| Sentinel-2 | 5 | 0.357566 |

### Observations

Sentinel-2 achieved higher validation IoU than Sentinel-1.
Sentinel-1 validation IoU peaked at epoch 2 and fluctuated
afterwards despite decreasing training loss, suggesting
possible overfitting.

Both models were trained on reproducible subsets to manage
CPU training time. Results represent sampled validation
performance, not final test performance.

### Saved Artifacts

- models/sentinel1_unet.pt
- models/sentinel2_unet.pt
- sentinel1_unet_history.csv
- sentinel2_unet_history.csv
- unet_validation_comparison.csv
- unet_training_curves.png

Both best checkpoints were reloaded and their validation
IoU values were verified.

### Reproduction

Install PyTorch, NumPy, Pandas, Rasterio, Matplotlib and
Jupyter. Place the STURM-Flood archive.zip on the Desktop
or update its path in unet_baseline.ipynb.

Open the notebook and run all cells in order.
