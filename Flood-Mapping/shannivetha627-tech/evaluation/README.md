\# Flood Model Evaluation and Comparison



**Project:** DisasterLens – FloodMapper

**Contributor:** shannivetha627-tech

**Issue:** #125 – Evaluate and Compare the Flood Models



\## 1. Overview



This project evaluates and compares three machine learning and deep learning models for flood segmentation using Sentinel-1 and Sentinel-2 satellite imagery.



The evaluated models are:



\- Random Forest (RF)

\- Support Vector Machine (SVM)

\- U-Net



The experiment evaluates six model-sensor combinations using a selected subset of the STURM-Flood dataset.



\## 2. Objectives



\- Evaluate Random Forest, SVM, and U-Net separately for Sentinel-1 and Sentinel-2.

\- Compare model performance using standard classification metrics.

\- Generate confusion matrices.

\- Visualize predictions against ground-truth flood masks.

\- Identify the best-performing model for each satellite sensor.



\## 3. Dataset



**Dataset:** STURM-Flood

**Source:** https://zenodo.org/records/12748983

**License:** CC BY 4.0



The experiment uses a selected subset of the dataset rather than downloading the complete archive.



| Sensor | Training tiles | Validation tiles | Input bands |

|---|---:|---:|---:|

| Sentinel-1 | 40 | 16 | 2 |

| Sentinel-2 | 40 | 16 | 9 |



\### Event-based data split



| Sensor | Training events | Validation event |

|---|---|---|

| Sentinel-1 | EMSR429, EMSR352 | EMSR342 |

| Sentinel-2 | EMSR470 | EMSR479 |



The training and validation events are separate within this experiment.



\### Label mapping



\- Class 0: Non-flood

\- Classes 1–5: Flood

\- Class 99: NoData (ignored during training and evaluation)



\## 4. Methodology



\### 4.1 Random Forest



Random Forest uses satellite pixel features to classify flood and non-flood regions.



Configuration:



\- 100 decision trees

\- Maximum depth: 14

\- Minimum samples per leaf: 10

\- Maximum features: square root

\- Balanced class weights

\- Maximum 20,000 sampled training pixels



\### 4.2 Support Vector Machine



SVM classifies satellite pixels using a decision boundary.



Configuration:



\- Sentinel-1: Linear kernel, C = 1.0

\- Sentinel-2: RBF kernel, C = 0.1

\- StandardScaler fitted on training samples only

\- Maximum 5,000 sampled training pixels



\### 4.3 U-Net



U-Net is a convolutional neural network used for pixel-level flood segmentation.



\- Sentinel-1 input: 2 channels

\- Sentinel-2 input: 9 channels

\- Binary flood prediction

\- Sigmoid prediction threshold: 0.5

\- Previously trained best-validation checkpoints are used.



\## 5. Evaluation Metrics



The models are evaluated using:



\- **IoU:** Measures overlap between predicted and actual flood regions.

\- **F1-score:** Measures the balance between precision and recall.

\- **Precision:** Measures how many predicted flood pixels are correct.

\- **Recall:** Measures how many actual flood pixels are detected.

\- **Accuracy:** Measures the percentage of correctly classified valid pixels.



NoData pixels are excluded from metric calculations.



\## 6. Experimental Results



The following results were obtained on the selected validation subset.



| Sensor | Model | IoU | F1-score | Precision | Recall | Accuracy |

|---|---|---:|---:|---:|---:|---:|

| Sentinel-1 | Random Forest | 0.4357 | 0.6070 | 0.6325 | 0.5834 | 0.6431 |

| Sentinel-1 | SVM | 0.4472 | 0.6180 | 0.6319 | 0.6047 | 0.6469 |

| Sentinel-1 | U-Net | 0.4480 | 0.6188 | 0.6440 | 0.5954 | 0.6534 |

| Sentinel-2 | Random Forest | 0.4561 | 0.6265 | 0.5917 | 0.6657 | 0.7293 |

| Sentinel-2 | SVM | 0.4075 | 0.5790 | 0.4884 | 0.7109 | 0.6475 |

| Sentinel-2 | U-Net | 0.6632 | 0.7975 | 0.8444 | 0.7555 | 0.8692 |



\### Observations



1\. U-Net achieved the highest IoU for both Sentinel-1 and Sentinel-2.

2\. Sentinel-1 performance was relatively close across all three models.

3\. Sentinel-2 U-Net achieved the strongest performance in this experiment.

4\. Random Forest performed better than SVM on Sentinel-2 according to IoU and F1-score.



\## 7. Generated Outputs



All generated evaluation files are stored in the `outputs/` directory.



| File | Description |

|---|---|

| `metrics.csv` | Evaluation metrics for all six combinations |

| `evaluation\_results.json` | Structured evaluation results |

| `confusion\_matrices.png` | Confusion matrices for all six combinations |

| `model\_comparison.png` | IoU comparison chart |

| `Sentinel1\_prediction\_comparison.png` | Sentinel-1 prediction visualizations |

| `Sentinel2\_prediction\_comparison.png` | Sentinel-2 prediction visualizations |

| `rf\_Sentinel1.joblib` | Trained Sentinel-1 Random Forest |

| `rf\_Sentinel2.joblib` | Trained Sentinel-2 Random Forest |

| `svm\_Sentinel1.joblib` | Trained Sentinel-1 SVM and scaler |

| `svm\_Sentinel2.joblib` | Trained Sentinel-2 SVM and scaler |



\## 8. How to Run



Activate the evaluation environment and install the required dependencies.



```bash

pip install numpy pandas rasterio torch torchvision scikit-learn matplotlib joblib nbformat

```



Run the evaluation program from the repository root:



```bash

python Flood-Mapping/shannivetha627-tech/evaluation/evaluate\_models.py

```



Generate the evaluation notebook:



```bash

python Flood-Mapping/shannivetha627-tech/evaluation/make\_evaluation\_notebook.py

```



Open `flood\_model\_evaluation.ipynb` using Jupyter Notebook or VS Code.



\## 9. Limitations



\- The experiment uses a selected subset of STURM-Flood, not the complete dataset.

\- Only 40 training tiles and 16 validation tiles per sensor
