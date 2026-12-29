
from pathlib import Path
import json
import nbformat as nbf

PROJECT = Path("Flood-Mapping/shannivetha627-tech")
EVAL_DIR = PROJECT / "evaluation"
OUTPUT_DIR = EVAL_DIR / "outputs"

metrics_path = OUTPUT_DIR / "metrics.csv"
results_path = OUTPUT_DIR / "evaluation_results.json"

if not metrics_path.exists() or not results_path.exists():
    raise FileNotFoundError(
        "Evaluation results are missing. Run evaluate_models.py first."
    )

import pandas as pd

metrics = pd.read_csv(metrics_path)
results = json.loads(results_path.read_text(encoding="utf-8"))

notebook = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""
# Flood Model Evaluation and Comparison

**Project:** DisasterLens – FloodMapper
**Contributor:** shannivetha627-tech
**Task:** Issue #125 – Evaluate and Compare the Flood Models

## 1. Objective

This experiment compares three flood segmentation models:

- Random Forest
- Support Vector Machine (SVM)
- U-Net

Each model is evaluated separately using Sentinel-1 and Sentinel-2 satellite imagery.

The experiment therefore contains six model-sensor combinations.
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 2. Dataset and Experimental Setup

The experiment uses a selected subset of the STURM-Flood dataset.

| Sensor | Training tiles | Validation tiles | Input bands |
|---|---:|---:|---:|
| Sentinel-1 | 40 | 16 | 2 |
| Sentinel-2 | 40 | 16 | 9 |

### Label mapping

- Class 0: Non-flood
- Classes 1–5: Flood
- Class 99: NoData, excluded from evaluation

The training and validation events are kept separate within this experiment:

- Sentinel-1: EMSR429 and EMSR352 for training; EMSR342 for validation.
- Sentinel-2: EMSR470 for training; EMSR479 for validation.

The validation set is not used to train the Random Forest or SVM models. U-Net checkpoints were selected using validation IoU during the earlier training experiment.
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 3. Model Configuration

### Random Forest

- 100 decision trees
- Maximum tree depth: 14
- Minimum samples per leaf: 10
- Maximum features: square root
- Balanced class weights
- Maximum training sample count: 20,000

### Support Vector Machine

- Sentinel-1: Linear kernel, C = 1.0
- Sentinel-2: RBF kernel, C = 0.1
- StandardScaler fitted on training samples only
- Maximum training sample count: 5,000

### U-Net

The previously trained PyTorch checkpoints are loaded for both sensors.

- Sentinel-1 input channels: 2
- Sentinel-2 input channels: 9
- Binary flood segmentation
- Prediction threshold: 0.5
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 4. Evaluation Metrics

The following metrics are calculated from the aggregated validation pixels:

- **IoU:** Intersection over Union, measuring overlap between predicted and actual flood regions.
- **F1-score:** Harmonic mean of precision and recall.
- **Precision:** Fraction of predicted flood pixels that are actually flood.
- **Recall:** Fraction of actual flood pixels correctly detected.
- **Accuracy:** Fraction of all valid pixels classified correctly.

NoData pixels (99) are excluded from all calculations.
"""))

cells.append(nbf.v4.new_code_cell("""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

PROJECT = Path("Flood-Mapping/shannivetha627-tech")
OUTPUT_DIR = PROJECT / "evaluation" / "outputs"

metrics = pd.read_csv(OUTPUT_DIR / "metrics.csv")
results = json.loads(
    (OUTPUT_DIR / "evaluation_results.json").read_text(encoding="utf-8")
)

display(metrics)
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 5. Overall Model Comparison

The following table presents the measured performance of all six combinations.
"""))

cells.append(nbf.v4.new_code_cell("""
display(
    metrics[
        ["Sensor", "Model", "IoU", "F1",
         "Precision", "Recall", "Accuracy"]
    ].round(4)
)
"""))

cells.append(nbf.v4.new_code_cell("""
fig, ax = plt.subplots(figsize=(10, 5))

for sensor in ["Sentinel1", "Sentinel2"]:
    subset = metrics[metrics["Sensor"] == sensor]
    ax.plot(
        subset["Model"],
        subset["IoU"],
        marker="o",
        label=sensor
    )

ax.set_title("IoU Comparison Across Models")
ax.set_xlabel("Model")
ax.set_ylabel("IoU")
ax.set_ylim(0, 1)
ax.grid(True)
ax.legend()
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 6. Confusion Matrices

Each confusion matrix contains:

- True Negative (TN)
- False Positive (FP)
- False Negative (FN)
- True Positive (TP)

Rows represent actual classes, and columns represent predicted classes.
"""))

cells.append(nbf.v4.new_code_cell("""
display(
    Image(filename=str(OUTPUT_DIR / "confusion_matrices.png"))
)
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 7. Sentinel-1 Prediction Comparison

The following visualization compares satellite imagery, ground truth, and predictions from all three models.
"""))

cells.append(nbf.v4.new_code_cell("""
display(
    Image(
        filename=str(
            OUTPUT_DIR / "Sentinel1_prediction_comparison.png"
        )
    )
)
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 8. Sentinel-2 Prediction Comparison
"""))

cells.append(nbf.v4.new_code_cell("""
display(
    Image(
        filename=str(
            OUTPUT_DIR / "Sentinel2_prediction_comparison.png"
        )
    )
)
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 9. Results and Observations

The measured results are:

| Sensor | Model | IoU | F1-score |
|---|---|---:|---:|
| Sentinel-1 | Random Forest | 0.4357 | 0.6070 |
| Sentinel-1 | SVM | 0.4472 | 0.6180 |
| Sentinel-1 | U-Net | 0.4480 | 0.6188 |
| Sentinel-2 | Random Forest | 0.4561 | 0.6265 |
| Sentinel-2 | SVM | 0.4075 | 0.5790 |
| Sentinel-2 | U-Net | 0.6632 | 0.7975 |

### Observations

1. U-Net obtained the highest IoU on both sensors.
2. Sentinel-1 results were relatively close across all three models.
3. Sentinel-2 U-Net achieved a stronger result than the classical models.
4. Random Forest outperformed SVM on Sentinel-2 in this experiment.

These observations apply to the selected dataset subset and should not be treated as full-dataset performance claims.
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 10. Limitations

- Only a selected subset of the full STURM-Flood dataset was used.
- Results are based on 40 training tiles and 16 validation tiles per sensor.
- An independent test set was not evaluated.
- U-Net checkpoints were selected using validation IoU; therefore, U-Net validation results are model-selection results, not independent test results.
- RF, SVM, and U-Net use different model architectures and preprocessing pipelines.
- RF and SVM use limited sampled training pixels to manage computational cost.

## 11. Conclusion

This experiment provides a comparison of Random Forest, SVM, and U-Net for Sentinel-1 and Sentinel-2 flood segmentation.

Among the evaluated models, U-Net achieved the highest validation IoU for both sensors. Sentinel-2 U-Net produced the strongest result in this selected subset.

Further work should evaluate the models on a larger, independent test set and additional flood events.
"""))

notebook["cells"] = cells
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.12"
    }
}

notebook_path = EVAL_DIR / "flood_model_evaluation.ipynb"
nbf.write(notebook, notebook_path)

print("Notebook created:", notebook_path)
print("Total cells:", len(cells))
print("Metrics loaded:", len(results))
print("Notebook size:", notebook_path.stat().st_size, "bytes")
