
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import rasterio
import torch
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

import sys
PROJECT_ROOT = Path("Flood-Mapping/shannivetha627-tech").resolve()
sys.path.insert(0, str(Path.cwd()))

from unet_model import UNet
from flood_dataset import FloodDataset

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

DATA_ROOT = Path("data/sturm_flood")
PROJECT_ROOT = Path("Flood-Mapping/shannivetha627-tech")

CHECKPOINT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = ["Sentinel1", "Sentinel2"]
RANDOM_SEED = 42

# Per training tile, sample at most this many pixels
# from each class.
MAX_PER_CLASS_PER_TILE = 500

# Classical model training sample limits.
RF_MAX_SAMPLES = 20000
SVM_MAX_SAMPLES = 5000

rng = np.random.default_rng(RANDOM_SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)
print("Output folder:", OUTPUT_DIR)


# --------------------------------------------------
# 2. FEATURE EXTRACTION FOR RF AND SVM
# --------------------------------------------------

def extract_features(image, sensor):
    image = image.astype(np.float32)
    image = np.nan_to_num(
        image,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    channels, height, width = image.shape
    flat = image.reshape(channels, -1).T

    if sensor == "Sentinel1":
        vv = flat[:, 0]
        vh = flat[:, 1]

        difference = vv - vh
        ratio = np.clip(
            vv / (np.abs(vh) + 1e-6),
            -20,
            20
        )
        magnitude = np.sqrt(vv * vv + vh * vh)

        features = np.column_stack([
            vv,
            vh,
            difference,
            ratio,
            magnitude
        ])

    else:
        b03 = flat[:, 1]
        b04 = flat[:, 2]
        b08 = flat[:, 6]
        b11 = flat[:, 7]

        ndwi = (b03 - b08) / (
            np.abs(b03) + np.abs(b08) + 1e-6
        )

        mndwi = (b03 - b11) / (
            np.abs(b03) + np.abs(b11) + 1e-6
        )

        ndvi = (b08 - b04) / (
            np.abs(b08) + np.abs(b04) + 1e-6
        )

        features = np.column_stack([
            flat,
            ndwi,
            mndwi,
            ndvi
        ])

    return np.nan_to_num(
        features,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )


# --------------------------------------------------
# 3. LOAD TRAINING DATA FOR CLASSICAL MODELS
# --------------------------------------------------

def load_training_samples(sensor):
    image_dir = DATA_ROOT / sensor / "train" / "images"
    mask_dir = DATA_ROOT / sensor / "train" / "masks"

    image_paths = sorted(image_dir.glob("*.tif"))

    all_features = []
    all_labels = []

    for image_path in image_paths:
        mask_path = mask_dir / image_path.name

        if not mask_path.exists():
            print("Missing mask:", mask_path)
            continue

        with rasterio.open(image_path) as src:
            image = src.read()

        with rasterio.open(mask_path) as src:
            mask = src.read(1)

        features = extract_features(image, sensor)
        labels = mask.reshape(-1)

        valid = (labels != 99)
        valid &= np.all(np.isfinite(features), axis=1)

        # Class 0 = non-flood.
        # Classes 1-5 = flood.
        binary_labels = (labels > 0).astype(np.uint8)

        selected_indices = []

        for class_value in [0, 1]:
            indices = np.where(
                valid & (binary_labels == class_value)
            )[0]

            if len(indices) > MAX_PER_CLASS_PER_TILE:
                indices = rng.choice(
                    indices,
                    MAX_PER_CLASS_PER_TILE,
                    replace=False
                )

            selected_indices.extend(indices.tolist())

        selected_indices = np.asarray(
            selected_indices,
            dtype=np.int64
        )

        all_features.append(features[selected_indices])
        all_labels.append(binary_labels[selected_indices])

    X = np.concatenate(all_features).astype(np.float32)
    y = np.concatenate(all_labels).astype(np.uint8)

    print(
        sensor,
        "| Training samples:", len(y),
        "| Non-flood:", int(np.sum(y == 0)),
        "| Flood:", int(np.sum(y == 1))
    )

    return X, y


# --------------------------------------------------
# 4. TRAIN RANDOM FOREST AND SVM
# --------------------------------------------------

def train_classical_models(sensor, X, y):

    # Randomly limit RF training samples.
    if len(y) > RF_MAX_SAMPLES:
        indices = rng.choice(
            len(y),
            RF_MAX_SAMPLES,
            replace=False
        )
        X_rf = X[indices]
        y_rf = y[indices]
    else:
        X_rf, y_rf = X, y

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=14,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_SEED
    )

    print("Training Random Forest:", sensor)
    rf.fit(X_rf, y_rf)

    # SVM uses a smaller sample because RBF SVM
    # can be computationally expensive.
    if len(y) > SVM_MAX_SAMPLES:
        indices = rng.choice(
            len(y),
            SVM_MAX_SAMPLES,
            replace=False
        )
        X_svm = X[indices]
        y_svm = y[indices]
    else:
        X_svm, y_svm = X, y

    scaler = StandardScaler()
    X_svm_scaled = scaler.fit_transform(X_svm)

    if sensor == "Sentinel1":
        kernel = "linear"
        c_value = 1.0
    else:
        kernel = "rbf"
        c_value = 0.1

    svm = SVC(
        C=c_value,
        kernel=kernel,
        class_weight="balanced",
        cache_size=500
    )

    print("Training SVM:", sensor)
    svm.fit(X_svm_scaled, y_svm)

    import joblib

    joblib.dump(
        {"model": rf, "sensor": sensor},
        OUTPUT_DIR / f"rf_{sensor}.joblib"
    )

    joblib.dump(
        {
            "model": svm,
            "scaler": scaler,
            "sensor": sensor
        },
        OUTPUT_DIR / f"svm_{sensor}.joblib"
    )

    return rf, svm, scaler


# --------------------------------------------------
# 5. LOAD THE EXISTING U-NET CHECKPOINT
# --------------------------------------------------

def load_unet(sensor):

    checkpoint_path = (
        CHECKPOINT_DIR / f"{sensor}_best.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model = UNet(
        in_channels=checkpoint["input_channels"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    print(
        "Loaded U-Net:", sensor,
        "| Best IoU:", round(
            float(checkpoint["best_val_iou"]), 4
        )
    )

    return model


# --------------------------------------------------
# 6. METRICS
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn else 0
    )

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if tp + tn + fp + fn else 0
    )

    return {
        "IoU": iou,
        "F1": f1,
        "Precision": precision,
        "Recall": recall,
        "Accuracy": accuracy,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


# --------------------------------------------------
# 7. EVALUATE ALL THREE MODELS FOR EACH SENSOR
# --------------------------------------------------

all_results = []
confusion_data = {}
visual_examples = {}

for sensor in SENSORS:

    print("\n" + "=" * 60)
    print("EVALUATING:", sensor)
    print("=" * 60)

    # Fresh classical models trained on our training events.
    X_train, y_train = load_training_samples(sensor)

    rf, svm, scaler = train_classical_models(
        sensor,
        X_train,
        y_train
    )

    unet = load_unet(sensor)

    # Same validation images for all three models.
    val_dataset = FloodDataset(
        root_dir=DATA_ROOT,
        sensor=sensor,
        split="val"
    )

    val_image_dir = DATA_ROOT / sensor / "val" / "images"
    val_mask_dir = DATA_ROOT / sensor / "val" / "masks"

    val_paths = sorted(val_image_dir.glob("*.tif"))

    y_true_all = []
    predictions = {
        "Random Forest": [],
        "SVM": [],
        "U-Net": []
    }

    example_count = 0
    visual_examples[sensor] = []

    for index, image_path in enumerate(val_paths):

        mask_path = val_mask_dir / image_path.name

        with rasterio.open(image_path) as src:
            raw_image = src.read()

        with rasterio.open(mask_path) as src:
            mask = src.read(1)

        valid = mask != 99
        ground_truth = (mask > 0).astype(np.uint8)

        features = extract_features(raw_image, sensor)

        flat_valid = valid.reshape(-1)
        true_pixels = ground_truth.reshape(-1)[flat_valid]

        # Random Forest prediction.
        rf_pred = rf.predict(features)
        rf_pred = rf_pred[flat_valid].astype(np.uint8)

        # SVM prediction.
        svm_features = scaler.transform(features)
        svm_pred = svm.predict(svm_features)
        svm_pred = svm_pred[flat_valid].astype(np.uint8)

        # U-Net prediction using the same normalization
        # pipeline used during its training.
        image_tensor, target_tensor, valid_tensor = (
            val_dataset[index]
        )

        with torch.no_grad():
            logits = unet(
                image_tensor.unsqueeze(0).to(device)
            )

            probabilities = torch.sigmoid(logits)

            unet_pred = (
                probabilities >= 0.5
            ).cpu().numpy()[0, 0].astype(np.uint8)

        unet_pred = unet_pred.reshape(-1)[flat_valid]

        y_true_all.append(true_pixels)

        predictions["Random Forest"].append(rf_pred)
        predictions["SVM"].append(svm_pred)
        predictions["U-Net"].append(unet_pred)

        # Store a few examples for visualization.
        if example_count < 3:
            visual_examples[sensor].append({
                "image": raw_image.copy(),
                "truth": ground_truth.copy(),
                "rf": rf_pred.reshape(mask.shape).copy(),
                "svm": svm_pred.reshape(mask.shape).copy(),
                "unet": unet_pred.reshape(mask.shape).copy(),
                "name": image_path.name
            })
            example_count += 1

        print(
            f"Evaluated {index + 1}/{len(val_paths)}:",
            image_path.name
        )

    y_true = np.concatenate(y_true_all)

    for model_name in predictions:

        y_pred = np.concatenate(predictions[model_name])

        metrics = calculate_metrics(y_true, y_pred)

        result = {
            "Sensor": sensor,
            "Model": model_name,
            **metrics
        }

        all_results.append(result)

        confusion_data[(sensor, model_name)] = [
            metrics["TN"],
            metrics["FP"],
            metrics["FN"],
            metrics["TP"]
        ]

        print(
            model_name,
            "| IoU:", round(metrics["IoU"], 4),
            "| F1:", round(metrics["F1"], 4),
            "| Accuracy:", round(metrics["Accuracy"], 4)
        )


# --------------------------------------------------
# 8. SAVE METRICS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "metrics.csv",
    index=False
)

results_df.to_json(
    OUTPUT_DIR / "evaluation_results.json",
    orient="records",
    indent=4
)

print("\nFINAL MODEL COMPARISON")
print(
    results_df[
        ["Sensor", "Model", "IoU", "F1",
         "Precision", "Recall", "Accuracy"]
    ].to_string(index=False)
)


# --------------------------------------------------
# 9. CONFUSION MATRIX VISUALIZATION
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(13, 8)
)

model_names = [
    "Random Forest",
    "SVM",
    "U-Net"
]

for row, sensor in enumerate(SENSORS):

    for col, model_name in enumerate(model_names):

        tn, fp, fn, tp = confusion_data[
            (sensor, model_name)
        ]

        matrix = np.array([
            [tn, fp],
            [fn, tp]
        ])

        ax = axes[row, col]

        ax.imshow(matrix, cmap="Blues")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center"
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Non-flood", "Flood"])
        ax.set_yticklabels(["Non-flood", "Flood"])

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{sensor} - {model_name}")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrices.png",
    dpi=200
)

plt.close()


# --------------------------------------------------
# 10. PREDICTION VS GROUND TRUTH VISUALIZATIONS
# --------------------------------------------------

for sensor in SENSORS:

    examples = visual_examples[sensor]

    fig, axes = plt.subplots(
        len(examples), 5,
        figsize=(16, 4 * len(examples))
    )

    if len(examples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, example in enumerate(examples):

        image = example["image"]

        if sensor == "Sentinel1":
            display_image = image[0]
            axes[row, 0].imshow(
                display_image,
                cmap="gray"
            )
        else:
            # Sentinel-2 RGB: bands 4, 3, 2.
            rgb = np.stack(
                [image[3], image[2], image[1]],
                axis=-1
            )

            low = np.percentile(rgb, 2)
            high = np.percentile(rgb, 98)

            rgb = np.clip(
                (rgb - low) / (high - low + 1e-6),
                0,
                1
            )

            axes[row, 0].imshow(rgb)

        axes[row, 0].set_title("Satellite Image")

        axes[row, 1].imshow(
            example["truth"],
            cmap="Blues",
            vmin=0,
            vmax=1
        )
        axes[row, 1].set_title("Ground Truth")

        axes[row, 2].imshow(
            example["rf"],
            cmap="Blues",
            vmin=0,
            vmax=1
        )
        axes[row, 2].set_title("Random Forest")

        axes[row, 3].imshow(
            example["svm"],
            cmap="Blues",
            vmin=0,
            vmax=1
        )
        axes[row, 3].set_title("SVM")

        axes[row, 4].imshow(
            example["unet"],
            cmap="Blues",
            vmin=0,
            vmax=1
        )
        axes[row, 4].set_title("U-Net")

        for col in range(5):
            axes[row, col].axis("off")

        axes[row, 0].set_ylabel(
            example["name"],
            fontsize=8
        )

    plt.suptitle(
        f"{sensor}: Flood Prediction Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{sensor}_prediction_comparison.png",
        dpi=200
    )

    plt.close()


# --------------------------------------------------
# 11. SAVE COMPARISON CHART
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for sensor in SENSORS:

    sensor_results = results_df[
        results_df["Sensor"] == sensor
    ]

    ax.plot(
        sensor_results["Model"],
        sensor_results["IoU"],
        marker="o",
        label=sensor
    )

ax.set_title("Flood Segmentation Model Comparison")
ax.set_ylabel("Intersection over Union (IoU)")
ax.set_xlabel("Model")
ax.set_ylim(0, 1)
ax.grid(True)
ax.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_comparison.png",
    dpi=200
)

plt.close()


print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print("Results saved in:", OUTPUT_DIR)
print("=" * 60)
