"""Leakage-aware, pixel-level utilities for the STURM-Flood dataset.

The STURM-Flood reference masks use class 1 for flooded areas and 99 for
NoData. Other mapped water classes (2--5) are deliberately not relabelled as
flood. The functions here keep that distinction explicit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


STURM_S2_BAND_ORDER = (
    "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12"
)
STURM_MASK_CLASSES = (0, 1, 2, 3, 4, 5)


def make_flood_target(
    mask: np.ndarray,
    *,
    flood_class: int = 1,
    nodata_value: int = 99,
    allowed_classes: tuple[int, ...] = STURM_MASK_CLASSES,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a STURM mask to a binary flood target and a valid-pixel mask.

    Only ``flood_class`` is positive. Other documented classes are retained as
    valid non-flood pixels; NoData and non-finite values are excluded. Unknown
    finite labels raise an error instead of silently becoming background.

    Returns:
        target: uint8 array containing 1 for flood and 0 otherwise.
        valid: bool array identifying pixels that may contribute to learning
            or evaluation.
    """
    values = np.asarray(mask)
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("mask must contain numeric class values")

    finite = np.isfinite(values)
    is_nodata = finite & (values == nodata_value)
    unknown = finite & ~is_nodata & ~np.isin(values, allowed_classes)
    if np.any(unknown):
        labels = np.unique(values[unknown]).tolist()
        raise ValueError(f"Unexpected mask classes: {labels}")

    valid = finite & ~is_nodata
    target = (values == flood_class).astype(np.uint8)
    return target, valid


def combine_validity_masks(*masks: np.ndarray) -> np.ndarray:
    """Combine same-shaped boolean or Rasterio masks into one valid-pixel mask."""
    if not masks:
        raise ValueError("at least one validity mask is required")
    arrays = [np.asarray(mask, dtype=bool) for mask in masks]
    shape = arrays[0].shape
    if any(array.shape != shape for array in arrays):
        raise ValueError("all validity masks must have the same shape")
    valid = np.ones(shape, dtype=bool)
    for array in arrays:
        valid &= array
    return valid


def _safe_normalized_difference(
    first: np.ndarray, second: np.ndarray, *, eps: float = 1e-6
) -> np.ndarray:
    """Compute (first - second) / (first + second), marking invalid pixels NaN."""
    first_arr = np.asarray(first, dtype=np.float32)
    second_arr = np.asarray(second, dtype=np.float32)
    if first_arr.shape != second_arr.shape:
        raise ValueError("input bands must have the same shape")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive value")

    denominator = first_arr + second_arr
    numerator = first_arr - second_arr
    valid = (
        np.isfinite(first_arr)
        & np.isfinite(second_arr)
        & np.isfinite(denominator)
        & (np.abs(denominator) > eps)
    )
    result = np.full(first_arr.shape, np.nan, dtype=np.float32)
    np.divide(numerator, denominator, out=result, where=valid)
    return result


def sentinel1_features(image: np.ndarray) -> np.ndarray:
    """Return Sentinel-1 VV, VH and VV-minus-VH features.

    Args:
        image: Band-first array with exactly two channels in VV, VH order.

    The stored values are used as provided. This helper does not apply another
    dB conversion or an assumed reflectance scale.
    """
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] != 2:
        raise ValueError("Sentinel-1 image must have shape (2, height, width)")
    vv, vh = array
    return np.stack((vv, vh, vv - vh), axis=0)


def sentinel2_features(image: np.ndarray) -> np.ndarray:
    """Append NDWI and MNDWI to a 9-band Sentinel-2 tile.

    Expected band-first order is B02, B03, B04, B05, B06, B07, B08, B11, B12.
    NDWI uses B03/B08 and MNDWI uses B03/B11. No extra scaling is applied.
    """
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] != len(STURM_S2_BAND_ORDER):
        raise ValueError("Sentinel-2 image must have shape (9, height, width)")

    green = array[1]  # B03
    nir = array[6]    # B08
    swir1 = array[7]  # B11
    ndwi = _safe_normalized_difference(green, nir)
    mndwi = _safe_normalized_difference(green, swir1)
    return np.concatenate((array, ndwi[None, ...], mndwi[None, ...]), axis=0)


def sample_balanced_pixels(
    features: np.ndarray,
    target: np.ndarray,
    valid_mask: np.ndarray,
    *,
    max_samples_per_class: int = 2_000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample up to a capped number of valid pixels from each class.

    If both classes occur in a tile, the returned tile sample is balanced. If
    only one class occurs, its valid pixels are retained so background-only
    tiles are not discarded. Use :func:`balance_training_pixels` after pooling
    several tile samples to create a globally balanced training set.

    ``features`` must be band-first (channels, height, width). Pixels with any
    non-finite feature or an invalid target are excluded.
    """
    cube = np.asarray(features, dtype=np.float32)
    labels = np.asarray(target)
    valid = np.asarray(valid_mask, dtype=bool)

    if cube.ndim != 3:
        raise ValueError("features must have shape (channels, height, width)")
    if labels.shape != cube.shape[1:] or valid.shape != labels.shape:
        raise ValueError("features, target and valid_mask have incompatible shapes")
    if max_samples_per_class <= 0:
        raise ValueError("max_samples_per_class must be positive")
    if not np.isin(labels[valid], (0, 1)).all():
        raise ValueError("valid target pixels must be binary (0 or 1)")

    finite_features = np.isfinite(cube).all(axis=0)
    usable = valid & finite_features
    matrix = np.moveaxis(cube, 0, -1).reshape(-1, cube.shape[0])
    flat_labels = labels.astype(np.uint8, copy=False).reshape(-1)
    flat_usable = usable.reshape(-1)

    rng = np.random.default_rng(random_state)
    candidates_by_class = [
        np.flatnonzero(flat_usable & (flat_labels == class_value))
        for class_value in (0, 1)
    ]
    available = [candidates for candidates in candidates_by_class if candidates.size]
    if not available:
        raise ValueError("tile has no usable pixels after masking invalid values")

    # Balance within mixed tiles; preserve single-class tiles for global pooling.
    if len(available) == 2:
        count = min(max_samples_per_class, *(len(c) for c in available))
        sample_sizes = (count, count)
    else:
        sample_sizes = tuple(min(max_samples_per_class, len(c)) for c in available)

    sampled = [
        rng.choice(candidates, size=count, replace=False)
        for candidates, count in zip(available, sample_sizes)
    ]
    selected = np.concatenate(sampled)
    rng.shuffle(selected)
    return matrix[selected].astype(np.float32, copy=False), flat_labels[selected]


def balance_training_pixels(
    features: np.ndarray,
    target: np.ndarray,
    *,
    max_samples_per_class: int = 100_000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Balance pooled pixel samples from multiple tiles.

    This second-stage sampling keeps single-class tiles useful while ensuring
    that the final training matrix contains equal flood and non-flood counts.
    """
    matrix = np.asarray(features, dtype=np.float32)
    labels = np.asarray(target)
    if matrix.ndim != 2 or labels.ndim != 1 or matrix.shape[0] != labels.size:
        raise ValueError("features must be (samples, channels) and target (samples,)")
    if max_samples_per_class <= 0:
        raise ValueError("max_samples_per_class must be positive")
    if not np.isfinite(matrix).all():
        raise ValueError("pooled features must be finite")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("target values must be binary (0 or 1)")

    class_indices = [np.flatnonzero(labels == value) for value in (0, 1)]
    if any(indices.size == 0 for indices in class_indices):
        raise ValueError("pooled samples must contain both flood and non-flood classes")
    count = min(max_samples_per_class, *(len(indices) for indices in class_indices))
    rng = np.random.default_rng(random_state)
    selected = np.concatenate(
        [rng.choice(indices, size=count, replace=False) for indices in class_indices]
    )
    rng.shuffle(selected)
    return matrix[selected], labels[selected].astype(np.uint8, copy=False)


def split_by_event(
    metadata: Any,
    *,
    group_col: str = "ems_code",
    test_size: float = 0.20,
    val_size: float = 0.10,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Split metadata rows by event, never placing one event in two splits.

    The returned arrays are positional row indices for ``metadata.iloc[...]``.
    Fractions are applied to groups (events), not individual tiles, so row
    counts may differ from the requested percentages when event sizes vary.
    """
    if group_col not in metadata.columns:
        raise KeyError(f"metadata is missing the group column: {group_col}")
    if len(metadata) == 0:
        raise ValueError("metadata is empty")
    if not (0 < test_size < 1 and 0 < val_size < 1):
        raise ValueError("test_size and val_size must be between 0 and 1")
    if test_size + val_size >= 1:
        raise ValueError("test_size + val_size must be less than 1")

    groups = np.asarray(metadata[group_col], dtype=object)
    if pd.isna(groups).any():
        raise ValueError(f"metadata column {group_col} contains missing groups")
    unique_groups = pd.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("at least three distinct events are required for train/val/test")

    indices = np.arange(len(groups))
    train_val_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        .split(indices, groups=groups)
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_rel, val_rel = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=relative_val_size,
            random_state=random_state + 1,
        ).split(train_val_idx, groups=groups[train_val_idx])
    )
    train_idx = train_val_idx[train_rel]
    val_idx = train_val_idx[val_rel]

    # Defensive postcondition: every event belongs to exactly one split.
    event_sets = [set(groups[idx].tolist()) for idx in (train_idx, val_idx, test_idx)]
    if (
        event_sets[0] & event_sets[1]
        or event_sets[0] & event_sets[2]
        or event_sets[1] & event_sets[2]
    ):
        raise RuntimeError("event leakage detected while constructing splits")

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, int | float]:
    """Compute binary flood metrics, ignoring invalid and non-finite pixels.

    ``y_pred`` may contain booleans/0-1 labels or probabilities. Precision,
    recall, F1 and IoU use zero when their denominator is zero.
    """
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    if truth.shape != prediction.shape:
        raise ValueError("truth and y_pred must have the same shape")

    valid = np.isfinite(truth) & np.isfinite(prediction)
    if valid_mask is not None:
        supplied_valid = np.asarray(valid_mask, dtype=bool)
        if supplied_valid.shape != truth.shape:
            raise ValueError("valid_mask must have the same shape as y_true")
        valid &= supplied_valid

    if not np.isin(truth[valid], (0, 1)).all():
        raise ValueError("valid y_true values must be binary (0 or 1)")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    if prediction.dtype == np.bool_:
        predicted_positive = prediction
    else:
        predicted_positive = prediction.astype(np.float64) >= threshold
    true_positive = truth.astype(bool)

    tp = int(np.count_nonzero(valid & true_positive & predicted_positive))
    fp = int(np.count_nonzero(valid & ~true_positive & predicted_positive))
    fn = int(np.count_nonzero(valid & true_positive & ~predicted_positive))
    tn = int(np.count_nonzero(valid & ~true_positive & ~predicted_positive))
    total = tp + fp + fn + tn

    def ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else 0.0

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {
        "valid_pixels": total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "iou": ratio(tp, tp + fp + fn),
        "accuracy": ratio(tp + tn, total),
    }
