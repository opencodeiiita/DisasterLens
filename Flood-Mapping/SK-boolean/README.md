# Flood prediction pipeline (Issue #144)

`predict()` turns a Sentinel-1 or Sentinel-2 GeoTIFF into a georeferenced flood mask. No model is retrained.

## Usage

```python
from predict import predict
mask, probability, valid = predict("scene.tif", sensor="s1", output_path="flood.tif")
```

| Sensor | Bands | Order |
|---|---|---|
| `s1` | 2 | VV, VH |
| `s2` | 9 | B02, B03, B04, B05, B06, B07, B08, B11, B12 |

Inputs must use the same units and scaling as the STURM-Flood training tiles. The band count is checked, but band order cannot be.

To run the notebook: set `STURM_DIR` to the dataset folder (containing `Sentinel1/` and `Sentinel2/`) and run all cells. Without it, only the predictions and checks on `sample_data/` run.

## Approach

- **Checkpoints:** Used already-trained U-Net models from `Flood-Mapping/s4meer-dev` without retraining them.
- **Preprocessing:** Used the mean and standard deviation stored in the checkpoint, clipped values to ±10, and set invalid pixels to 0 after normalisation.
- **NoData:** Treated non-finite values, pixels that are zero across all bands, and declared non-zero NoData values in any band as NoData.
- **Large images:** Split large images into 128×128 windows with 32 px overlap and blended predictions using Hann weights.
- **Output:** Generated a mask where `1` means flood, `0` means non-flood, and `255` means NoData. Preserved the input image's CRS, transform, and dimensions.
- **Checks:** Tested against the original training functions and checked wrong sensors, injected NoData values, and unusual image sizes.

## Results

See `results/test_scores.csv` and `results/predictions.png`.

## Observations

Evaluated on test tiles not used in training (S1: 300 tiles, S2: 113 tiles).

| Sensor | Model | Threshold | IoU | Precision | Recall |
|---|---|---|---|---|---|
| S1 | Selected | 0.5 | 0.054 | 0.057 | 0.541 |
| S1 | Selected | 0.6 | 0.053 | 0.055 | 0.497 |
| S1 | Alternative U-Net | 0.5 | 0.076 | 0.080 | 0.583 |
| S2 | Selected | 0.5 | 0.163 | 0.171 | 0.776 |
| S2 | Selected | 0.6 | 0.171 | 0.180 | 0.767 |
| S2 | Alternative U-Net | 0.5 | 0.184 | 0.192 | 0.808 |

- **Model comparison:** The alternative U-Net performed better on both sensors, but the overall scores were still low. The selected model was fixed before testing.
- **Threshold:** Used a threshold of 0.6, selected on validation tiles. It slightly improved S2 results but slightly reduced S1 results.
- **Flood coverage:** The test tiles contain very little flood (S1: 4.7%, S2: 7.4%), which affects precision and IoU scores.

**From the sample predictions (`results/predictions.png`):**

- **S1:** One tile matches the reference reasonably well, one is almost completely predicted as flood, and one misses the flood entirely.
- **S2:** All three tiles over-predict flooding, marking large areas of non-flood land as flooded.
- **Limitation:** These predictions are not reliable enough for real-world flood response.

## Limitations

- The whole raster is read into memory.
- Data: [STURM-Flood](https://zenodo.org/records/12748983); the few tiles in `sample_data/` come from it.
