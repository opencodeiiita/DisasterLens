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

- **Checkpoints:** trained U-Nets from `Flood-Mapping/s4meer-dev`, used without retraining.
- **Preprocessing:** training mean and std from the checkpoint, clipping to ±10, invalid pixels set to 0 after normalising.
- **NoData:** non-finite values, pixels that are zero in every band, and a non-zero declared NoData value in any band.
- **Large images:** 128×128 windows with 32 px overlap, blended with Hann weights.
- **Output:** `1` flood, `0` non-flood, `255` NoData, with the input's CRS, transform and size.
- **Checks:** parity with the original training functions, wrong sensor, injected NoData and unusual image sizes.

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

- The alternative U-Net scored higher on both sensors, but all scores are low. The selected model was fixed before testing.
- The threshold of 0.6, chosen on validation tiles, slightly helped S2 and slightly hurt S1.
- These test tiles contain little flood (S1 4.7%, S2 7.4%), which lowers precision and IoU.

From the sample predictions (results/predictions.png):

- S1: one tile matches the reference reasonably well, one is almost entirely predicted as flood, and one misses the flood completely.
- S2: all three tiles are heavily over-predicted, covering much land that the reference marks as non-flood.
- These masks should not be used for real flood response.

## Limitations

- The whole raster is read into memory.
- Data: [STURM-Flood](https://zenodo.org/records/12748983); the few tiles in `sample_data/` come from it.
