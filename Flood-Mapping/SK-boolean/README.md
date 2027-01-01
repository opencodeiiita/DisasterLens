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

- **Checkpoints:** `s4meer-dev` U-Nets by default; `author="AKIB2005"` selects the other set. Credit for the models belongs to their authors.
- **Preprocessing:** training mean and std from the checkpoint, clipping to ±10, invalid pixels set to 0 after normalising.
- **NoData:** non-finite values, pixels that are zero in every band, and a non-zero declared NoData value in any band.
- **Large images:** 128×128 windows with 32 px overlap, blended with Hann weights.
- **Output:** `1` flood, `0` non-flood, `255` NoData, with the input's CRS, transform and size.
- **Checks:** parity with the original training functions, wrong sensor, injected NoData and unusual image sizes.

## Results

See `results/test_scores.csv` and `results/predictions.png`.

## Observations

TODO: write these from your own run.

## Limitations

- The whole raster is read into memory.
- Data: [STURM-Flood](https://zenodo.org/records/12748983); the few tiles in `sample_data/` come from it.
