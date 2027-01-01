# Flood prediction pipeline (Issue 144)

`predict()` loads a trained U-Net, runs it on a new Sentinel-1 or Sentinel-2 GeoTIFF and writes a georeferenced flood mask.

No model was trained for this. The checkpoints and the `FloodUNet` definition are [AKIB2005's](../AKIB2005/) work from Issue 124.

## How it works

1. **Check the input.** Sentinel-1 needs 2 bands (VV, VH) and Sentinel-2 needs 9. Anything else raises a `ValueError`.
2. **Preprocess as in training.** A pixel is invalid if any band is not finite, if every band is zero, or if it holds the file's own non-zero NoData value. Valid pixels are standardised with the mean and standard deviation stored in the checkpoint and clipped to ±10; invalid pixels are set to 0.
3. **Predict.** Scenes larger than 128×128 are covered with overlapping windows (32 px overlap) and the probabilities are averaged.
4. **Save.** The mask keeps the input's CRS, transform and size. `1` is flood, `0` is non-flood and `255` (declared as NoData) marks invalid pixels, so that they are not reported as dry land.

## Usage

```bash
pip install torch rasterio numpy matplotlib jupyter
export STURM_FLOOD_DIR=/path/to/Dataset   # from https://zenodo.org/records/12748983
jupyter nbconvert --to notebook --execute --inplace flood_prediction_pipeline.ipynb
```

In the notebook:

```python
predict("my_scene.tif", "Sentinel1", "my_scene_flood.tif")
```

## Results

Six tiles per sensor from the test split, picked with a fixed seed among tiles with at least 5% labelled flood. Masks are in `predictions/`, figures in `plots/`.

| Sensor | Pooled IoU | Precision | Recall | Per-tile IoU range |
|---|---|---|---|---|
| Sentinel-1 | 0.461 | 0.651 | 0.613 | 0.08 to 0.75 |
| Sentinel-2 | 0.338 | 0.446 | 0.582 | 0.00 to 0.79 |

Six hand-filtered tiles are a demonstration of the pipeline, not a measure of model quality. Tiles with little or no flood were left out on purpose.

## Observations

- Quality varies far more between tiles than between sensors. Each sensor has both a good tile (IoU above 0.7) and a near miss.
- Sentinel-2 over-predicts on two EMSR465 tiles (63% and 39% predicted against 10% and 6% labelled) and misses the flood on the EMSR407 tile entirely.
- The Sentinel-2 checkpoint scored 0.627 IoU on its validation events, well above what these test tiles show. Its best epoch was the second one, so it may not generalise well to new events.
- Sentinel-1 misses most of the flood on the EMSR275 NOVSKA tile (2% predicted, 14% labelled).

## Limitations

- The threshold is the checkpoint's 0.5; it was not tuned.
- The input must already be scaled like STURM-Flood. Raw Sentinel products need the same processing first.
- Cloud pixels are not detected in Sentinel-2 input.
