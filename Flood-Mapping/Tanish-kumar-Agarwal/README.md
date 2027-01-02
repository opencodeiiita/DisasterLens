# Flood prediction pipeline

My workspace for Issue 8 (#144). `flood_prediction_pipeline.ipynb` has a `predict()` function that turns a Sentinel-1 or Sentinel-2 GeoTIFF into a flood mask GeoTIFF in the same map position.

No model is trained here. The U-Net checkpoints, and the network code needed to load them, are **@s4meer-dev**'s work from #124. They are read from `../s4meer-dev/models/` and not copied.

## Usage

```python
mask = predict("scene.tif", "sentinel2", "scene_flood.tif")
```

| Sensor | Bands needed |
|---|---|
| `"sentinel1"` | 2 |
| `"sentinel2"` | 9 |

The mask holds `1` = flood, `0` = non-flood and `255` = NoData. It keeps the input's CRS, transform and size. `threshold` is 0.5 by default.

To run the notebook, install `torch rasterio numpy pandas matplotlib`, download the [STURM-Flood dataset](https://zenodo.org/records/12748983) and point `FLOODMAPPER_DATA_DIR` at the unzipped `Dataset` folder.

## How it works

1. **Check the input.** A wrong sensor name or band count is an error, and no file is written.
2. **Find bad pixels.** NaN or infinity in any band, 0 in every band, or the file's own NoData value. These become 255 in the mask.
3. **Normalise as in training.** `(x - mean) / std` with the values saved in the checkpoint, clip to -10..10, bad pixels set to 0.
4. **Predict in windows.** The models were trained on 128 x 128 tiles, so bigger images are cut into 128 x 128 windows that overlap by half, and the probabilities are averaged, with the middle of each window counting more than its border. Smaller images are padded.
5. **Save** the mask as a compressed GeoTIFF.

## Results

87 tiles from the test events in `s4meer-dev/splits.csv`, which were not used to train or choose the models (`tiles.csv`, scores in `results.csv`):

| Sensor | Tiles | IoU | Precision | Recall |
|---|---|---|---|---|
| Sentinel-1 | 47 | 0.267 | 0.435 | 0.408 |
| Sentinel-2 | 40 | 0.335 | 0.413 | 0.638 |

This is a small sample that leans towards flooded tiles, so it shows that the pipeline works, not how good the models are. The `s4meer-dev` README has the full test results.

![Sentinel-1](plots/sentinel1_predictions.png)
![Sentinel-2](plots/sentinel2_predictions.png)

## Observations

- **Quality changes a lot from flood to flood.** The best tiles reach an IoU above 0.8, while others miss the flood completely. The figures go from worst to best on purpose.
- **Overlapping windows did not raise the score.** Over five 256 x 256 mosaics per sensor they were about equal to predicting each tile alone (IoU 0.374 against 0.381 on Sentinel-1, 0.620 against 0.621 on Sentinel-2). One Sentinel-1 mosaic got clearly worse, 0.048 against 0.107. I kept the overlap because separate tiles leave straight cuts where two tiles meet, which you can see below.

  ![Mosaics](plots/mosaics.png)

- **Units matter.** The models expect STURM-Flood scaling, where Sentinel-2 values are roughly 0 to 5. A raw 0-10000 image would give a wrong mask without any error, so `predict()` warns when most values are far outside the training range.

## Limits

- The whole image is read into memory, so a full Sentinel-2 scene should be cut into pieces first.
- Band order cannot be checked, because the dataset's files have no band names. Only the number of bands is.
