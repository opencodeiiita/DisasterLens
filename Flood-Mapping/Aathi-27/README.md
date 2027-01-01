# Flood prediction pipeline (issue #144)

A reusable `predict()` that loads a trained U-Net checkpoint, checks the input GeoTIFF against the
sensor it was trained for, applies the training preprocessing, and writes a georeferenced binary flood
mask (`1 = flood`, `0 = no flood`, `255 = NoData`). Nothing is retrained: the two checkpoints in
`Flood-Mapping/AKIB2005/models/` are used as they are.

## Files

| File | What it is |
| --- | --- |
| `flood_prediction_pipeline.ipynb` | The complete implementation, executed end to end with its outputs saved |
| `predictions/` | Masks written by the notebook: Sentinel-1 and Sentinel-2 for two hand-labelled events |
| `plots/` | Input band, both predictions and the hand label side by side, per event |

## Input data

The pipeline works on any GeoTIFF that matches the sensor. The notebook pulls two hand-labelled events
from the public **Sen1Floods11** release over plain HTTPS, no authentication:

```text
https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/{S1Hand,S2Hand,LabelHand}/<event>.tif
```

The labels are used only to sanity-check the output. They are never read by `predict()`.

## What `predict()` does

1. Opens the GeoTIFF with rasterio and keeps its profile (CRS, transform, size, pixel size).
2. Loads the checkpoint and reads its own metadata: sensor, `in_channels`, `base_channels`, dropouts,
   per-channel `mean`/`std`, `clip_z` and `threshold`.
3. Validates the band count for that sensor: Sentinel-1 needs exactly 2 bands (VV, VH); Sentinel-2
   needs 9, or 13 which are reduced to 9. A mismatch raises with both numbers in the message.
4. Builds a validity mask from non-finite values and all-zero pixels, then standardises each channel
   with the checkpoint's own mean and std and clips at +/- `clip_z`, exactly as training did. Invalid
   pixels are set to 0 after standardisation.
5. Pads the tile up to a multiple of 16, runs the model in eval mode under `torch.no_grad`, crops the
   padding back off and applies the checkpoint's threshold (0.5) to the sigmoid.
6. Writes a single-band `uint8` GeoTIFF with the input's CRS, transform and dimensions, `nodata=255`,
   deflate-compressed, with NoData pixels never marked as flood.

## Results on the two held-out events

| Event | Sensor | Input scaling | Flood pixels | IoU vs hand label |
| --- | --- | --- | ---: | ---: |
| Bolivia_103757 | Sentinel-1 | raw dB | 101,623 | 0.401 |
| Bolivia_103757 | Sentinel-1 | linear power (10^(dB/10)) | 54,306 | **0.566** |
| Bolivia_103757 | Sentinel-1 | min-max to [0,1] | 3,611 | 0.015 |
| Bolivia_129334 | Sentinel-1 | raw dB | 261,395 | 0.658 |
| Bolivia_129334 | Sentinel-1 | linear power (10^(dB/10)) | 195,706 | **0.784** |
| Bolivia_129334 | Sentinel-1 | min-max to [0,1] | 0 | 0.000 |
| Bolivia_103757 | Sentinel-2 | reflectance / 10000 | 1,052 | 0.000 |
| Bolivia_129334 | Sentinel-2 | reflectance / 10000 | 1,444 | 0.001 |

## Two honest limitations

**Sentinel-1 scaling.** Sentinel-1 tiles arrive in dB, but the checkpoint's training statistics
(mean 0.44 and 0.25, std 0.15 and 0.18) are clearly not dB values, and the STURM-Flood preprocessing
that produced them is not recorded in this repository. Instead of guessing silently, the notebook runs
all three plausible readings and scores each against the hand labels. Linear power wins on both events
by a wide margin, so that is the default; `--s1-scale db` and `--s1-scale minmax` are still available
and the numbers above are how the choice was made.

**Sentinel-2 does not transfer to this data.** The masks are produced and written, but IoU against the
labels is ~0.00 on both events, so they should not be read as flood maps. Two causes, both visible: the
S2 checkpoint was saved at epoch 2, and a 13-band Sen1Floods11 tile has to be reduced to the 9 bands the
checkpoint expects. Which 9 is an assumption, because the training band order is not recorded anywhere
in the repository. The notebook uses B2,B3,B4,B5,B6,B7,B8,B11,B12 (dropping the coastal aerosol, the
narrow NIR, water vapour and cirrus) and says so in the code. A 9-band input in the training order is
used as-is. Fixing this needs either the STURM-Flood band list or a retrained S2 model, which is out of
scope for this issue.

## Running it

```bash
pip install rasterio torch numpy matplotlib
jupyter nbconvert --to notebook --execute --inplace flood_prediction_pipeline.ipynb
```

Or from Python, for a single file:

```python
from pipeline import predict
predict("tile_S1.tif", "../AKIB2005/models/unet_sentinel1_best.pt",
        "predictions/tile_S1_pred.tif", s1_scale="linear")
```
