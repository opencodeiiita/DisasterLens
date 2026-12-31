# FloodMapper — Flood Prediction Pipeline (`iamArun24`)

Individual workspace for the **FloodMapper** module of DisasterLens.

This workspace implements **Issue #144 — Build the Flood Prediction Pipeline**: a reusable
`predict()` that loads the U-Net checkpoints trained in **Issue #124** and turns a Sentinel-1 or
Sentinel-2 GeoTIFF into a **georeferenced binary flood mask**.

Nothing is retrained here. The checkpoints are loaded read-only from
`Flood-Mapping/AKIB2005/models/`, and every preprocessing step uses the statistics stored inside
them, so inference reproduces training exactly.

---

## What the pipeline does

| Step | Implementation | Why |
| --- | --- | --- |
| 1. Read | `rasterio` reads bands, CRS, affine transform, size and NoData | everything downstream needs the georeferencing |
| 2. Validate bands | 2 bands → Sentinel-1 (VV, VH), 9 bands → Sentinel-2 (B02–B12); a mismatch raises `SensorMismatchError` | the checkpoint has a fixed input channel count, so a wrong sensor silently produces garbage |
| 3. Validity mask | pixel is valid only if every band is finite, not the raster NoData value, and not all-zero | the training loader used the same rule (`valid_mask`), so the model never scores pixels it was never trained on |
| 4. Normalise | `(x - mean) / std` per band from the checkpoint, clip to `[-10, 10]`, zero at invalid pixels | identical to `apply_standardize_inplace` in the training notebook |
| 5. Infer | U-Net over 128×128 windows, edge-padded to a multiple of 16 and cropped back, `sigmoid`, threshold from the checkpoint | any raster size works, not just the 128×128 training tiles |
| 6. Write | single-band `uint8` GeoTIFF, `1` = flood, `0` = non-flood, `255` = NoData, with the input's CRS, transform and dimensions | the mask drops straight onto the source imagery in a GIS, no reprojection |

Two decisions worth stating:

* **NoData is not "dry land".** Training excluded NoData pixels from the loss, so the mask marks
  them `255` and they are excluded from flood statistics. `--strict-binary` writes `0/1` only when
  a strictly binary raster is needed.
* **The threshold comes from the checkpoint** (0.5) but can be overridden with `--threshold`
  without touching the weights.

## Workspace structure

```text
Flood-Mapping/iamArun24/
├── predict.py                        # reusable pipeline + CLI (predict(), FloodUNet, preprocessing)
├── flood_prediction_pipeline.ipynb   # executed notebook: explanation, real predictions, checks
├── data/samples/
│   ├── S1/  four Sentinel-1 tiles + reference floodmaps
│   └── S2/  four Sentinel-2 tiles + reference floodmaps
├── predictions/
│   ├── *_image_floodmask.tif          # binary masks (uint8, 1/0/255, georeferenced)
│   ├── *_image_floodmask_probability.tif
│   └── prediction_overview_s1.png / prediction_overview_s2.png
├── floodmapper.ipynb                 # original workspace setup notebook
└── README.md
```

## Dataset

The models were trained on [STURM-Flood](https://zenodo.org/records/12748983) (see
`Flood-Mapping/README.md`): 128×128 tiles at 10 m, 21,602 Sentinel-1 tiles with 2 bands and 2,675
Sentinel-2 tiles with 9 bands, plus one floodmap mask per tile (labels `0`–`5`, `99` = NoData).

The eight tiles committed under `data/samples/` (≈5 MB) come from the **event-disjoint test split**
in `Flood-Mapping/AKIB2005/splits.csv`, i.e. tiles the checkpoints never saw during training or
model selection. Each tile keeps its reference floodmap so every number below can be reproduced.
No other dataset files are committed. The tiles were extracted from the Kaggle mirror of STURM-Flood
linked in `Flood-Mapping/README.md`, because the Zenodo record was not reachable from the machine
that ran the pipeline; the mirror has the same 24,277 tiles (21,602 Sentinel-1 / 2,675 Sentinel-2)
and its per-band means match the `mean` stored in both checkpoints.

## Usage

Command line:

```bash
# one tile, sensor inferred from the band count
python predict.py --image data/samples/S2/EMSR501_AOI01_05_07_1_2_image.tif --output pred.tif

# explicit sensor, probability raster as well
python predict.py --image data/samples/S1/EMSR275_02KUTINA_06_02_1_2_image.tif \
    --sensor sentinel-1 --output pred.tif --save-probability

# a directory of tiles, scored against reference masks
python predict.py --image-dir data/samples/S1 --glob "*_image.tif" --sensor sentinel-1 \
    --output-dir predictions --truth-dir data/samples/S1
```

Python:

```python
from predict import predict, save_mask, score_against_truth

result = predict("tile.tif", sensor="auto")          # or "sentinel-1" / "sentinel-2"
save_mask(result, "tile_floodmask.tif")
print(result.flood_fraction_of_valid, result.threshold)
print(score_against_truth(result, "tile_mask.tif"))
```

`predict()` returns a `PredictionResult` with `mask` (uint8 1/0/255), `probability` (float32),
`valid`, the source `profile`, and the checkpoint metadata it used.

Notebook: `jupyter nbconvert --execute flood_prediction_pipeline.ipynb` — it loads both checkpoints,
walks through the implementation, runs the band-count checks, produces all eight masks, asserts the
georeferencing, tests NoData handling, and checks that the notebook and the CLI agree.

## Results on the eight sample tiles

| Sensor | Tile | Event | Predicted flood (% of valid) | IoU | F1 | Precision | Recall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sentinel-1 | `EMSR275_02KUTINA_06_02_1_2` | Croatia | 36.3 | **0.577** | 0.732 | 0.607 | 0.923 |
| Sentinel-1 | `EMSR333_06CIANCIANA_3_3_1_1` | Italy | 28.6 | 0.351 | 0.520 | 0.387 | 0.792 |
| Sentinel-1 | `EMSR407_AOI02_08_03_2_2` | United Kingdom | 19.8 | 0.297 | 0.458 | 0.357 | 0.638 |
| Sentinel-1 | `EMSR438_AOI01_05_13_1_2` | Uganda | 96.0 | 0.171 | 0.291 | 0.171 | 1.000 |
| Sentinel-2 | `EMSR407_AOI01_11_16_1_2` | United Kingdom | 0.0 | 0.000 | 0.000 | 0.000 | 0.000 |
| Sentinel-2 | `EMSR445_AOI02_02_03_2_2` | Romania / Ukraine | 0.0 | 0.000 | 0.000 | 0.000 | 0.000 |
| Sentinel-2 | `EMSR465_AOI01_11_08_1_2` | Greece | 90.9 | 0.173 | 0.294 | 0.173 | 1.000 |
| Sentinel-2 | `EMSR501_AOI01_05_07_1_2` | Albania | 8.5 | 0.119 | 0.213 | 0.667 | 0.127 |

The tiles were chosen for event diversity and flood content before any prediction was run, not for
their scores. The spread is the honest picture of these checkpoints on unseen events.

## Held-out evaluation (the checkpoints are the bottleneck, not the pipeline)

To separate pipeline errors from model errors, the same pipeline was scored on random tiles from
the Issue #124 splits, using the pipeline's own `score_against_truth` (flood = label `1`, labels
`0` and `2`–`5` = non-flood, `99` ignored):

| Sensor | Split | Tiles | IoU | F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sentinel-1 | validation (60) | 60 | 0.200 | 0.334 | 0.279 | 0.417 |
| Sentinel-1 | **test (150)** | 150 | **0.338** | 0.505 | 0.406 | 0.667 |
| Sentinel-2 | validation (60) | 60 | 0.588 | 0.741 | 0.773 | 0.711 |
| Sentinel-2 | **test (150)** | 150 | **0.151** | 0.263 | 0.177 | 0.511 |

Two things this shows:

1. **The pipeline is faithful.** On the validation tiles it lands within sampling noise of the
   training-time numbers in `AKIB2005/README.md` (Sentinel-1 val IoU 0.147, Sentinel-2 val IoU
   0.627), which is the check that preprocessing, band order and thresholding are right. The
   per-band means of the raw tiles also match the `mean` stored in each checkpoint (max difference
   0.10 in reflectance), which rules out a band-order mismatch.
2. **The checkpoints do not generalise to the test events.** Sentinel-2 drops from 0.588 to 0.151,
   and its precision collapses from 0.773 to 0.177. This is a prevalence shift, not a bug:
   validation tiles average 27 % flood, test tiles 4 %, and the Sentinel-2 checkpoint was frozen at
   epoch 2 of 35 (best validation IoU). It over-predicts flood on dry scenes (12.3 % predicted vs
   4.2 % true) and predicts nothing at all on 27 % of test tiles. This agrees with the independent
   test-set evaluation in `Flood-Mapping/smukherjee-07/results/` (U-Net test IoU 0.136 for
   Sentinel-1, 0.287 for Sentinel-2).

## Observations and limitations

* **Sentinel-1 finds the water but spills over it.** Recall is high (0.42–0.92) and precision low
  (0.17–0.61): speckle in 2-band SAR, plus a large train/validation prevalence shift, makes the
  boundary fuzzy. The Uganda tile is the extreme case — 96 % of the tile labelled flood, precision
  0.171.
* **Sentinel-2 is bimodal on unseen events.** Either it misses the flood entirely (two of four
  sample tiles, and 27 % of the test tiles) or it floods the whole scene. Raising the threshold to
  0.7 lifts test IoU from 0.151 to 0.200 and Sentinel-1 from 0.338 to 0.350 without retraining,
  but a threshold calibrated on validation is the cheap next step, not a fix.
* **Permanent water is a false positive source.** Lakes, wide rivers and harbours are labelled
  flood by both models — the same behaviour the training notes describe.
* **Window artefacts.** Inference runs on 128×128 windows, so a very large scene is processed
  window by window with no overlap averaging; seams are possible on wide flood fronts. Overlap
  averaging is the natural next improvement, and `window` is already a parameter.
* **NoData is preserved, not guessed.** A synthetic NoData corner on a real tile comes back as
  `255`, and the model never invents flood there (checked in the notebook).
* **Georeferencing is exact.** For all eight masks the CRS, affine transform and 128×128 dimensions
  equal the input's, verified by assertion in the notebook rather than assumed.

## Reproducing

1. Download STURM-Flood (`Flood-Mapping/README.md` links the Zenodo record and a Kaggle mirror) if
   you want to run on the full corpus. The eight committed tiles are enough for the notebook.
2. `pip install torch rasterio numpy matplotlib jupyter nbconvert`
3. `cd Flood-Mapping/iamArun24 && jupyter nbconvert --execute flood_prediction_pipeline.ipynb`

The checkpoints are the Issue #124 weights (`Flood-Mapping/AKIB2005/models/`), unchanged.
