# FloodMapper workspace · raghul-2403

This workspace starts with an inventory of the imagery and labels on disk. Run `floodmapper_setup.ipynb` from this folder and set `FLOOD_DATA_DIR` to the extracted dataset directory before starting the Jupyter kernel. The notebook uses only the Python standard library and does not download data.

## Dataset

- [Satellite Imagery Dataset for Flood Mapping on Kaggle](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- [Original Zenodo record](https://zenodo.org/records/12748983)

See the original record for licensing and usage conditions. Keep source imagery outside Git. Only the two prediction masks are included here.

## Experiment plan

1. Inspect the directory layout and verify that image tiles match their flood masks for each sensor.
2. Split by flood event before sampling pixels. Keep validation and test events separate from training.
3. Train separate Sentinel-1 and Sentinel-2 baselines and compare flood-class precision, recall, and intersection over union on validation events. Reserve the test events for final evaluation.

## Flood prediction · issue #144

Open [predict.ipynb](predict.ipynb) from this directory in a Python 3.12 Jupyter kernel. Install the tested packages with `python -m pip install torch==2.6.0 rasterio==1.5.2 numpy==2.2.6`. Set `FLOOD_DATA_DIR` to the extracted dataset root before launching Jupyter. To run just the two examples, that directory only needs the following files from the Kaggle dataset above.

| Input under Dataset/ | Output | CRS | Predicted flood pixels |
| --- | --- | --- | ---: |
| Sentinel1/S1/EMSR260_02VIADANA_2_1_2_2.tif | [Radar mask](predictions/Sentinel1_mask.tif) | EPSG:32632 | 953 / 16384 |
| Sentinel2/S2/EMSR407_AOI01_03_13_2_1.tif | [Optical mask](predictions/Sentinel2_mask.tif) | EPSG:32630 | 89 / 16384 |

Both are held-out examples in [the event splits](../AKIB2005/splits.csv). The radar example has more predicted flood pixels. The events and locations differ, so the counts do not compare model quality. No labels were used to select a threshold or score the models.

### Prediction previews

Blue marks predicted flooding and cream marks predicted non-flood areas. Each source pixel is shown as a 4 × 4 block. Use the GeoTIFFs linked above for mapping.

| Sentinel-1 · Radar | Sentinel-2 · Optical |
| --- | --- |
| ![Radar mask with 953 predicted flood pixels](predictions/Sentinel1_preview.png) | ![Optical mask with 89 predicted flood pixels](predictions/Sentinel2_preview.png) |

### Use another image

Run the model and function cells, then call `predict("scene.tif", "Sentinel1", "outputs/scene_mask.tif")` with a new output path. Use Sentinel1 for VV/VH and Sentinel2 for nine optical bands in the original dataset order. Do not rescale the inputs. If using a sparse checkout, include [AKIB2005/models](../AKIB2005/models) or pass its location as `model_dir`.

The model follows [AKIB2005’s training notebook](../AKIB2005/unet_flood_segmentation.ipynb) and loads the existing best weights, channel statistics, clipping limit and threshold without retraining. Each 128 × 128 window yields a single unsigned byte band. Values 0 and 1 mean non-flood and flood. Value 255 marks invalid pixels so missing coverage is distinguishable from dry ground. Independent windows can produce seams on larger rasters.

Run all cells to regenerate the two outputs and verify grid preservation, mask codes, invalid pixels, partial windows and input validation. The example cell replaces the two named prediction files.
