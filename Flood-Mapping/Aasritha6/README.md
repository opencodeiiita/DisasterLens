# FloodMapper workspace — Aasritha6

Kota Aasrita ([@Aasritha6](https://github.com/Aasritha6)), IIIT Sri City

## Dataset source

**STURM-Flood** (Notarangelo, Wirion & van Winsen), on Zenodo: <https://doi.org/10.5281/zenodo.12748983>, licensed CC BY 4.0. The same data is mirrored on Kaggle as *Satellite Imagery Dataset for Flood Mapping*. The dataset paper is in *Big Earth Data* (2025): <https://doi.org/10.1080/20964471.2025.2458714>.

The dataset is one 4 GB `Dataset.zip`. Nothing from it is committed here. The notebook reads the zip's file list over HTTP range requests and extracts only a reproducible random sample (seed 42, 30 Sentinel-1 and 30 Sentinel-2 tiles with their masks, about 45 MB) into a local `data/` folder.

## Approach

1. **Understand the data first (Issue #41).** Folder structure, metadata, GeoTIFF properties, mask values, and how image values differ between water and dry pixels.
2. **Prepare the inputs.** Turn masks into binary water labels (value > 0, as in the official STURM-Flood code), handle nodata, scale each band using statistics from the training split only, and split by flood event (`ems_code`), not by tile, so tiles from one flood never appear in both train and test.
3. **Simple baseline.** A threshold on Sentinel-1 band 1 and a water index on Sentinel-2, to get a number any model has to beat.
4. **Segmentation model.** A small U-Net per sensor, evaluated with IoU and F1 for the water class, not only pixel accuracy (most pixels are dry).

## How to run

```sh
pip install rasterio numpy pandas matplotlib remotezip jupyter
jupyter notebook floodmapper_exploration.ipynb
```

The first cell downloads the sample. If you already have `Dataset.zip` extracted, set `DATA` to the folder containing `Dataset/` and skip that cell.

## Exploration summary (Issue #41)

### Structure

| Folder | Files |
| --- | ---: |
| `Dataset/Sentinel1/S1` | 21,602 |
| `Dataset/Sentinel1/Floodmaps` | 21,602 |
| `Dataset/Sentinel2/S2` | 2,675 |
| `Dataset/Sentinel2/Floodmaps` | 2,675 |
| `Dataset/Sentinel1_metadata.csv`, `Dataset/Sentinel2_metadata.csv` | 1 each |

Every image has a mask with the same file name, and every mask has an image (0 unpaired files in either sensor).

The metadata has one row per tile: Copernicus EMS activation (`ems_code`), area of interest, flood map ID, event type, country, tile ID, EPSG code, flood-map date and satellite date. Sentinel-1 covers 47 activations in 27 countries, and Sentinel-2 covers 29 activations in 19 countries. Event types are riverine, flash and coastal floods, plus ice-jam floods for Sentinel-1 only. The two CSVs name the satellite time differently: `sentinel_date` for Sentinel-1 and `sentinel_timestamp` for Sentinel-2.

### GeoTIFF properties (sample)

| | Bands | Size | dtype | nodata | Pixel |
| --- | ---: | --- | --- | --- | --- |
| Sentinel-1 image | 2 | 128×128 | float32 | 0.0 | 10 m |
| Sentinel-1 mask | 1 | 128×128 | uint8 | 99 | 10 m |
| Sentinel-2 image | 9 | 128×128 | float64 | none (29 tiles), NaN (1 tile) | 10 m |
| Sentinel-2 mask | 1 | 128×128 | int32 | 99 | 10 m |

- Each event is stored in its own UTM zone: 11 different EPSG codes in the Sentinel-1 sample and 10 in the Sentinel-2 sample. Every image lines up exactly with its mask (same CRS, transform and size for all 60 pairs).
- The bands have no names in the files. Following the official STURM-Flood visualisation code, Sentinel-2 bands 3, 2, 1 are shown as red, green, blue.
- The values are already scaled, not raw backscatter or reflectance. Sentinel-1 ranges from about −0.48 to 1.14, and Sentinel-2 from about −1.55 to 6.6, with negative values in every band. No NaNs were found in the sample, and almost no exact zeros, even though Sentinel-1 declares 0 as nodata.

### Masks

- The masks are not just 0/1. Sentinel-1 masks contain 0, 1, 2 and 5; Sentinel-2 masks contain 0 to 5. The official code treats every value above 0 as water, so I used that.
- The values behave differently. In Sentinel-1, value 5 pixels are much darker (median band 1 = 0.18) than value 1 (0.39), value 2 (0.47) and dry land (0.51). Sentinel-2 shows the same pattern: on band 7, value 5 has median −0.26 and value 3 has 0.16, while value 1 has 0.70 and dry land 1.94. So the nonzero values probably mark different kinds of water. Values 1 and 2 overlap a lot with dry land, which is why the water histogram for Sentinel-1 has two peaks. This is worth checking against the dataset paper before training, because merging them may make the labels noisy.
- Water is a minority: the median tile is about 11% water for Sentinel-1 and about 4% for Sentinel-2. Every sampled tile has some water, but a few are 100% water. Pixel accuracy alone would look good for a model that predicts "dry" everywhere.
- The flood map and the satellite image are not always from the same moment. For Sentinel-1 the median image is 2.3 days before the flood map, with a range from 14 days before to 10 days after. For Sentinel-2 the median gap is close to zero, but the range is still −9 to +10 days. Some masks may not match what the image actually shows.

### Visualisations

The notebook shows partly flooded Sentinel-1 tiles (both bands and the mask) and Sentinel-2 tiles (RGB, band 7 and the mask), plus a histogram of Sentinel-1 band 1 for water vs dry pixels. In Sentinel-2, water is clearly dark in band 7 and matches the mask edges well. In Sentinel-1, flooded areas are darker but speckled, so the boundary is much harder to see by eye.

### What this means for the next steps

- Split by event, not by tile.
- Use IoU/F1 for water and consider class weights.
- Decide deliberately whether mask values 1 and 2 should count as water.
- Expect Sentinel-1 to be harder than Sentinel-2. That matches the dataset paper's reported U-Net results: 83.6% accuracy for Sentinel-1 vs 92.8% for Sentinel-2.

## AI assistance

Claude (Anthropic) wrote the notebook code, ran it on the real STURM-Flood data, and drafted this README from the notebook's outputs.
