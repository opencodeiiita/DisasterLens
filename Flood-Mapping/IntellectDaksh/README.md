# FloodMapper — IntellectDaksh Workspace

## STURM-Flood Dataset Exploration Summary

Explored representative Sentinel-1 SAR and Sentinel-2 optical GeoTIFF tiles + paired flood masks from the **STURM-Flood** dataset (Zenodo `12748983`, `48,556` files total: `21,602` S1 pairs and `2,675` S2 pairs).

### Key Findings (`rasterio` Inspection)
- **Sentinel-1 (`EMSR260_02VIADANA_2_1_2_2.tif`):**
  - Image: `(2, 128, 128)`, `float32`, `EPSG:32632`, `nodata = 0.0`, range `[-0.1452, 0.8356]`.
  - Floodmap: `(1, 128, 128)`, `uint8`, `nodata = 99.0`, class distribution `{0: 77.09%, 2: 22.31%, 5: 0.59%}`.
- **Sentinel-2 (`EMSR279_03ALFARO_17_16_1_1.tif`):**
  - Image: `(9, 128, 128)`, `float64`, `EPSG:32630`, `nodata = None`, range `[-0.4631, 4.5258]`.
  - Floodmap: `(1, 128, 128)`, `int32`, `nodata = 99.0`, class distribution `{0: 83.47%, 1: 5.57%, 2: 10.97%}`.
- **Observations:**
  1. Flood masks are multi-class / nodata-encoded (`0`, `1`, `2`, `5`, `nodata=99`) rather than pure `0/1` binary masks, so preprocessing must explicitly map valid water/flood classes and ignore `nodata=99`.
  2. S1 has `2` SAR bands (`float32`) whereas S2 has `9` multispectral bands (`float64`) with negative/above-1 values, requiring per-sensor normalization.
  3. Non-background flood pixels occupy ~16–23% of sample tiles, motivating hybrid **BCE + Soft Dice** loss.

## Files
- `flood_segmentation_baseline.ipynb`: Executed Jupyter Notebook with `rasterio` metadata checks, class distribution stats, and 2×2 Sentinel-1/Sentinel-2 + mask visualizations.
