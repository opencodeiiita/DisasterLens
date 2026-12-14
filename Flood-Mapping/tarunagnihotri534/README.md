# FloodMapper — STURM-Flood Dataset Exploration (`tarunagnihotri534`)

## Overview
This workspace contains the dataset acquisition and exploratory data analysis (EDA) for **Issue #41: Acquire and Explore the Dataset** on the **STURM-Flood** dataset ([Zenodo Record 12748983](https://zenodo.org/records/12748983)).

- **Notebook:** [flood_mapping.ipynb](./flood_mapping.ipynb)
- **Libraries Used:** `rasterio`, `numpy`, `pandas`, `matplotlib`, `seaborn`

---

## Dataset Structure
The STURM-Flood archive (`Dataset.zip`, ~3.8 GB compressed / ~6.24 GB uncompressed) is organized into:

```text
Dataset/
├── Sentinel1_metadata.csv       # 21,602 tile records x 10 columns
├── Sentinel2_metadata.csv       # 2,675 tile records x 10 columns
├── Sentinel1/
│   ├── S1/                      # 21,602 2-band SAR GeoTIFFs (128x128, float32)
│   └── Floodmaps/               # 21,602 1-band mask GeoTIFFs (128x128, uint8)
└── Sentinel2/
    ├── S2/                      # 2,675 9-band multispectral GeoTIFFs (128x128, float64)
    └── Floodmaps/               # 2,675 1-band mask GeoTIFFs (128x128, int32)
```

---

## Key Findings & Observations

1. **Modality & Scale:** Sentinel-1 has **21,602** tiles (~8.1x more than Sentinel-2's **2,675** tiles), reflecting SAR's cloud-penetrating advantage during active flood events. All tiles are `128x128` pixels at **10 m × 10 m** spatial resolution.
2. **Metadata Completeness & Schema Quirks:** Both metadata CSVs have **0 missing values** and **0 duplicate `tile_id` entries**, but include an `Unnamed: 0` index column, string-typed timestamps, and inconsistent timestamp column naming (`sentinel_date` in Sentinel-1 vs. `sentinel_timestamp` in Sentinel-2).
3. **Temporal Lag:** Median lag between satellite acquisition and Copernicus EMSR floodmap delineation is **55.66 hours** for Sentinel-1 and **1.03 hours** for Sentinel-2 (with some negative lags where floodmap timestamps precede specific tile acquisitions).
4. **Raster Properties & Preprocessing:**
   - **Sentinel-1 (`S1`):** 2 bands (`VV`, `VH`), `float32`, `nodata=0.0`, pre-normalized/standardized values (spanning negative and positive floats).
   - **Sentinel-2 (`S2`):** 9 spectral bands, `float64`, `nodata=None`, pre-normalized/standardized values.
   - **Masks (`Floodmaps`):** 1 band, `nodata=99.0`, but stored as `uint8` for Sentinel-1 and `int32` for Sentinel-2.
   - All inspected image-mask pairs have matching `CRS` (spanning UTM zones such as `EPSG:32630`–`EPSG:32635`), matching spatial bounds, and **0 NaN pixels**.
5. **Severe Pixel-Level Class Imbalance:** Across 24 representative sample tiles (12 S1 + 12 S2 across multiple EMSR events), dry land (`0`) dominates (~74–78% of pixels), while flood water (`2`) is a minority class (~3–5%). Non-analyzed/cloud/invalid classes (`3`, `4`, `5`) also appear and must be masked out during model training and evaluation.
