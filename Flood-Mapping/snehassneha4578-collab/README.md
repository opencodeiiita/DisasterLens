# FloodMapper — GeoTIFF Integrity Audit

## Contributor
GitHub: https://github.com/snehassneha4578-collab

## Objective
Perform a comprehensive geospatial integrity audit of STURM-Flood
satellite imagery and corresponding flood masks.

## Dataset
- Kaggle: https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping
- Zenodo: https://zenodo.org/records/12748983

Download the dataset separately. Large datasets and model weights
must not be uploaded to this repository.

## Notebook
`flood_geotiff_integrity_audit.ipynb`

Planned checks:
1. Dataset and manifest inspection.
2. Image and mask file existence.
3. Raster dimensions and band counts.
4. Coordinate reference systems.
5. Affine transforms and geographic bounds.
6. Pixel resolution.
7. NoData metadata.
8. Sensor-wise integrity summaries.
9. Export of audit results.

## Dependencies
Python 3.10 or later.

Install:
`pip install rasterio pandas numpy matplotlib`

## Audit Results

The notebook was executed against the extracted STURM-Flood dataset.

| Sensor | Image-mask pairs | Aligned |
|---|---:|---:|
| Sentinel-1 | 21,602 | 21,602 |
| Sentinel-2 | 2,675 | 2,675 |
| Total | 24,277 | 24,277 |

All 24,277 audited pairs received the ALIGNED status.

The audit checks include:
- Image and mask file existence.
- Raster dimensions and band counts.
- Coordinate reference systems and metadata EPSG.
- Affine transforms and geographic bounds.
- Pixel resolution.
- NoData metadata recording.
- Sensor-wise integrity summaries.

No missing-file, mismatch, or read-error statuses appeared in the exported audit.

### Generated Results

The notebook exports two CSV files outside this repository:

- STURM-Flood-audit-results/geotiff_integrity_audit.csv
- STURM-Flood-audit-results/geotiff_integrity_summary.csv

Large datasets and generated audit files are not included in this contributor workspace.

## Status

Initial dataset integrity audit completed and executed successfully.
The results above reflect the extracted dataset used during execution.
