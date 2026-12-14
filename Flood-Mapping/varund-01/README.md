# FloodMapper — Event-Aware Random Forest Baseline

A reproducible, pixel-level classical ML baseline for the STURM-Flood dataset. This workspace focuses on **flood extent**, not generic water detection.

## Dataset and target definition

Use the original [STURM-Flood dataset on Zenodo](https://zenodo.org/records/12748983) and the [official dataset repository](https://github.com/STURM-WEO/STURM-Flood). The dataset contains Sentinel-1 SAR and Sentinel-2 optical tiles paired with Copernicus EMS reference masks.

The mask semantics follow the STURM-Flood paper:

| Value | Meaning | Binary baseline target |
| ---: | --- | ---: |
| `0` | Coastline / area of interest | 0 |
| `1` | Flooded areas | **1 (flood)** |
| `2` | River-related features | 0 |
| `3` | Open water | 0 |
| `4` | Reservoirs | 0 |
| `5` | Lakes | 0 |
| `99` | NoData | **Ignored** |

This distinction matters: labeling every non-zero mask pixel as flood would incorrectly count permanent water features as flood. Unknown finite labels are rejected by the helper instead of silently being treated as background.

## What is included

- `flood_baseline.py`: tested helpers for mask conversion, Sentinel feature construction, balanced pixel sampling, event-grouped splits, and NoData-aware binary metrics.
- `flood_baseline.ipynb`: end-to-end Random Forest baseline workflow for either Sentinel-1 or Sentinel-2.
- `test_flood_baseline.py`: unit tests that use synthetic arrays; no satellite-data download is required to run them.

## Reproducible setup

Run commands from the repository root. Install the small set of dependencies used by this workspace:

```bash
python -m pip install numpy pandas scikit-learn rasterio matplotlib jupyter
```

Download and extract STURM-Flood locally under:

```text
Flood-Mapping/varund-01/local-data/Dataset/
├── Sentinel1/
│   ├── S1/
│   └── Floodmaps/
├── Sentinel2/
│   ├── S2/
│   └── Floodmaps/
├── Sentinel1_metadata.csv
└── Sentinel2_metadata.csv
```

This follows the layout used by the official STURM-Flood inference notebook. The `local-data/` and `artifacts/` folders are ignored by Git; do not commit dataset archives, GeoTIFFs, trained model files, or generated outputs.

Open `Flood-Mapping/varund-01/flood_baseline.ipynb` from the repository root. Set `SENSOR` to `Sentinel1` or `Sentinel2` in the configuration cell. The notebook uses a small, configurable number of training, validation, and test tiles so the first run is practical; increase the limits for more thorough experiments.

## Methodology and safeguards

1. **Binary target:** class `1` is the positive flood class; classes `0` and `2–5` are valid non-flood labels; class `99` and non-finite pixels are excluded.
2. **Sensor features:** Sentinel-1 uses the stored `VV`, `VH`, and `VV − VH` channels. Sentinel-2 uses the nine documented bands plus `NDWI` (`B03/B08`) and `MNDWI` (`B03/B11`). The code does not apply a second dB conversion or an assumed reflectance scaling.
3. **Class imbalance:** each tile contributes a capped pixel sample; mixed tiles are sampled evenly, while single-class tiles are preserved. A second global sampling step balances flood and non-flood classes across the pooled training set.
4. **Leakage control:** rows are split by `ems_code` using `GroupShuffleSplit`. No event can occur in more than one of train, validation, and test. Split fractions refer to events, not tile counts.
5. **Evaluation:** the validation split selects the probability threshold; the held-out test split reports precision, recall, F1, IoU, accuracy, and confusion counts. NoData and non-finite predictions are excluded.

The baseline is intended for reproducible comparison and error analysis. It is not an operational flood-warning or emergency-routing system.

## Tests

From this directory:

```bash
python -m unittest -v
```

The tests cover mask semantics, invalid values, Sentinel feature shapes and indices, balanced sampling, event-level split isolation, and metric edge cases. They do not claim a trained model score: the notebook must be run against a local copy of STURM-Flood to produce dataset-specific results.

## References

- Notarangelo, N., Wirion, C., & van Winsen, F. (2025). *STURM-Flood: a curated dataset for deep learning-based flood extent mapping leveraging Sentinel-1 and Sentinel-2 imagery*. [Big Earth Data](https://doi.org/10.1080/20964471.2025.2458714).
- [STURM-Flood official repository](https://github.com/STURM-WEO/STURM-Flood).
- [STURM-Flood dataset record](https://zenodo.org/records/12748983).
