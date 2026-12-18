# STURM-Flood exploration — Pranay207

**Contributor:** Lakshmi Pranay Tej Ravulakol ([Pranay207](https://github.com/Pranay207))

This extends my [issue #1 workspace](https://github.com/opencodeiiita/DisasterLens/pull/31)
for [issue #41](https://github.com/opencodeiiita/DisasterLens/issues/41).
The executed [floodmapper.ipynb](floodmapper.ipynb) contains the acquisition code,
archive and metadata audits, Rasterio inspection, per-band statistics, and a
12-panel figure of four real image/mask pairs. The earlier synthetic exercise
remains in a separate appendix.

## Data and attribution

Source: [STURM-Flood v1.0.0 on Zenodo](https://zenodo.org/records/12748983),
DOI `10.5281/zenodo.12748983`, data license **CC BY 4.0**. The notebook's
visualizations are derived from these data. Please credit Notarangelo, N. M.,
Wirion, C., and van Winsen, F. (2025),
[STURM-Flood study](https://doi.org/10.1080/20964471.2025.2458714).
This is the original source linked by the [FloodMapper README](../README.md).

The ZIP is 3,985,215,183 bytes. The notebook fetches its central directory,
both CSVs, and selected GeoTIFFs using HTTP Range requests. Extracted files are
checked against ZIP CRC32 and length, with SHA-256 recorded in the outputs.
The published full-archive MD5 is documented but **has not been recomputed**.
Raw imagery, CSVs, and the index are cached outside the repository.

## Archive and metadata audit

| Sensor | Metadata rows | Image/mask pairs | EMS events | Duplicate tile IDs | Unmatched IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sentinel-1 | 21,602 | 21,602 | 47 | 0 | 0 |
| Sentinel-2 | 2,675 | 2,675 | 29 | 0 | 0 |

The union contains **60 EMS events**. These are full CSV and archive-inventory
checks, not a pixel-level inspection of all tiles. The CSV acquisition columns
differ: Sentinel-1 uses `sentinel_date`; Sentinel-2 uses `sentinel_timestamp`.

## Four illustrative pairs

For each sensor, select the first CSV row and the last row from a different
event and country. This gives four examples, not a random or statistically
representative sample. Each image matches its mask's dimensions, CRS, affine
transform, and 10 m resolution.

| Sensor / country | Tile | Flood label 1 | All-water labels 1–5 | Acquisition minus floodmap |
| --- | --- | ---: | ---: | ---: |
| S1 / Italy | `EMSR260_02VIADANA_2_1_2_2.tif` | 0.00% | 22.91% | −1.988 days |
| S1 / Australia | `EMSR637_AOI16_4_5_1_1.tif` | 27.14% | 28.64% | −14.450 days |
| S2 / Spain | `EMSR279_03ALFARO_17_16_1_1.tif` | 5.57% | 16.53% | −0.379 days |
| S2 / Pakistan | `EMSR629_AOI02_01_13_2_2.tif` | 87.22% | 87.41% | +0.925 days |

Percentages use valid mask cells. Offsets use the unzoned timestamps as written
in the CSVs. They are metadata observations, not proof that all acquisitions
depict the same flood state.

## Findings

- Sample S1 images are `float32`, 2×128×128; S2 images are `float64`,
  9×128×128. The corresponding masks are single-band `uint8` and `int32`.
- Observed mask codes are 0, 1, 2, and 5. The study's Section 2.1.1 identifies
  label 1 as inundation, while labels 2–5 describe other water features.
  Combining them changes the target: the Italian tile has 22.91% combined
  water coverage but no pixels labeled as inundation.
- Masks declare NoData 99; none occurs in these four examples. S1 images
  declare NoData 0, while the S2 examples have no declared NoData value.
  All inspected image cells are finite and valid under their GDAL masks.
- Band descriptions are absent in the inspected GeoTIFFs. The notebook keeps
  one-based band indices and follows the authors' 3/2/1 S2 RGB display order.
  Some measurements fall outside [0, 1]; display-only percentile stretches
  preserve the original values for statistics.
- The Australian sample's recorded acquisitions differ by about 14.45 days.
  Future experiments should review temporal alignment and split by event or
  geography before fitting preprocessing or a model.

The figure shows S1 band 1 or S2 RGB, raw categorical masks, and overlays of
reference inundation label 1. It contains **no model predictions**. No training,
accuracy, IoU, F1, or dataset-wide class-percentage claims are made here.

## Reproduce

Use Python 3.11+ in a separate environment:

```sh
python -m pip install numpy==2.4.6 rasterio==1.4.4 matplotlib==3.11.2 remotezip==0.12.6 ipykernel nbclient nbformat
```

Open `floodmapper.ipynb` in Jupyter and run all cells. Data defaults to
`~/.cache/sturm-flood`. To use a different external directory, set
`STURM_DATA_DIR` before starting the kernel. A custom trusted CA bundle can
be supplied with `STURM_CA_BUNDLE`; certificate checks remain enabled.

For command-line execution from this folder with the same Python environment:

```sh
python -c "import nbformat,sys; from nbclient import NotebookClient; from jupyter_client import KernelManager; p='floodmapper.ipynb'; n=nbformat.read(p,4); k=KernelManager(kernel_name='python3'); k.kernel_spec.argv[0]=sys.executable; c=NotebookClient(n,km=k,timeout=120); c.execute(); nbformat.write(n,p); k.shutdown_kernel(now=True)"
```

Validation: **10 code cells executed, 0 error outputs**, one embedded figure,
22 band summaries, and 10 source members verified. The notebook records the
exact sample paths, hashes, metadata, class counts, and tested package versions.
