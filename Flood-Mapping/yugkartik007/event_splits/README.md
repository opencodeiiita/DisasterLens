# 🌊 Event-Based Dataset Splitting — yugkartik007

Contribution to [DisasterLens Issue #83](https://github.com/opencodeiiita/DisasterLens/issues/83)
(competitive): leakage-free **event-level** train/validation/test splitting for the
**STURM-Flood** dataset (Sentinel-1 SAR + Sentinel-2 optical tiles, CEMS flood masks).

## Methodology

1. **Event ID extraction.** Every STURM-Flood tile follows the Copernicus EMS naming
   convention `EMSRCODE_AOICODE_XXX.tif`; the `EMSRCODE` prefix (e.g. `EMSR416`) is the
   unique flood-event ID (60 global events). The AOI code is kept as a separate column
   for traceability. If the archive ships `*_metadata.csv` files, the notebook
   cross-checks filename-derived events against them.
2. **Event-level, not tile-level, splitting (70/15/15).** Tiles within one event share
   landscape, sensor pass and atmosphere; a random tile split would leak. We therefore
   split **events** at 70/15/15 and every tile inherits its event's split. Sentinel-1
   and Sentinel-2 tiles of the same event share the tile stem and are assigned to the
   same split — no cross-modality leakage.
3. **Stratification.** Events are stratified by their mean water fraction (quartile
   bins; NoData=99 excluded) so each split sees similar flood prevalence; falls back to
   a plain random event split when a stratum holds < 2 events (sklearn requirement).
4. **Full pixel scan, NoData excluded.** Every ground-truth mask in each split is read
   once; water % is computed over **valid** pixels only (`value != 99`), matching the
   STURM-Flood convention. Per-tile `valid_px / water_px / nodata_px` counts are
   reported in `splits.csv`.
5. **Reproducibility.** Fixed seed (42); re-running the notebook regenerates the
   identical `splits.csv`.

## Deliverables

| File | Contents |
|---|---|
| `event_based_splitting.ipynb` | Executed pipeline: inventory → event split → full-scan water stats → overlap verification |
| `splits.csv` | One row per image tile: `tile_id`, `event_id`, `aoi_code`, `sensor`, `split`, `valid_px`, `water_px`, `nodata_px`, `tile_water_pct` |
| `summary_report.md` | Image/event counts, water % and NoData px per split (NoData=99 excluded) + overlap check |
| `README.md` | This file — methodology, data source, reproduction steps |

## Verifying event overlap

The notebook ends with an explicit check that `train ∩ val`, `train ∩ test`, and
`val ∩ test` all have **zero** shared events; the split is also enforced
by construction (an event is assigned to exactly one split).

## Data & Reproducing

The dataset (~4 GB) is **not** committed to this repo, per the issue guidelines.
Download [STURM-Flood from Zenodo (DOI 10.5281/zenodo.12748982)](https://doi.org/10.5281/zenodo.12748982),
extract it, and set `DATA_DIR` in the first code cell of the notebook.
With `DATA_DIR` unset the notebook runs in a clearly-labeled **demo mode** on a
synthetic tree that mimics the real layout (event-prefixed filenames, S1/S2 pairs,
NoData=99 masks), so the pipeline and deliverables are produced end-to-end.

```bash
pip install numpy pandas matplotlib rasterio scikit-learn
jupyter lab event_based_splitting.ipynb
```

## Citations

- Notarangelo, N. M., Wirion, C., & van Winsen, F. (2025). *STURM-Flood: a curated
  dataset for deep learning-based flood extent mapping leveraging Sentinel-1 and
  Sentinel-2 imagery.* Big Earth Data. [DOI 10.1080/20964471.2025.2458714]
- Dataset: [Zenodo DOI 10.5281/zenodo.12748982](https://doi.org/10.5281/zenodo.12748982) (CC BY-SA 4.0)
