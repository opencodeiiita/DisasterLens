# FloodMapper · Sentinel-1 and Sentinel-2 U-Nets

[Aarav471471](https://github.com/Aarav471471) · [DisasterLens #124](https://github.com/opencodeiiita/DisasterLens/issues/124)

Two independently trained PyTorch models predict water extent on 128×128 satellite tiles. They use single-date imagery, so predictions may include permanent water.

## Validation results

| Sensor | Parameters | Best epoch | Water IoU | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| S1 | 29,849 | 4 / 4 | 0.5501 | 0.7577 | 0.6676 |
| S2 | 30,353 | 1 / 8 | 0.7276 | 0.7796 | 0.9160 |

IoU, precision and recall pool valid pixel counts over **full validation tiles**. The best epoch maximizes water IoU at a fixed probability threshold of 0.5. Test scores are intentionally absent.

![Sentinel-1 training loss and validation IoU](results/S1_curves.png)
![Sentinel-2 training loss and validation IoU](results/S2_curves.png)

## Observations

Sentinel-1 made fewer false water predictions in epoch 2 than in epoch 1 (4,154,182 versus 13,592,321), but it missed more water. Its IoU still increased from 0.4503 to 0.4934. By epoch 4 precision and recall both improved over epoch 2, giving the best IoU of 0.5501. Sentinel-2 training loss fell from 0.7604 to 0.4531 over four epochs while validation IoU fell from 0.7276 to 0.5838. The recall drop explains why a lower training loss alone would make a poor selection rule.

S1 covered 8 validation events. Event IoU ranged from 0.206 (EMSR268, 57 tiles) to 0.690 (EMSR275, 920 tiles). The unweighted event mean was 0.447.

S2 covered 5 validation events. Event IoU ranged from 0.159 (EMSR445, 95 tiles) to 0.862 (EMSR567, 12 tiles). The unweighted event mean was 0.646.

The optical model missed 70,125 water pixels on EMSR445 and detected only 16,466 there. That event deserves inspection before applying a single threshold to new floods. The validation sets cover different event mixes and tile counts, so their scores cannot establish which sensor is better on matched scenes. These are short CPU runs. A useful follow-up would compare larger training crops using the same validation events. The held-out test imagery and masks were never used for model fitting or selection.

## Data and split

Download the [project's Kaggle ZIP](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping) from the [STURM-Flood dataset](https://doi.org/10.5281/zenodo.12748983) by Notarangelo et al. See the [paper](https://doi.org/10.1080/20964471.2025.2458714) for data provenance. Keep the archive outside the repository.

| Sensor | Channels | Train tiles | Validation tiles | Test tiles (filenames only) |
|---|---:|---:|---:|---:|
| Sentinel-1 | 2 | 14,825 | 3,503 | 3,274 |
| Sentinel-2 | 9 | 1,815 | 428 | 432 |

The [event manifest](results/events.csv) assigns all tiles from a given EMSR event to one split across both sensors. With seed 471471, the notebook selects the closest tile proportions to 70/15/15 among 1,000 permutations with 42/9/9 events. These are newly generated splits for this workspace. Use the same manifest for future baselines.

The loader pairs images and flood maps by filename. For valid pixels it follows the [STURM-Flood binary convention](https://github.com/STURM-WEO/STURM-Flood/blob/main/utils/utility.py) of 0 for dry land and positive codes for water. Class 99 and non-finite input pixels are excluded from normalization statistics, loss and scoring. The train and validation masks contained codes 0–5. Non-finite inputs excluded 768 training and 384 validation pixels on Sentinel-2. A unit check verifies zero gradient at class 99.

## Architecture and settings

- Each encoder block uses two 3×3 convolutions with batch normalization and ReLU. Channel widths are 8, 16 and 32 with two 2×2 max-pooling steps. Nearest-neighbour upsampling and concatenated skips recover the original resolution. A 1×1 head emits one water logit.
- Estimate band means and standard deviations on a training-only stride-8 sample. Clip standardized inputs to ±6. Draw one 32×32 crop per training tile per epoch, sharing coordinates and random horizontal flip within a shuffled batch.
- Optimize masked BCE plus 0.5 times soft Dice loss with AdamW, learning rate 0.003, weight decay 0.0001 and batch size 64. The smaller Sentinel-2 set gets more passes. Use 4 CPU threads and deterministic PyTorch operations.

## Reproduce

1. Create a Python 3.12 environment with Jupyter, PyTorch, NumPy, tifffile and Matplotlib. This run used PyTorch 2.16.0+cpu, NumPy 2.3.5, tifffile 2026.12.12 and Matplotlib 3.10.8. Versions and hardware may affect numerical results.
2. Save the original archive as `~/Downloads/flood.zip` or edit `ARCHIVE` in [the notebook](FloodMapper_UNet.ipynb). Leave the ZIP intact. The expected top-level directory is `Dataset/`.
3. Run the notebook in order. It writes new artifacts to `rerun/` and checks both reloaded models against independently accumulated validation counts. The packaged results below come from the same Python functions executed as scripts with decoded arrays cached locally.
4. To review metrics without retraining, consult the histories and event tables. To load a checkpoint, define `FloodUNet` from the notebook, set `OUT = Path('results')` and call `restore('S1')` or `restore('S2')` after defining the helper. Apply the saved mean and standard deviation using `normalize` before prediction.

| Run | Best checkpoint | Epoch history | Event scores | Error maps |
|---|---|---|---|---|
| Radar | [S1](results/S1_best.pt) | [CSV](results/S1_history.csv) | [CSV](results/S1_events.csv) | [PNG](results/S1_examples.png) |
| Optical | [S2](results/S2_best.pt) | [CSV](results/S2_history.csv) | [CSV](results/S2_events.csv) | [PNG](results/S2_examples.png) |

Each checkpoint stores a state dictionary, channel count, normalization statistics, epoch, seed, threshold and validation metrics. Error maps show the first sorted validation tile per event.

Archive SHA-256 for this run: `b264d0c7183756c45a10478b5827ec9a62e9cd1e7abf64a0cbd4c7564f3dd44d`.
