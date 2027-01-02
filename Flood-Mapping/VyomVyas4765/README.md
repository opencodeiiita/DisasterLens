# FloodMapper workspace: VyomVyas4765

**Contributor:** Vyom Vyas ([VyomVyas4765](https://github.com/VyomVyas4765))

This is my workspace for the FloodMapper module of DisasterLens. It has two U-Nets that mark flooded
pixels in satellite tiles, one for Sentinel-1 (radar) and one for Sentinel-2 (optical).

| Model | Best epoch | Validation IoU | F1 | Precision | Recall | Mean IoU, last 10 epochs | IoU if every pixel is marked flood |
|---|---|---|---|---|---|---|---|
| Sentinel-1 | 14 of 30 | **0.478** | 0.647 | 0.659 | 0.636 | 0.416 | 0.255 |
| Sentinel-2 | 47 of 60 | **0.466** | 0.636 | 0.602 | 0.673 | 0.442 | 0.233 |

These are validation scores. I haven't run either model on the test events.

## Dataset

I'm using the **STURM-Flood** dataset, the one linked in the [module README](../README.md):

- **Original source (Zenodo):** https://zenodo.org/records/12748983
- **Kaggle copy:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)

It has 21,602 Sentinel-1 tiles (2 bands) and 2,675 Sentinel-2 tiles (9 bands) from 60 flood events. Each
tile is 128 x 128 pixels at 10 m. The ground truth comes from the Copernicus Emergency Management
Service, and the data is released under CC BY 4.0. The tiles themselves aren't in this repo.

- **Flood is class 1.** Classes 0 and 2 to 5 count as "not flood", and class 99 (NoData) is ignored.
- About a fifth of the pixels are flood: 20.8% for Sentinel-1 and 22.5% for Sentinel-2.

## Approach

### Split by event and by place
Tiles from the same flood look alike, so a random split would put near-copies of training tiles in
validation. Splitting by event code fixes most of that, but not all. I measured the distance between
events and found that different codes can cover the same ground. For example, EMSR275 (Croatia) and
EMSR358 (Bosnia and Herzegovina) have tiles 0.1 km apart.

So I join events whose tiles come within 100 km of each other into one region, and each region goes to
one split for both sensors. Out of 200,000 random ways to share out the regions, I keep the one that is
best balances three things: a 70 / 15 / 15 share of tiles, a similar share of flood in each split, and as
little weight as possible on any single region in validation and test. The closest tiles in different splits are 136 km apart.

| Tiles (share of flood pixels) | Train | Validation | Test |
|---|---|---|---|
| Sentinel-1 | 14,513 (21.2%) | 4,189 (25.5%) | 2,900 (11.8%) |
| Sentinel-2 | 1,913 (22.1%) | 336 (23.3%) | 426 (23.9%) |

The test images are never opened. I only used the test masks to count flood pixels and read tile
positions, which the split needs. The full list is in `splits.csv`.

### Preprocessing
- Each band is standardised with the mean and standard deviation of the training tiles.
- My first plan was to convert Sentinel-1 to dB and add NDWI for Sentinel-2. I dropped both after looking
  at the data: the values are already rescaled and go below zero, so neither formula makes sense on them.
- A few Sentinel-2 pixels have no data (384 in training, 640 in validation). I set them to 0 in the image
  and to class 99 in the label.

### Architecture
Both models are the same U-Net with a different number of input bands:

- four levels down with 32, 64, 128 and 256 channels, then a 512-channel bottleneck, then four levels up
- two 3 x 3 convolutions with batch norm and ReLU at each level
- skip connections, so the fine detail needed for flood edges isn't lost
- one output per pixel, 7.76 million parameters in total

### Loss
Binary cross-entropy + Dice, computed only where the label isn't 99. Dice is there because most pixels
aren't flood, and it doesn't reward predicting "not flood" everywhere. No mask in this dataset actually
contains class 99, so the notebook has a separate check: changing the predictions on pixels labelled 99
doesn't change the loss, and they get no gradient.

### Settings

| Setting | Value |
|---|---|
| Epochs | 30 for Sentinel-1, 60 for Sentinel-2 (it has far fewer tiles) |
| Batch size | 32 |
| Optimiser | AdamW, learning rate 0.001 with cosine decay |
| Augmentation | flips and transpose, small brightness and contrast changes per band |
| Validation IoU | flood class, added up over all validation pixels, cutoff 0.5 |
| Checkpoint | epoch with the best validation IoU |
| Seed | 42 |
| Hardware | Kaggle T4 GPU, about 40 minutes for everything |

## Training curves

![Sentinel-1 training curves](plots/curves_sentinel1.png)
![Sentinel-2 training curves](plots/curves_sentinel2.png)

## Observations

- **Both models learn something useful.** They score about twice the IoU of marking every pixel as flood.
- **New places are much harder than known ones.** At the saved epoch, training IoU is 0.53 for Sentinel-1
  and 0.72 for Sentinel-2, against 0.48 and 0.47 on validation. After epoch 14, Sentinel-1 keeps
  improving on the training tiles but not on validation, so more epochs probably wouldn't help.
- **Validation IoU jumps around.** For Sentinel-1 it moves between 0.17 and 0.48 from one epoch to
  another. The best epoch is partly luck, which is why the table also has the mean of the last 10 epochs.
- **The score depends a lot on the event.** The 2022 Pakistan flood (EMSR629) holds 61% of the
  Sentinel-1 validation flood pixels and 41% of the Sentinel-2 ones, and both models do best on it among
  the large events. Without it the overall IoU would be lower.

| Event | Sentinel-1 IoU | Sentinel-2 IoU |
|---|---|---|
| EMSR629 (Pakistan) | 0.644 | 0.685 |
| EMSR424 (Madagascar) | 0.312 | 0.626 |
| EMSR279 (Spain) | 0.331 | 0.411 |
| EMSR422 (Spain) | no tiles | 0.226 |
| EMSR261 (Germany) | 0.222 | no tiles |

- **Flood water and other water get mixed up.** In the Spanish Sentinel-2 tile below, the model marks
  almost the whole muddy river as flood, while the mask only counts part of it. A single image doesn't
  show what was water before the flood.
- **Sentinel-1 misses a lot in single tiles.** The four tiles below were picked at random from tiles with
  at least 5% flood, one per event. They score between 0.01 and 0.16, far below the overall 0.478. The overall score comes mostly from large
  flooded areas, so it hides how weak the model is on tiles like these.

![Sentinel-1 predictions](plots/predictions_sentinel1.png)
![Sentinel-2 predictions](plots/predictions_sentinel2.png)

## Running it

On Kaggle: import `unet.ipynb`, attach the dataset linked above, choose the T4 GPU and run all cells.
Anywhere else, put the extracted `Dataset` folder next to the notebook. It needs PyTorch, rasterio, pandas,
SciPy and matplotlib. GPU results can differ slightly between runs, even with the same seed.

## Files

- `unet.ipynb`: the split, data loading, U-Net, training and results, with all outputs saved.
- `models/`: the best checkpoint for each sensor. Each file also stores the band means and standard
  deviations, so the model can be used without the training data.
- `plots/`: training curves, predictions and the scores of every epoch as CSV.
- `splits.csv`: the event, region and split of every tile.
- `flood_mapping.ipynb`: my starter notebook from the first issue. It only has the early plan.

## Next

Random Forest and SVM baselines on the same split, then a comparison of all three on the test events.
