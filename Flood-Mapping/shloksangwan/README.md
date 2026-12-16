# FloodMapper: shloksangwan

## Goal

Mark which pixels of a satellite image are flooded, starting with a simple method and moving to a learned model only if it scores better.

## Dataset source

[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11): Sentinel-1 radar and Sentinel-2 optical image chips from flood events around the world, with water labels. I plan to start with the hand-labelled chips. Radar is useful here because it sees through cloud, which is common during floods.

The data is not stored in this repo. No large files or model weights will be committed.

## Approach

1. **Prepare:** load the Sentinel-1 VV and VH bands and mask out pixels with no data.
2. **Baseline:** mark a pixel as water when its VH value is below a threshold, chosen on the training split only.
3. **Classical model:** a Random Forest on VV, VH and their difference.
4. **Deep learning:** a small U-Net, compared against both methods above.
5. **Evaluate:** IoU and F1 for the water class on the test split, because accuracy is misleading when most pixels are dry. I will also look at where each method fails.

Permanent water such as rivers and lakes also shows up as water, so telling it apart from flooding is a later step.

## Files

- `flood_mapping.ipynb`: the threshold baseline and the scoring functions, checked on a small made-up image. No real data has been run yet.

Needs Python 3 and NumPy.
