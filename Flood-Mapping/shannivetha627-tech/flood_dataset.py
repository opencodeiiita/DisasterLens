
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader


class FloodDataset(Dataset):

    def __init__(self, root_dir, sensor, split):
        self.image_dir = (
            Path(root_dir) / sensor / split / "images"
        )
        self.mask_dir = (
            Path(root_dir) / sensor / split / "masks"
        )

        self.image_files = sorted(self.image_dir.glob("*.tif"))

        if not self.image_files:
            raise FileNotFoundError(
                f"No images found in {self.image_dir}"
            )

        self.samples = []

        for image_path in self.image_files:
            mask_path = self.mask_dir / image_path.name

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Missing mask: {mask_path}"
                )

            self.samples.append((image_path, mask_path))

    def __len__(self):
        return len(self.samples)

    def normalize_image(self, image):
        """Normalize each band using its own 2nd and 98th percentiles."""

        image = image.astype(np.float32)
        image = np.nan_to_num(
            image, nan=0.0, posinf=0.0, neginf=0.0
        )

        normalized = np.zeros_like(image, dtype=np.float32)

        for band in range(image.shape[0]):
            values = image[band]
            low, high = np.percentile(values, [2, 98])

            if high > low:
                values = np.clip(values, low, high)
                normalized[band] = (
                    (values - low) / (high - low)
                )

        return normalized

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        # Read satellite image
        with rasterio.open(image_path) as src:
            image = src.read().astype(np.float32)

        # Read flood mask
        with rasterio.open(mask_path) as src:
            mask = src.read(1)

        if image.shape[1:] != mask.shape:
            raise ValueError(
                f"Image/mask shape mismatch: {image_path.name}"
            )

        image = self.normalize_image(image)

        # Class 99 is ignored.
        valid = mask != 99

        # Class 0 = non-water; classes 1-5 = water.
        target = (mask > 0) & valid

        image = torch.from_numpy(
            image.copy()
        ).float()

        target = torch.from_numpy(
            target.astype(np.float32)
        ).unsqueeze(0)

        valid = torch.from_numpy(
            valid.astype(np.float32)
        ).unsqueeze(0)

        return image, target, valid


if __name__ == "__main__":

    ROOT = "data/sturm_flood"

    for sensor in ["Sentinel1", "Sentinel2"]:

        print(f"\nTesting {sensor}")

        dataset = FloodDataset(
            root_dir=ROOT,
            sensor=sensor,
            split="train"
        )

        loader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0
        )

        images, masks, valid = next(iter(loader))

        print("Dataset samples:", len(dataset))
        print("Image batch shape:", tuple(images.shape))
        print("Mask batch shape:", tuple(masks.shape))
        print("Valid pixels shape:", tuple(valid.shape))
        print("Image range:", images.min().item(),
              "to", images.max().item())
        print("Water pixels:", masks.sum().item())
        print("Valid pixels:", valid.sum().item())
