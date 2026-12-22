"""RFMiD label files, datasets and transforms."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from . import config

# split -> (labels csv, image folder), relative to the dataset root.
SPLITS = {
    "train": (
        "Training_Set/Training_Set/RFMiD_Training_Labels.csv",
        "Training_Set/Training_Set/Training",
    ),
    "val": (
        "Evaluation_Set/Evaluation_Set/RFMiD_Validation_Labels.csv",
        "Evaluation_Set/Evaluation_Set/Validation",
    ),
    "test": (
        "Test_Set/Test_Set/RFMiD_Testing_Labels.csv",
        "Test_Set/Test_Set/Test",
    ),
}

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def read_split(split: str, root: Path | None = None) -> pd.DataFrame:
    """Raw label table of a split: `ID`, `Disease_Risk` and one column per disease."""
    csv_path = Path(root or config.DATA_ROOT) / SPLITS[split][0]
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Download RFMiD (see README) or set RFMID_ROOT."
        )
    return pd.read_csv(csv_path)


def _to_tensor() -> list:
    return [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]


def train_transform(size: int) -> v2.Compose:
    return v2.Compose(
        [
            v2.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation(20),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
            *_to_tensor(),
        ]
    )


def eval_transform(size: int) -> v2.Compose:
    return v2.Compose([v2.Resize((size, size), antialias=True), *_to_tensor()])


class FundusDataset(Dataset):
    """Cached fundus images with their multi-label targets."""

    def __init__(self, image_dir: Path, ids, targets: np.ndarray, transform) -> None:
        self.paths = [Path(image_dir) / f"{image_id}.jpg" for image_id in ids]
        self.targets = torch.as_tensor(targets, dtype=torch.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.targets[index]
