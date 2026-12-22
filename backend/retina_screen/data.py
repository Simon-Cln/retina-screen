"""RFMiD loading: label files, image decoding and tf.data pipelines."""

from pathlib import Path

import pandas as pd
import tensorflow as tf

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

TARGET = "Disease_Risk"


def load_labels(split: str, root: Path | None = None) -> pd.DataFrame:
    """Return a frame with one row per image: `path` and binary `label`."""
    root = Path(root or config.DATA_ROOT)
    csv_rel, images_rel = SPLITS[split]
    csv_path = root / csv_rel
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Download RFMiD (see README) or set RFMID_ROOT."
        )
    labels = pd.read_csv(csv_path)
    images_dir = root / images_rel
    return pd.DataFrame(
        {
            "path": [str(images_dir / f"{image_id}.png") for image_id in labels["ID"]],
            "label": labels[TARGET].astype(int),
        }
    )


def decode_image(image_bytes, size: int = config.IMAGE_SIZE) -> tf.Tensor:
    """Decode PNG/JPEG bytes to a float32 RGB tensor in [0, 1], shape (size, size, 3).

    Used for both training and serving so the two can never drift apart.
    """
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, (size, size))
    return image / 255.0


def make_dataset(
    labels: pd.DataFrame,
    *,
    size: int = config.IMAGE_SIZE,
    batch_size: int = config.BATCH_SIZE,
    training: bool = False,
    grayscale: bool = False,
) -> tf.data.Dataset:
    """Build a batched dataset of (image, label). Shuffles only when training."""

    def load(path, label):
        image = decode_image(tf.io.read_file(path), size)
        if grayscale:
            image = tf.image.rgb_to_grayscale(image)
        return image, label

    dataset = tf.data.Dataset.from_tensor_slices(
        (labels["path"].to_numpy(), labels["label"].to_numpy(dtype="float32"))
    )
    if training:
        dataset = dataset.shuffle(len(labels), seed=config.SEED)
    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
