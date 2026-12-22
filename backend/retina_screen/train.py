"""Train a screening model on RFMiD.

    python -m retina_screen.train --arch simple-cnn --epochs 20
"""

import argparse
from pathlib import Path

import keras

from . import config
from .data import load_labels, make_dataset
from .evaluate import evaluate
from .model import ARCHITECTURES, build_model


def class_weights(labels) -> dict[int, float]:
    """Inverse-frequency weights; RFMiD is roughly 79% diseased / 21% healthy."""
    counts = labels.value_counts()
    return {int(cls): len(labels) / (len(counts) * n) for cls, n in counts.items()}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arch", choices=ARCHITECTURES, default="simple-cnn")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--output", type=Path, default=config.MODEL_PATH)
    args = parser.parse_args(argv)

    keras.utils.set_random_seed(config.SEED)

    train_labels = load_labels("train", args.data_root)
    val_labels = load_labels("val", args.data_root)
    loader = dict(size=args.image_size, batch_size=args.batch_size)

    model = build_model(args.arch, args.image_size, args.learning_rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.fit(
        make_dataset(train_labels, training=True, **loader),
        validation_data=make_dataset(val_labels, **loader),
        epochs=args.epochs,
        class_weight=class_weights(train_labels["label"]),
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
        ],
    )
    model.save(args.output)
    print(f"Model saved to {args.output}")

    evaluate(model, "test", args.data_root, **loader)


if __name__ == "__main__":
    main()
