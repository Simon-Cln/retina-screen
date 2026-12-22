"""Evaluate a saved model on an RFMiD split.

    python -m retina_screen.evaluate --split test
"""

import argparse
from pathlib import Path

import keras
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from . import config
from .data import load_labels, make_dataset

CLASS_NAMES = ["normal", "anomaly"]


def evaluate(model, split: str, data_root: Path, **loader) -> dict:
    labels = load_labels(split, data_root)
    scores = model.predict(make_dataset(labels, **loader), verbose=0).ravel()
    y_true = labels["label"].to_numpy()
    y_pred = (scores > config.THRESHOLD).astype(int)

    print(f"\n== {split} ({len(labels)} images) ==")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix (rows = truth, columns = prediction):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    auc = roc_auc_score(y_true, scores) if len(set(y_true)) > 1 else float("nan")
    print(f"ROC AUC: {auc:.4f}")
    return {"auc": auc, "accuracy": float((y_true == y_pred).mean())}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--model", type=Path, default=config.MODEL_PATH)
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args(argv)

    model = keras.saving.load_model(args.model)
    size = model.input_shape[1]
    evaluate(model, args.split, args.data_root, size=size, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
