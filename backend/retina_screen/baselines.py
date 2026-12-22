"""Classical baselines on flattened 64x64 grayscale pixels.

    python -m retina_screen.baselines

Fits on the training split, reports accuracy on validation and test.
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from . import config
from .data import load_labels, make_dataset

SIZE = 64


def load_flat(split: str, data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    labels = load_labels(split, data_root)
    dataset = make_dataset(labels, size=SIZE, grayscale=True)
    images = np.concatenate([batch.numpy() for batch, _ in dataset])
    return images.reshape(len(images), -1), labels["label"].to_numpy()


def baselines() -> dict:
    return {
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=config.SEED),
        "Linear SVM": SVC(kernel="linear", random_state=config.SEED),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Gradient boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=1.0, max_depth=1, random_state=config.SEED
        ),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    args = parser.parse_args(argv)

    x_train, y_train = load_flat("train", args.data_root)
    x_val, y_val = load_flat("val", args.data_root)
    x_test, y_test = load_flat("test", args.data_root)

    print(f"{'model':<20}{'val acc':>10}{'test acc':>10}")
    for name, clf in baselines().items():
        clf.fit(x_train, y_train)
        val_acc = accuracy_score(y_val, clf.predict(x_val))
        test_acc = accuracy_score(y_test, clf.predict(x_test))
        print(f"{name:<20}{val_acc:>10.3f}{test_acc:>10.3f}")


if __name__ == "__main__":
    main()
