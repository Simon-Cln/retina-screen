"""Inference over a split, metrics, thresholds and calibration.

    python -m retina_screen.evaluate        # re-scores the saved model, rewrites metrics.json
"""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from . import config
from .data import FundusDataset, eval_transform, read_split
from .labels import DISEASE_NAMES, build_targets
from .model import CHECKPOINT_NAME, METRICS_NAME, load_checkpoint, pick_device, save_checkpoint


TARGET_SENSITIVITY = 0.95


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@torch.no_grad()
def predict_logits(model, loader, device) -> np.ndarray:
    """Logits averaged over the image and its horizontal mirror."""
    model.eval()
    batches = []
    for images, _ in loader:
        images = images.to(device)
        logits = (model(images) + model(images.flip(-1))) / 2
        batches.append(logits.float().cpu().numpy())
    return np.concatenate(batches)


def make_loader(split, outputs, size, data_root, cache_root, batch_size=32, workers=4):
    raw = read_split(split, data_root)
    targets = build_targets(raw, outputs)
    dataset = FundusDataset(cache_root / split, raw["ID"], targets, eval_transform(size))
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    return loader, targets


def challenge_score(targets: np.ndarray, logits: np.ndarray) -> dict:
    """RIADD challenge metric: the mean of the risk AUROC and of the disease score,
    itself the mean of macro AUROC and macro average precision over diseases.
    Diseases absent from the split (or present in every image) are skipped."""
    risk_auc = roc_auc_score(targets[:, 0], logits[:, 0])
    aucs, aps = [], []
    for index in range(1, targets.shape[1]):
        column = targets[:, index]
        if 0 < column.sum() < len(column):
            aucs.append(roc_auc_score(column, logits[:, index]))
            aps.append(average_precision_score(column, logits[:, index]))
    disease_auc, disease_map = float(np.mean(aucs)), float(np.mean(aps))
    return {
        "risk_auroc": float(risk_auc),
        "disease_auroc": disease_auc,
        "disease_map": disease_map,
        "score": 0.5 * float(risk_auc) + 0.25 * disease_auc + 0.25 * disease_map,
    }


def fit_risk_calibration(targets: np.ndarray, logits: np.ndarray) -> dict:
    """Platt scaling of the risk logit, so the displayed probability is honest."""
    x, y = logits[:, 0].astype(np.float64), targets[:, 0].astype(np.float64)

    def log_loss(params):
        z = params[0] * x + params[1]
        return np.mean(np.logaddexp(0.0, z) - y * z)

    scale, bias = minimize(log_loss, x0=[1.0, 0.0], method="BFGS").x
    return {"scale": float(scale), "bias": float(bias)}


def risk_probability(logits: np.ndarray, calibration: dict) -> np.ndarray:
    return sigmoid(calibration["scale"] * logits + calibration["bias"])


def fit_thresholds(targets: np.ndarray, probabilities: np.ndarray) -> list[float]:
    """Risk: the highest threshold that still catches TARGET_SENSITIVITY of the
    abnormal eyes, since a screening tool should rather over-refer than miss.
    Diseases: best F1. Outputs with fewer than 3 positives keep 0.5."""
    thresholds = []
    for index in range(targets.shape[1]):
        column, scores = targets[:, index], probabilities[:, index]
        if column.sum() < 3 or column.sum() == len(column):
            thresholds.append(0.5)
        elif index == 0:
            _, tpr, cuts = roc_curve(column, scores)
            thresholds.append(float(cuts[np.argmax(tpr >= TARGET_SENSITIVITY)]))
        else:
            precision, recall, cuts = precision_recall_curve(column, scores)
            f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
            thresholds.append(float(cuts[np.argmax(f1[:-1])]))
    return [min(max(t, 0.01), 0.99) for t in thresholds]


def probabilities(logits: np.ndarray, calibration: dict) -> np.ndarray:
    probs = sigmoid(logits)
    probs[:, 0] = risk_probability(logits[:, 0], calibration)
    return probs


def bootstrap_auroc(y: np.ndarray, scores: np.ndarray, rounds: int = 1000) -> list[float]:
    rng = np.random.default_rng(config.SEED)
    values = []
    for _ in range(rounds):
        sample = rng.integers(0, len(y), len(y))
        if 0 < y[sample].sum() < len(sample):
            values.append(roc_auc_score(y[sample], scores[sample]))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def report(targets: np.ndarray, logits: np.ndarray, meta: dict) -> dict:
    """Full metrics of one split at the checkpoint's thresholds."""
    outputs, thresholds = meta["outputs"], meta["thresholds"]
    probs = probabilities(logits, meta["calibration"])
    flagged = probs >= np.asarray(thresholds)

    y, flag = targets[:, 0] == 1, flagged[:, 0]
    result = challenge_score(targets, logits)
    result.update(
        images=int(len(targets)),
        risk_auroc_ci=bootstrap_auroc(targets[:, 0], logits[:, 0]),
        risk_auprc=float(average_precision_score(targets[:, 0], logits[:, 0])),
        risk_threshold=thresholds[0],
        sensitivity=float((flag & y).sum() / y.sum()),
        specificity=float((~flag & ~y).sum() / (~y).sum()),
        accuracy=float((flag == y).mean()),
    )
    diseases = []
    for index in range(1, len(outputs)):
        column = targets[:, index]
        positives = int(column.sum())
        measurable = 0 < positives < len(column)
        diseases.append(
            {
                "code": outputs[index],
                "name": DISEASE_NAMES[outputs[index]],
                "positives": positives,
                "auroc": float(roc_auc_score(column, logits[:, index])) if measurable else None,
                "ap": float(average_precision_score(column, logits[:, index])) if measurable else None,
            }
        )
    result["diseases"] = diseases
    result["roc"] = roc_points(targets[:, 0], probs[:, 0])
    return result


def roc_points(y: np.ndarray, scores: np.ndarray, max_points: int = 120) -> dict:
    """ROC curve of the risk output, thinned for the threshold explorer in the UI.
    `thresholds` are calibrated probabilities, in decreasing order."""
    fpr, tpr, thresholds = roc_curve(y, scores)
    keep = np.unique(np.linspace(0, len(fpr) - 1, max_points).round().astype(int))
    return {
        "fpr": [round(float(v), 4) for v in fpr[keep]],
        "tpr": [round(float(v), 4) for v in tpr[keep]],
        "thresholds": [round(float(min(v, 1.0)), 4) for v in thresholds[keep]],
    }


def _thumbnail(path: Path, size: int = 192) -> str:
    with Image.open(path) as image:
        buffer = io.BytesIO()
        image.convert("RGB").resize((size, size), Image.LANCZOS).save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def find_mistakes(split: str, targets, logits, meta, data_root: Path, cache_root: Path) -> list[dict]:
    """The model's most confident error of each kind on a split, for the UI:
    a missed abnormal eye, a healthy eye flagged, and a wrong top finding."""
    ids = read_split(split, data_root)["ID"].to_numpy()
    outputs = meta["outputs"]
    probs = probabilities(logits, meta["calibration"])
    risk, truth = probs[:, 0], targets[:, 0] == 1
    flagged = risk >= meta["thresholds"][0]
    diseases = probs[:, 1:]
    top = diseases.argmax(axis=1)
    top_name = [DISEASE_NAMES[outputs[i + 1]] for i in top]

    def true_names(row: int) -> str:
        names = [DISEASE_NAMES[outputs[i]] for i in range(1, len(outputs)) if targets[row, i] == 1]
        return ", ".join(names) if names else "Normal"

    def entry(kind: str, row: int, said: str) -> dict:
        return {
            "kind": kind,
            "risk": float(risk[row]),
            "said": said,
            "truth": true_names(row),
            "image": _thumbnail(cache_root / split / f"{ids[row]}.jpg"),
        }

    mistakes = []
    missed = np.flatnonzero(truth & ~flagged)
    if missed.size:
        row = missed[risk[missed].argmin()]
        mistakes.append(entry("Missed", row, "No abnormality"))
    false_alarms = np.flatnonzero(~truth & flagged)
    if false_alarms.size:
        row = false_alarms[risk[false_alarms].argmax()]
        mistakes.append(entry("False alarm", row, f"Abnormal, most likely {top_name[row].lower()}"))
    # Abnormal eyes correctly flagged, but whose top finding is not one of theirs.
    wrong = np.flatnonzero(truth & flagged & (targets[np.arange(len(top)), top + 1] == 0))
    if wrong.size:
        row = wrong[diseases[wrong, top[wrong]].argmax()]
        mistakes.append(entry("Wrong finding", row, top_name[row]))
    return mistakes


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--cache-root", type=Path, default=config.CACHE_ROOT)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="refit calibration and thresholds on validation and save them in the checkpoint",
    )
    args = parser.parse_args(argv)

    device = pick_device()
    model, meta = load_checkpoint(args.model_dir / CHECKPOINT_NAME, device)
    metrics = {"arch": meta["arch"], "image_size": meta["image_size"]}
    for split in ("val", "test"):
        loader, targets = make_loader(
            split, meta["outputs"], meta["image_size"], args.data_root, args.cache_root
        )
        logits = predict_logits(model, loader, device)
        if args.refit and split == "val":
            meta["calibration"] = fit_risk_calibration(targets, logits)
            meta["thresholds"] = fit_thresholds(targets, probabilities(logits, meta["calibration"]))
            save_checkpoint(args.model_dir / CHECKPOINT_NAME, model, meta)
        metrics[split] = report(targets, logits, meta)
        if split == "test":
            metrics[split]["mistakes"] = find_mistakes(
                split, targets, logits, meta, args.data_root, args.cache_root
            )
        summary = {k: v for k, v in metrics[split].items() if k not in ("diseases", "roc", "mistakes")}
        print(split, json.dumps(summary, indent=2))
    (args.model_dir / METRICS_NAME).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
