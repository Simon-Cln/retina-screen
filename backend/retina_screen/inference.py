"""Single-image prediction with Grad-CAM heatmaps, as used by the API."""

import base64
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config
from .data import eval_transform
from .evaluate import risk_probability, sigmoid
from .labels import DISEASE_NAMES
from .model import load_checkpoint, pick_device
from .preprocess import crop_fundus

HEATMAP_COLOR = (56, 120, 255)
HEATMAPS_FOR_TOP = 3


def _data_url(image: Image.Image, fmt: str) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, quality=90)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def _heatmap(activation: torch.Tensor, gradient: torch.Tensor, size: int) -> str:
    """Grad-CAM as a transparent PNG: one colour, opacity = importance."""
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(size, size), mode="bicubic", align_corners=False)
    cam = cam.clamp(min=0)[0, 0]
    cam = (cam / cam.max().clamp(min=1e-8)).cpu().numpy()
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = HEATMAP_COLOR
    rgba[..., 3] = (cam**1.5 * 200).astype(np.uint8)
    return _data_url(Image.fromarray(rgba, "RGBA"), "PNG")


class Predictor:
    def __init__(self, checkpoint: Path, device: torch.device | None = None) -> None:
        self.device = device or pick_device()
        self.model, self.meta = load_checkpoint(checkpoint, self.device)
        self.size = self.meta["image_size"]
        self.transform = eval_transform(self.size)

    def predict(self, image: Image.Image) -> dict:
        # Same path as the cached dataset: Lanczos to the cache size, then the
        # evaluation transform (bilinear) down to the model's input size.
        fundus = crop_fundus(image).resize((config.CACHE_SIZE, config.CACHE_SIZE), Image.LANCZOS)
        batch = self.transform(fundus).unsqueeze(0).to(self.device)

        # Keep the last feature map in the graph: Grad-CAM needs its gradients.
        features = self.model.forward_features(batch)
        logits = self.model.forward_head(features)[0]
        with torch.no_grad():
            mirrored = self.model(batch.flip(-1))[0]
        scores = ((logits + mirrored) / 2).detach().float().cpu().numpy()

        outputs, thresholds = self.meta["outputs"], self.meta["thresholds"]
        risk = float(risk_probability(scores[0], self.meta["calibration"]))
        findings = [
            {
                "code": outputs[i],
                "name": DISEASE_NAMES[outputs[i]],
                "score": float(sigmoid(scores[i])),
                "threshold": float(thresholds[i]),
                "flagged": bool(sigmoid(scores[i]) >= thresholds[i]),
                "index": i,
            }
            for i in range(1, len(outputs))
        ]
        findings.sort(key=lambda finding: finding["score"], reverse=True)

        heatmaps = {}
        for index in [0] + [f["index"] for f in findings[:HEATMAPS_FOR_TOP]]:
            (gradient,) = torch.autograd.grad(logits[index], features, retain_graph=True)
            heatmaps[outputs[index]] = _heatmap(features.detach(), gradient, config.CACHE_SIZE)
        for finding in findings:
            del finding["index"]

        return {
            "prediction": "ANOMALY" if risk >= thresholds[0] else "NORMAL",
            "risk": risk,
            "threshold": thresholds[0],
            "findings": findings,
            "image": _data_url(fundus, "JPEG"),
            "heatmaps": heatmaps,
        }
