"""Model creation and checkpoints."""

from pathlib import Path

import timm
import torch

CHECKPOINT_NAME = "model.pt"
METRICS_NAME = "metrics.json"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_model(arch: str, num_outputs: int, pretrained: bool = True) -> torch.nn.Module:
    return timm.create_model(
        arch, pretrained=pretrained, num_classes=num_outputs, drop_path_rate=0.1
    )


def save_checkpoint(path: Path, model: torch.nn.Module, meta: dict) -> None:
    """`meta` holds everything inference needs besides the weights: arch,
    image_size, outputs, thresholds and the risk calibration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["meta"]
    model = create_model(meta["arch"], len(meta["outputs"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), meta
