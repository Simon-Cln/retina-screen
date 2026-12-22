"""Export the trained model for in-browser inference (ONNX Runtime Web).

    python -m retina_screen.export

Writes three files to frontend/public/model/:
  model.onnx    the network, with weights stored as 16-bit floats to halve the download
  meta.json     outputs, thresholds, calibration and preprocessing constants
  metrics.json  the test report shown in the model section
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

from . import config
from .data import MEAN, STD
from .labels import DISEASE_NAMES
from .model import CHECKPOINT_NAME, METRICS_NAME, load_checkpoint

DEFAULT_OUTPUT = config.REPO_DIR / "frontend" / "public" / "model"


class BrowserModel(torch.nn.Module):
    """The classifier plus what the browser cannot compute itself.

    `logits` are averaged over the image and its mirror, as at evaluation time.
    `maps` are per-location class scores: the head applied to every cell of the last
    feature map instead of to its average. They stand in for Grad-CAM, which needs
    gradients that an exported graph does not provide.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor):
        features = self.model.forward_features(image)
        logits = self.model.forward_head(features)
        mirrored = self.model(image.flip(-1))
        head = self.model.head
        maps = F.conv2d(head.norm(features), head.fc.weight[:, :, None, None], head.fc.bias)
        return (logits + mirrored) / 2, maps


def store_weights_as_float16(model: onnx.ModelProto, min_size: int = 1024) -> None:
    """Keep large weights as float16 on disk and cast them back to float32 when the
    graph loads, so the computation itself is unchanged apart from weight rounding."""
    graph = model.graph
    casts = []
    for initializer in list(graph.initializer):
        if initializer.data_type != TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(initializer)
        if values.size < min_size:
            continue
        name = initializer.name
        half = numpy_helper.from_array(values.astype(np.float16), name + "_f16")
        graph.initializer.remove(initializer)
        graph.initializer.append(half)
        casts.append(helper.make_node("Cast", [half.name], [name], to=TensorProto.FLOAT))
    for node in reversed(casts):
        graph.node.insert(0, node)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    model, meta = load_checkpoint(args.model_dir / CHECKPOINT_NAME, torch.device("cpu"))
    size = meta["image_size"]
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "model.onnx"

    torch.onnx.export(
        BrowserModel(model).eval(),
        (torch.zeros(1, 3, size, size),),
        str(target),
        input_names=["image"],
        output_names=["logits", "maps"],
        opset_version=17,
        dynamo=False,
    )
    exported = onnx.load(str(target))
    store_weights_as_float16(exported)
    onnx.checker.check_model(exported)
    onnx.save(exported, str(target))

    (args.output / "meta.json").write_text(
        json.dumps(
            {
                "arch": meta["arch"],
                "image_size": size,
                "cache_size": config.CACHE_SIZE,
                "mean": MEAN,
                "std": STD,
                "outputs": [{"code": code, "name": DISEASE_NAMES[code]} for code in meta["outputs"]],
                "thresholds": meta["thresholds"],
                "calibration": meta["calibration"],
            },
            indent=2,
        )
    )
    shutil.copyfile(args.model_dir / METRICS_NAME, args.output / "metrics.json")
    print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
