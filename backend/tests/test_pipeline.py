"""End-to-end smoke test on a tiny synthetic dataset laid out like RFMiD:
preprocess -> train -> evaluate -> serve."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from retina_screen import evaluate, labels, preprocess, train
from retina_screen.api import create_app
from retina_screen.data import SPLITS
from retina_screen.inference import Predictor
from retina_screen.model import CHECKPOINT_NAME, METRICS_NAME

SIZE = 64
IMAGES = 24


def fundus(rng, width=120, height=80) -> Image.Image:
    """A bright disc on a black, wider-than-tall background."""
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    yy, xx = np.mgrid[:height, :width]
    disc = (yy - height / 2) ** 2 + (xx - width / 2) ** 2 < (height / 2 - 4) ** 2
    pixels[disc] = rng.integers(60, 255, (int(disc.sum()), 3))
    return Image.fromarray(pixels)


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("rfmid")
    rng = np.random.default_rng(0)
    for csv_rel, images_rel in SPLITS.values():
        (root / images_rel).mkdir(parents=True)
        ids = np.arange(1, IMAGES + 1)
        for image_id in ids:
            fundus(rng).save(root / images_rel / f"{image_id}.png")
        dr = (ids % 2 == 0).astype(int)
        rare = (ids == 1).astype(int)
        table = pd.DataFrame(
            {"ID": ids, "Disease_Risk": np.maximum(dr, rare), "DR": dr, "MH": dr, "CB": rare}
        )
        table.to_csv(root / csv_rel, index=False)

    cache, model_dir = root / "cache", root / "models"
    preprocess.main(
        ["--data-root", str(root), "--cache-root", str(cache), "--size", "96", "--workers", "2"]
    )
    train.main(
        [
            "--arch", "convnext_atto", "--no-pretrained", "--epochs", "1", "--batch-size", "8",
            "--image-size", str(SIZE), "--workers", "0",
            "--data-root", str(root), "--cache-root", str(cache), "--model-dir", str(model_dir),
        ]
    )
    return root, cache, model_dir


def test_crop_fundus_removes_border_and_squares():
    cropped = preprocess.crop_fundus(fundus(np.random.default_rng(1)))
    assert cropped.width == cropped.height
    assert 70 <= cropped.width <= 76  # the disc is 72px wide in a 120x80 frame


def test_rare_diseases_are_merged_into_other():
    raw = pd.DataFrame(
        {"ID": range(12), "Disease_Risk": 1, "DR": [1] * 12, "CB": [1] + [0] * 11}
    )
    outputs = labels.select_outputs(raw)
    assert outputs == ["Disease_Risk", "DR", "OTHER"]
    targets = labels.build_targets(raw, outputs)
    assert targets[:, 2].tolist() == [1.0] + [0.0] * 11


def test_training_writes_checkpoint_and_metrics(workspace):
    _, _, model_dir = workspace
    metrics = json.loads((model_dir / METRICS_NAME).read_text())
    assert (model_dir / CHECKPOINT_NAME).exists()
    assert metrics["test"]["images"] == IMAGES
    assert 0.0 <= metrics["test"]["risk_auroc"] <= 1.0
    assert [d["code"] for d in metrics["test"]["diseases"]] == ["DR", "MH", "OTHER"]
    roc = metrics["test"]["roc"]
    assert len(roc["fpr"]) == len(roc["tpr"]) == len(roc["thresholds"])
    assert roc["thresholds"] == sorted(roc["thresholds"], reverse=True)
    for mistake in metrics["test"]["mistakes"]:
        assert mistake["kind"] in {"Missed", "False alarm", "Wrong finding"}
        assert mistake["image"].startswith("data:image/jpeg;base64,")


def test_evaluate_cli_reproduces_training_metrics(workspace):
    root, cache, model_dir = workspace
    before = json.loads((model_dir / METRICS_NAME).read_text())["test"]["risk_auroc"]
    evaluate.main(
        ["--data-root", str(root), "--cache-root", str(cache), "--model-dir", str(model_dir)]
    )
    after = json.loads((model_dir / METRICS_NAME).read_text())["test"]["risk_auroc"]
    assert after == pytest.approx(before, abs=1e-4)


def test_browser_export_matches_the_model(workspace, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    import torch

    from retina_screen import export
    from retina_screen.model import load_checkpoint

    _, _, model_dir = workspace
    export.main(["--model-dir", str(model_dir), "--output", str(tmp_path)])
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert [o["code"] for o in meta["outputs"]] == ["Disease_Risk", "DR", "MH", "OTHER"]
    assert (tmp_path / "metrics.json").exists()

    model, _ = load_checkpoint(model_dir / CHECKPOINT_NAME, torch.device("cpu"))
    image = torch.randn(1, 3, SIZE, SIZE)
    with torch.no_grad():
        expected = ((model(image) + model(image.flip(-1))) / 2).numpy()
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    logits, maps = session.run(["logits", "maps"], {"image": image.numpy()})
    np.testing.assert_allclose(logits, expected, atol=5e-2)
    assert maps.shape[:2] == (1, 4)


@pytest.fixture(scope="module")
def client(workspace):
    _, _, model_dir = workspace
    predictor = Predictor(model_dir / CHECKPOINT_NAME)
    metrics = json.loads((model_dir / METRICS_NAME).read_text())
    return TestClient(create_app(predictor, metrics))


def test_predict(client):
    upload = {"file": ("eye.png", png(fundus(np.random.default_rng(2))), "image/png")}
    response = client.post("/api/predict", files=upload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {"NORMAL", "ANOMALY"}
    assert 0.0 <= body["risk"] <= 1.0
    assert [f["code"] for f in body["findings"]] != []
    assert all(f["flagged"] == (f["score"] >= f["threshold"]) for f in body["findings"])
    assert body["findings"] == sorted(body["findings"], key=lambda f: -f["score"])
    assert body["image"].startswith("data:image/jpeg;base64,")
    assert "Disease_Risk" in body["heatmaps"]
    assert all(v.startswith("data:image/png;base64,") for v in body["heatmaps"].values())


def test_predict_rejects_non_image(client):
    upload = {"file": ("eye.png", b"not an image", "image/png")}
    assert client.post("/api/predict", files=upload).status_code == 400


def test_predict_requires_file(client):
    assert client.post("/api/predict").status_code == 422


def test_model_card(client):
    assert client.get("/api/model").json()["arch"] == "convnext_atto"
