"""End-to-end smoke tests on a tiny synthetic dataset laid out like RFMiD."""

import io

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from retina_screen import data, train
from retina_screen.api import create_app
from retina_screen.model import build_model

SIZE = 32


def png_bytes(rng, height=48, width=64) -> bytes:
    pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    return tf.io.encode_png(pixels).numpy()


@pytest.fixture(scope="module")
def rfmid_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("rfmid")
    rng = np.random.default_rng(0)
    for csv_rel, images_rel in data.SPLITS.values():
        images_dir = root / images_rel
        images_dir.mkdir(parents=True)
        ids = range(1, 9)
        for image_id in ids:
            (images_dir / f"{image_id}.png").write_bytes(png_bytes(rng))
        pd.DataFrame(
            {"ID": ids, "Disease_Risk": [1, 0] * 4, "DR": 0}
        ).to_csv(root / csv_rel, index=False)
    return root


def test_load_labels(rfmid_root):
    labels = data.load_labels("train", rfmid_root)
    assert list(labels.columns) == ["path", "label"]
    assert labels["label"].tolist() == [1, 0] * 4
    assert labels["path"][0].endswith("Training/1.png")


def test_load_labels_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match="RFMID_ROOT"):
        data.load_labels("train", tmp_path)


def test_decode_image_is_rgb_in_unit_range():
    red = np.zeros((10, 20, 3), dtype=np.uint8)
    red[..., 0] = 255
    image = data.decode_image(tf.io.encode_png(red).numpy(), SIZE).numpy()
    assert image.shape == (SIZE, SIZE, 3)
    np.testing.assert_allclose(image[0, 0], [1.0, 0.0, 0.0])


def test_class_weights_favour_minority():
    weights = train.class_weights(pd.Series([1, 1, 1, 0]))
    assert weights[0] > weights[1]


def test_train_then_serve(rfmid_root, tmp_path):
    output = tmp_path / "model.keras"
    train.main(
        [
            "--epochs", "1",
            "--batch-size", "4",
            "--image-size", str(SIZE),
            "--data-root", str(rfmid_root),
            "--output", str(output),
        ]
    )
    assert output.exists()

    import keras

    client = create_app(keras.saving.load_model(output)).test_client()
    upload = {"file": (io.BytesIO(png_bytes(np.random.default_rng(1))), "eye.png")}
    response = client.post("/predict", data=upload)
    assert response.status_code == 200
    body = response.get_json()
    assert body["prediction"] in {"NORMAL", "ANOMALY"}
    assert 0.5 <= body["probability"] <= 1.0
    assert 0.0 <= body["risk"] <= 1.0


@pytest.fixture(scope="module")
def client():
    return create_app(build_model("simple-cnn", SIZE)).test_client()


def test_predict_rejects_missing_file(client):
    assert client.post("/predict").status_code == 400


def test_predict_rejects_bad_extension(client):
    upload = {"file": (io.BytesIO(b"hello"), "notes.txt")}
    assert client.post("/predict", data=upload).status_code == 400


def test_predict_rejects_corrupt_image(client):
    upload = {"file": (io.BytesIO(b"not an image"), "eye.png")}
    assert client.post("/predict", data=upload).status_code == 400


def test_health(client):
    assert client.get("/health").get_json()["status"] == "ok"
