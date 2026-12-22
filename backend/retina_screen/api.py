"""Flask API serving the screening model.

    python -m retina_screen.api                      # development
    gunicorn "retina_screen.api:create_app()"        # production
"""

import logging
import os

import tensorflow as tf
from flask import Flask, jsonify, request
from flask_cors import CORS

from . import config
from .data import decode_image

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

log = logging.getLogger(__name__)


def create_app(model=None) -> Flask:
    """Build the app. `model` can be injected for tests; otherwise it is loaded
    from MODEL_PATH on the first prediction."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    CORS(app, origins=os.environ.get("CORS_ORIGINS", "*").split(","))
    state = {"model": model}

    def get_model():
        if state["model"] is None:
            import keras

            state["model"] = keras.saving.load_model(config.MODEL_PATH)
            log.info("Model loaded from %s", config.MODEL_PATH)
        return state["model"]

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model_available": state["model"] is not None
                        or config.MODEL_PATH.exists()})

    @app.post("/predict")
    def predict():
        file = request.files.get("file")
        if file is None or not file.filename:
            return jsonify({"error": "No file provided"}), 400
        extension = file.filename.rsplit(".", 1)[-1].lower()
        if "." not in file.filename or extension not in ALLOWED_EXTENSIONS:
            return jsonify({"error": "Invalid file type, expected PNG or JPEG"}), 400

        try:
            model = get_model()
        except (OSError, ValueError):
            log.exception("Could not load model")
            return jsonify({"error": "Model not available, train it first"}), 503

        size = model.input_shape[1]
        try:
            image = decode_image(file.read(), size)
        except tf.errors.InvalidArgumentError:
            return jsonify({"error": "File is not a readable image"}), 400

        risk = float(model(image[tf.newaxis], training=False)[0][0])
        anomaly = risk > config.THRESHOLD
        return jsonify(
            {
                "prediction": "ANOMALY" if anomaly else "NORMAL",
                # Confidence in the returned label, kept for the frontend.
                "probability": risk if anomaly else 1 - risk,
                # Raw model output: P(Disease_Risk = 1).
                "risk": risk,
            }
        )

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(host="127.0.0.1", port=5000, debug=True)
