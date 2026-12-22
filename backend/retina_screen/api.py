"""HTTP API.

    uvicorn retina_screen.api:app --port 8000
"""

import io
import json
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from . import config
from .inference import Predictor
from .model import CHECKPOINT_NAME, METRICS_NAME

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def create_app(predictor: Predictor | None = None, metrics: dict | None = None) -> FastAPI:
    """`predictor` and `metrics` can be injected for tests; otherwise they are
    loaded from MODEL_DIR on first use."""
    app = FastAPI(title="Retina Screen")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(","),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    state = {"predictor": predictor, "metrics": metrics}

    def get_predictor() -> Predictor:
        if state["predictor"] is None:
            checkpoint = config.MODEL_DIR / CHECKPOINT_NAME
            if not checkpoint.exists():
                raise HTTPException(503, "No trained model found, run the training first")
            state["predictor"] = Predictor(checkpoint)
        return state["predictor"]

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/model")
    def model_card() -> dict:
        """Architecture and held-out metrics, for the model section of the UI."""
        if state["metrics"] is None:
            path = config.MODEL_DIR / METRICS_NAME
            if not path.exists():
                raise HTTPException(503, "No trained model found, run the training first")
            state["metrics"] = json.loads(path.read_text())
        return state["metrics"]

    # Sync on purpose: FastAPI runs it in a worker thread, off the event loop.
    @app.post("/api/predict")
    def predict(file: UploadFile = File(...)) -> dict:
        payload = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image larger than 25 MB")
        try:
            image = Image.open(io.BytesIO(payload))
            image.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(400, "File is not a readable image")
        return get_predictor().predict(image)

    # Last, so that it only catches what the API routes above did not.
    if config.STATIC_DIR and config.STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=config.STATIC_DIR, html=True), name="site")

    return app


app = create_app()
