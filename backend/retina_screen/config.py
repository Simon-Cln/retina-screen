"""Paths and constants, overridable through environment variables."""

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent

# Root of the RFMiD dataset as extracted from the Kaggle archive.
DATA_ROOT = Path(os.environ.get("RFMID_ROOT", BACKEND_DIR.parent / "data" / "rfmid"))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BACKEND_DIR / "models" / "model.keras"))

IMAGE_SIZE = 224
BATCH_SIZE = 32
THRESHOLD = 0.5
SEED = 42
