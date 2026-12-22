"""Paths and constants, overridable through environment variables."""

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent

# RFMiD as extracted from the Kaggle archive.
DATA_ROOT = Path(os.environ.get("RFMID_ROOT", REPO_DIR / "data" / "rfmid"))
# Cropped, downscaled copy written by `python -m retina_screen.preprocess`.
CACHE_ROOT = Path(os.environ.get("RFMID_CACHE", REPO_DIR / "data" / "rfmid_512"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", BACKEND_DIR / "models"))
# Built frontend, served by the API when present (set in the Docker image).
STATIC_DIR = Path(os.environ["STATIC_DIR"]) if os.environ.get("STATIC_DIR") else None

CACHE_SIZE = 512
IMAGE_SIZE = 384
SEED = 42
