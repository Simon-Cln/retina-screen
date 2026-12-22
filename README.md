# Retina Screen

Upload a retinal fundus photograph and get a binary screening result: **normal** or
**anomaly**. A small CNN trained on the
[RFMiD](https://doi.org/10.3390/data6020014) dataset sits behind a Flask API, with a
React frontend on top.

> Student project, not a medical device. The output is not a diagnosis.

## How it works

- **Data**: RFMiD (Retinal Fundus Multi-disease Image Dataset), 3,200 fundus images
  split 1,920 / 640 / 640 (train / validation / test). The model predicts the
  `Disease_Risk` column: 1 if any of the 45 annotated conditions is present.
- **Model**: a three-block CNN at 224×224 (`simple-cnn`, default) or a frozen
  ImageNet VGG16 with a trainable head (`vgg16`). Classical baselines (random
  forest, SVM, k-NN, gradient boosting on raw pixels) are kept for comparison.
- **API**: `POST /predict` takes a multipart `file` (PNG or JPEG) and returns
  `{"prediction": "NORMAL" | "ANOMALY", "probability": …, "risk": …}`.

## Layout

```
backend/
  retina_screen/
    config.py      paths and constants (env-overridable)
    data.py        RFMiD labels, image decoding, tf.data pipelines
    model.py       architectures
    train.py       training CLI
    evaluate.py    evaluation CLI
    baselines.py   scikit-learn baselines
    api.py         Flask app
  tests/
frontend/          React app (Create React App)
```

## Setup

### 1. Dataset

RFMiD is distributed on Kaggle as
[`andrewmvd/retinal-disease-classification`](https://www.kaggle.com/datasets/andrewmvd/retinal-disease-classification)
(about 8 GB). With a Kaggle API token configured:

```bash
pip install kaggle
kaggle datasets download -d andrewmvd/retinal-disease-classification -p data/rfmid --unzip
```

The code expects the archive layout unchanged (`data/rfmid/Training_Set/Training_Set/…`).
Point `RFMID_ROOT` elsewhere if you store it in another place.

### 2. Backend

Requires Python 3.10 to 3.12.

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m retina_screen.train --arch simple-cnn --epochs 20   # writes models/model.keras
python -m retina_screen.evaluate --split test
python -m retina_screen.baselines                             # optional

python -m retina_screen.api                                   # http://localhost:5000
pytest                                                        # no dataset needed
```

In production: `gunicorn "retina_screen.api:create_app()"`.

| Variable | Default | Purpose |
|---|---|---|
| `RFMID_ROOT` | `data/rfmid` | Dataset root |
| `MODEL_PATH` | `backend/models/model.keras` | Model saved by training, loaded by the API |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |

### 3. Frontend

```bash
cd frontend
npm install
npm start          # http://localhost:3000, proxies /predict to the backend
```

Set `REACT_APP_API_URL` at build time when the API lives on another origin.

## Reference

Pachade, S. et al. *Retinal Fundus Multi-Disease Image Dataset (RFMiD): A Dataset for
Multi-Disease Detection Research.* Data 2021, 6(2), 14.
