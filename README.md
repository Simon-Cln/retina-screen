# Retina Screen

Upload a retinal fundus photograph and get a screening result: the probability that
the eye shows an abnormality, the most likely findings, and a heatmap of the regions
that drove the answer.

> Personal project, not a medical device. The output is not a diagnosis.

## How it works

- **Data**: [RFMiD](https://doi.org/10.3390/data6020014) (Retinal Fundus
  Multi-disease Image Dataset): 3,200 fundus images annotated by ophthalmologists,
  split 1,920 / 640 / 640 (train / validation / test).
- **Task**: multi-label. One output for `Disease_Risk` (any abnormality) and one per
  disease with at least 10 training examples; rarer diseases are merged into `OTHER`.
- **Preprocessing**: the black border around the retina is cropped and the image is
  padded to a square. The same function runs at training and at inference.
- **Model**: an ImageNet-pretrained ConvNeXt from [timm](https://github.com/huggingface/pytorch-image-models),
  fine-tuned with AdamW, layer-wise learning-rate decay, cosine schedule and weight
  averaging (EMA). Any timm model name can be passed with `--arch`.
- **Evaluation**: the epoch is selected on validation with the RIADD challenge
  score. The risk output is calibrated (Platt scaling) and thresholds are fitted on
  validation: the risk threshold is the highest one that still catches 95% of
  abnormal validation eyes, since a screening tool should rather over-refer than
  miss. The test split is only used for the final report in
  `backend/models/metrics.json`, which also holds the ROC curve and the model's
  most confident mistakes shown in the UI.
- **Explanation**: a heatmap for the risk output and the top three findings.
- **Where it runs**: by default in the visitor's browser. The model is exported to
  ONNX and run with ONNX Runtime Web, so the site is fully static and the photograph
  never leaves the device. The same model can also be served by a FastAPI server.

## Results

ConvNeXt-Tiny at 320px, 18 epochs on an Apple M4, on the 640 held-out test images:

| Metric | Value |
|---|---|
| AUROC, any abnormality | 0.987 (95% CI 0.979 to 0.993) |
| Sensitivity / specificity at the chosen threshold | 97.2% / 88.1% |
| Mean AUROC over findings | 0.947 |
| Mean average precision over findings | 0.615 |
| RIADD challenge score | 0.884 |

The challenge score is computed here on 25 outputs (24 findings plus `OTHER`), not
on the challenge's own class list, so it is not directly comparable to the
leaderboard. Findings with a handful of test cases have unstable scores.

## Layout

```
backend/
  retina_screen/
    config.py       paths and constants (env-overridable)
    labels.py       RFMiD columns -> model outputs
    preprocess.py   fundus cropping, dataset cache
    data.py         label files, dataset, augmentations
    model.py        timm model, checkpoints
    train.py        training CLI
    evaluate.py     metrics, calibration, thresholds, evaluation CLI
    inference.py    single-image prediction with heatmaps
    export.py       ONNX export for in-browser inference
    api.py          FastAPI app
  tests/
frontend/           Vite + React + Tailwind
```

## Setup

### 1. Dataset

RFMiD is distributed on Kaggle as
[`andrewmvd/retinal-disease-classification`](https://www.kaggle.com/datasets/andrewmvd/retinal-disease-classification)
(about 8 GB). Extract the archive to `data/rfmid/`, keeping its layout
(`data/rfmid/Training_Set/Training_Set/…`), or point `RFMID_ROOT` at it.

### 2. Backend

Requires Python 3.10 to 3.12.

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m retina_screen.preprocess     # once: cropped 512px copy in data/rfmid_512
python -m retina_screen.train          # writes models/model.pt and models/metrics.json
python -m retina_screen.evaluate       # optional: re-score a saved model (--refit re-tunes thresholds)
python -m retina_screen.export         # writes frontend/public/model/ for the browser (needs the "export" extra)

uvicorn retina_screen.api:app --port 8000
pytest                                 # no dataset needed
```

Training defaults to 384px for 25 epochs. On a laptop without a dedicated GPU,
`--image-size 320 --epochs 18` is about twice as fast.

| Variable | Default | Purpose |
|---|---|---|
| `RFMID_ROOT` | `data/rfmid` | Original dataset |
| `RFMID_CACHE` | `data/rfmid_512` | Preprocessed copy |
| `MODEL_DIR` | `backend/models` | Checkpoint and metrics |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed origins |

API: `POST /api/predict` (multipart `file`), `GET /api/model`, `GET /api/health`.

### 3. Frontend

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
```

The site runs the model in the browser. It needs `frontend/public/model/model.onnx`,
which is not in the repository: run the export above, or download `model.onnx` from
the `model-v1` release into that folder. Without it, the site shows placeholder
results and says so in a banner.

Browser and server give the same scores to within 0.001: both crop the retina, resize
with Lanczos to 512px, then bilinearly to the model's input size, as the training
data was prepared. The browser heatmap is not Grad-CAM, which needs gradients: it
applies the classifier to every cell of the last feature map.

To use the FastAPI server instead, build with `VITE_INFERENCE=api` (and `VITE_API_URL`
when the API lives on another origin). `VITE_BASE` sets the path the site is served
from, for example `/retina-screen/` on GitHub Pages.

### 4. Docker

An alternative to the static site: one image runs the whole app, with the analysis
on the server. The API also serves the built frontend, and the trained model is
downloaded from the repository's `model-v1` release during the build.

```bash
docker build -t retina-screen .
docker run -p 7860:7860 retina-screen      # http://localhost:7860
```

The image runs on CPU and needs about 1 GB of memory.

### 5. Deployment

The public site is static and hosted on GitHub Pages. `.github/workflows/deploy.yml`
republishes it whenever the frontend changes on `master`: it downloads `model.onnx`
from the `model-v1` release, builds the site and pushes it to the `gh-pages` branch.
The same can be done by hand:

```bash
scripts/deploy-pages.sh      # builds the site and publishes it to the gh-pages branch
```

After retraining, publish the new `model.onnx` in a release, update `MODEL_RELEASE`
in the workflow, and commit the regenerated `meta.json` and `metrics.json`.

## Reference

Pachade, S. et al. *Retinal Fundus Multi-Disease Image Dataset (RFMiD): A Dataset for
Multi-Disease Detection Research.* Data 2021, 6(2), 14. Dataset licensed CC BY 4.0;
the six images in `frontend/public/samples` come from its test split.
