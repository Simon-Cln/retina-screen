# One image for the whole app: the API also serves the built frontend.
#   docker build -t retina-screen .
#   docker run -p 7860:7860 retina-screen      -> http://localhost:7860

FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# In this image the analysis runs on the server, not in the visitor's browser.
RUN VITE_INFERENCE=api npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models \
    STATIC_DIR=/app/static \
    CORS_ORIGINS=http://localhost:5173
WORKDIR /app

# CPU-only PyTorch: the default wheels bundle CUDA and are several times larger.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY backend/pyproject.toml backend/
COPY backend/retina_screen backend/retina_screen
RUN pip install ./backend

# Hugging Face Spaces runs containers as user 1000 and expects port 7860.
RUN useradd --create-home --uid 1000 app

# The trained model is not in the repository: it is published as a release asset.
ARG MODEL_RELEASE=https://github.com/Simon-Cln/retina-screen/releases/download/model-v1
ADD --chown=app ${MODEL_RELEASE}/model.pt ${MODEL_RELEASE}/metrics.json /app/models/
COPY --chown=app --from=web /web/dist /app/static

USER app
EXPOSE 7860
CMD ["uvicorn", "retina_screen.api:app", "--host", "0.0.0.0", "--port", "7860"]
