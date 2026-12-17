# Deployment – Isoko & Rwanda segmentation models

Streamlit app serving both K-Means (k=4) pipelines from the notebooks (single prediction form + CSV batch scoring).

## Run locally
    pip install -r requirements.txt
    streamlit run app.py          # http://localhost:8501

## Retrain / test
    python train_models.py        # rebuilds models/*.joblib and checks labels equal the notebooks
    pytest -q

## Docker
    docker build -t segmentation-app .
    docker run -p 8501:8501 segmentation-app

## Free hosting
**Streamlit Community Cloud:** push this folder to a GitHub repo -> share.streamlit.io -> New app -> main file `app.py`.
**Hugging Face Spaces:** new Space, SDK = Streamlit (or Docker, port 8501), upload these files.

## Render
Create a Web Service from the GitHub repo (or use `render.yaml` as a Blueprint):
- Runtime: Python 3 · Build: `pip install -r requirements.txt`
- Start: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
- Env var: `PYTHON_VERSION=3.12.7` · Health check path: `/_stcore/health`
If the repo root is the whole project (not just this folder), set Root Directory to `deployment`.
