"""Shared scoring logic used by the web app and the tests."""
import joblib, numpy as np, pandas as pd
from pathlib import Path

MODELS = Path(__file__).parent / "models"


def load(name):
    return joblib.load(MODELS / name)


def predict(bundle, row: dict) -> dict:
    """Assign one new record (dict of raw feature values, None/NaN allowed) to a cluster."""
    x = pd.DataFrame([row], columns=bundle["features"]).astype(float)
    x = x.fillna(pd.Series(bundle["medians"]))
    for c in bundle["skewed"]:
        x[c] = np.log1p(x[c])
    z = bundle["scaler"].transform(x)
    km = bundle["kmeans"]
    d = np.linalg.norm(km.cluster_centers_ - z, axis=1)
    raw = int(d.argmin())
    cluster = bundle["remap"][raw]
    name, action = bundle["segments"][cluster]
    return {"cluster": cluster, "segment": name, "action": action,
            "distance_to_centre": float(d[raw])}
