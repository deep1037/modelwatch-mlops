import io
import math
import threading
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.stats import ks_2samp
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

app = FastAPI(title="ModelWatch", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
lock = threading.RLock()
registry: dict[str, dict] = {}
active_version: str | None = None
prediction_history: list[dict] = []
alerts: list[dict] = []
baseline: dict[str, np.ndarray] | None = None
uploaded_datasets: dict[str, pd.DataFrame] = {}


class PredictRequest(BaseModel):
    features: list[float]


class TrainRequest(BaseModel):
    test_size: float = Field(default=0.25, ge=0.1, le=0.5)
    n_estimators: int = Field(default=100, ge=10, le=500)


class AlertRequest(BaseModel):
    feature: str
    threshold: float = Field(default=0.2, gt=0, lt=1)


class DriftRequest(BaseModel):
    rows: list[dict]


def train(test_size: float = 0.25, n_estimators: int = 100) -> dict:
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    accuracy = float(accuracy_score(y_test, model.predict(X_test)))
    training_baseline = {name: X_train[:, index].copy() for index, name in enumerate(iris.feature_names)}
    global active_version, baseline
    with lock:
        version = f"v{len(registry) + 1}"
        record = {
            "version": version, "model": model, "baseline": training_baseline,
            "features": iris.feature_names, "classes": iris.target_names.tolist(),
            "accuracy": accuracy, "training_rows": len(X_train), "status": "registered",
        }
        registry[version] = record
        if active_version is None:
            active_version = version
            baseline = training_baseline
            record["status"] = "active"
        return {key: value for key, value in record.items() if key not in {"model", "baseline"}}


def psi(reference: np.ndarray, current: np.ndarray, buckets: int = 10) -> float:
    breakpoints = np.quantile(reference, np.linspace(0, 1, buckets + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    ref_counts = np.histogram(reference, bins=breakpoints)[0] / len(reference)
    cur_counts = np.histogram(current, bins=breakpoints)[0] / len(current)
    ref_counts = np.clip(ref_counts, 0.0001, None)
    cur_counts = np.clip(cur_counts, 0.0001, None)
    return float(np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts)))


@app.on_event("startup")
def startup() -> None:
    if not registry:
        train()


startup()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "active_version": active_version, "versions": len(registry)}


@app.post("/api/train")
def train_model(req: TrainRequest) -> dict:
    return train(req.test_size, req.n_estimators)


@app.get("/api/models")
def models() -> list[dict]:
    with lock:
        return [{key: value for key, value in record.items() if key not in {"model", "baseline"}} for record in registry.values()]


@app.post("/api/models/{version}/activate")
def activate(version: str) -> dict:
    global active_version, baseline
    with lock:
        if version not in registry:
            raise HTTPException(404, "Model version not found")
        if active_version is not None:
            registry[active_version]["status"] = "registered"
        active_version = version
        baseline = registry[version]["baseline"]
        registry[version]["status"] = "active"
        return {"active_version": version}


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    with lock:
        version = active_version
        if version is None:
            raise HTTPException(409, "No active model")
        record = registry[version]
    if len(req.features) != len(record["features"]):
        raise HTTPException(400, f"Expected {len(record['features'])} features")
    prediction = record["model"].predict([req.features])[0]
    probabilities = record["model"].predict_proba([req.features])[0].tolist()
    result = {"prediction": record["classes"][int(prediction)], "probabilities": probabilities,
              "model_version": version}
    prediction_history.append(result)
    return result


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile) -> dict:
    content = await file.read()
    try:
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(400, "File must be a readable CSV") from exc
    if frame.empty:
        raise HTTPException(400, "CSV is empty")
    uploaded_datasets[file.filename or "uploaded.csv"] = frame
    return {"filename": file.filename, "rows": len(frame), "columns": frame.columns.tolist(),
            "missing_values": int(frame.isna().sum().sum())}


@app.get("/api/drift")
def drift() -> dict:
    with lock:
        reference = baseline
        version = active_version
    if reference is None:
        raise HTTPException(409, "No training baseline")
    iris = load_iris()
    drift_features = {}
    shifted = []
    rng = np.random.default_rng(42)
    for index, name in enumerate(load_iris().feature_names):
        current = iris.data[:, index] + (rng.normal(0.8, 0.25, len(iris.data)) if index in (0, 2) else 0)
        ks = float(ks_2samp(reference[name], current).statistic)
        psi_value = psi(reference[name], current)
        drift_features[name] = {"ks": round(ks, 4), "psi": round(psi_value, 4),
                                "drift": bool(ks > 0.2 or psi_value > 0.2)}
        if drift_features[name]["drift"]:
            shifted.append(name)
    if shifted:
        alert = {"id": str(uuid.uuid4()), "severity": "warning",
                 "message": f"Drift detected in: {', '.join(shifted)}"}
        alerts.append(alert)
    return {"features": drift_features, "drift_detected": bool(shifted), "alerts": alerts[-10:], "model_version": version}


@app.post("/api/drift/analyze")
def analyze_production_drift(req: DriftRequest) -> dict:
    with lock:
        reference = baseline
        version = active_version
    if reference is None:
        raise HTTPException(409, "No training baseline")
    frame = pd.DataFrame(req.rows)
    feature_names = list(load_iris().feature_names)
    features = {}
    shifted = []
    for name in feature_names:
        if name not in frame.columns:
            continue
        current = pd.to_numeric(frame[name], errors="coerce").to_numpy()
        current = current[np.isfinite(current)]
        if len(current) < 2:
            continue
        ks = float(ks_2samp(reference[name], current).statistic)
        psi_value = psi(reference[name], current)
        features[name] = {"ks": round(ks, 4), "psi": round(psi_value, 4),
                          "drift": bool(ks > 0.2 or psi_value > 0.2)}
        if features[name]["drift"]:
            shifted.append(name)
    if not features:
        raise HTTPException(422, "Provide at least two valid numeric samples for a known feature")
    if shifted:
        alerts.append({"id": str(uuid.uuid4()), "severity": "warning",
                       "message": f"Drift detected in submitted production samples: {', '.join(shifted)}"})
    return {"features": features, "drift_detected": bool(shifted), "alerts": alerts[-10:], "model_version": version}


@app.get("/api/datasets/{filename}/drift")
def analyze_uploaded_dataset(filename: str) -> dict:
    frame = uploaded_datasets.get(filename)
    if frame is None:
        raise HTTPException(404, "Uploaded dataset not found")
    return analyze_production_drift(DriftRequest(rows=frame.to_dict(orient="records")))


@app.get("/api/predictions")
def predictions() -> list[dict]:
    return prediction_history[-100:]


@app.get("/api/alerts")
def get_alerts() -> list[dict]:
    return alerts[-100:]


@app.get("/api/performance")
def performance() -> list[dict]:
    with lock:
        return [{key: record[key] for key in ("version", "accuracy", "training_rows", "status")}
                for record in registry.values()]


app.mount("/ui", StaticFiles(directory=str(Path(__file__).resolve().parent.parent / "static"), html=True), name="ui")
