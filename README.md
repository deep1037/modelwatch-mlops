# modelwatch-mlops
End-to-end ML monitoring platform for drift detection, model registration, evaluation, and rollback
# ModelWatch MLOps

ModelWatch trains and registers a scikit-learn model, serves predictions, detects feature drift using Kolmogorov-Smirnov tests and Population Stability Index, and supports model activation/rollback.

## Run

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/ui/`.

## API example

```bash
curl -X POST http://localhost:8000/api/predict \
  -H 'content-type: application/json' \
  -d '{"features":[5.1,3.5,1.4,0.2]}'
curl http://localhost:8000/api/drift
```

## Drift scenario

The built-in scenario shifts selected Iris features with deterministic positive offsets and jitter. The `/api/drift` endpoint reports KS statistic and PSI per feature and emits an alert when either threshold exceeds 0.20.
Submitted production samples can be analyzed with `POST /api/drift/analyze`; uploaded CSV files are retained in memory and can be monitored by filename.

## Architecture

```mermaid
flowchart LR
  Data[Iris or CSV] --> Train[Training Pipeline]
  Train --> Registry[Model Registry]
  Registry --> API[Prediction API]
  Baseline[Training Baseline] --> Monitor[KS and PSI Monitor]
  Stream[Production Samples] --> Monitor
  Monitor --> Alerts[Alert History]
```
