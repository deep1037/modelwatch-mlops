<div align="center">

# 📊 ModelWatch MLOps

### Observe, evaluate and switch ML models with confidence.

An end-to-end educational ML monitoring platform with training, versioned registration, prediction serving, feature drift detection and rollback.

[![CI](https://github.com/deep1037/modelwatch-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/deep1037/modelwatch-mlops/actions) · [MIT License](LICENSE) · Python · FastAPI · scikit-learn

**[🚀 Launch the live demo](https://deep1037.github.io/modelwatch-mlops/)** · [🧪 Tests](https://github.com/deep1037/modelwatch-mlops/actions)

</div>

## 🎯 Why ModelWatch?

A model can lose relevance as its input distribution changes. ModelWatch demonstrates how an ML system can compare new observations against its training baseline, flag drift, and switch back to a previously registered version.

## ⚡ Live interactive demo

[Open ModelWatch](https://deep1037.github.io/modelwatch-mlops/) for actual in-browser inference from the exported 100-tree Random Forest and real KS/PSI calculations using the Iris reference data.

| Evidence | Result |
| --- | --- |
| 🌳 Model | 100 decision trees |
| 📚 Training set | 112 Iris samples |
| 🎯 Held-out accuracy | 92.1% on the local 38-sample split |
| ✅ Browser parity | All 150 Iris predictions compared with the Python model |
| 🧪 Automated tests | 10 API and safety checks; [passing CI](https://github.com/deep1037/modelwatch-mlops/actions/runs/53193724403) |

Change the four flower features, inspect the class probabilities, or adjust the drift slider. This public demo is a static browser execution of the exported model, **not a hosted FastAPI backend or production monitor**.

## ✨ Capabilities

| Feature | How it works |
| --- | --- |
| 🧠 Training and registration | Fits a scikit-learn Random Forest to a stratified Iris train/test split with seed 42 |
| 🔄 Version-aware rollback | Activating a version restores its own training baseline, not the newest model's baseline |
| 🔮 Inference | Takes four numeric Iris features; returns class, probabilities and active version |
| 📈 Drift | KS statistic and Population Stability Index (PSI) per feature |
| 🗂️ CSV upload | Local API retains uploaded datasets in memory for analysis by filename |
| 🚨 Alerts | Flags a feature if KS or PSI exceeds the demonstration threshold of 0.20 |
| 🛡️ Public demo entry point | Bounded FastAPI variant disallows upload and management; not publicly hosted |

## 🏗️ Architecture

```mermaid
flowchart LR
  I[Iris training data] --> T[Train Random Forest]
  T --> R[Versioned model registry]
  T --> B[Version-specific baseline]
  R --> P[Prediction API]
  R --> A[Activate or rollback]
  A --> B
  B --> D[KS and PSI drift monitor]
  S[Submitted or simulated samples] --> D
  D --> N[Alert history]
  P --> UI[Local dashboard]
  N --> UI
  R --> E[Exported forest and reference data]
  E --> G[GitHub Pages browser demo]
```

### 🧮 Drift metrics

- **KS statistic:** maximum absolute gap between two empirical cumulative distributions. A larger value indicates greater distributional difference.
- **PSI:** compares relative bin frequencies against the training baseline, using reference quantile buckets and a small probability floor.
- The included demonstration shifts selected Iris length features with deterministic offsets and jitter. A feature is flagged when either statistic exceeds 0.20. This threshold is a project configuration, not a universal production threshold.

## 🛠️ Technology

Python 3.11+, FastAPI, Pydantic, NumPy, pandas, SciPy, scikit-learn, JavaScript, Docker, pytest and GitHub Actions.

## 🚀 Local setup

Install Python 3.11+ and Git.

```bash
git clone https://github.com/deep1037/modelwatch-mlops.git
cd modelwatch-mlops
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Dashboard: http://localhost:8000/ui/ · Swagger: http://localhost:8000/docs

Alternative: `docker compose up --build`. For the restricted inference-only FastAPI variant, run `python -m uvicorn app.demo:app --host 127.0.0.1 --port 8000`.

## 🔌 Local API

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/health` | Health and active version |
| POST | `/api/train` | Train and register model |
| GET | `/api/models` | List model versions |
| POST | `/api/models/{version}/activate` | Activate or roll back |
| POST | `/api/predict` | Predict a flower class |
| GET | `/api/drift` | Built-in drift scenario |
| POST | `/api/drift/analyze` | Analyze submitted numeric rows |
| POST | `/api/datasets/upload` | Upload a local CSV |
| GET | `/api/datasets/{filename}/drift` | Analyze uploaded dataset |
| GET | `/api/predictions`, `/api/alerts`, `/api/performance` | Monitoring evidence |

```bash
curl -X POST http://localhost:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"features":[5.1,3.5,1.4,0.2]}'
curl http://localhost:8000/api/drift
```

## 🧪 Verification

```bash
python -m pytest -q
python -m compileall -q app tests
```

Regression coverage includes prediction, drift, submitted samples, version-specific baselines, rollback, invalid input and the bounded demo's management-route restrictions and rate limit.

## 📁 Layout

- `app/main.py` — model training, registry, prediction and monitoring APIs.
- `app/demo.py` — bounded public-demo entry point for local testing.
- `tests/` — API, rollback and demo regression checks.
- `static/` — local dashboard.
- `docs/index.html` — verified self-contained live browser demo.
- `docs/` — [system design](docs/SYSTEM_DESIGN.md), [interview notes](docs/INTERVIEW.md) and [learning guide](docs/LEARN.md).

## 🔐 Limitations and roadmap

Models, baselines, CSV uploads and alerts are in memory. The application trains on the Iris dataset; feature drift does not establish target/concept drift or real business performance. The full API is meant for local development, not unauthenticated production deployment.

- [ ] Persistent model registry and artifact store
- [ ] Authentication, quotas, multi-tenant isolation
- [ ] Background data validation and monitoring
- [ ] Model evaluation with real labeled feedback and deployment gates

---

**[Deepak Kumar Sharma](https://github.com/deep1037)** · [LinkedIn](https://www.linkedin.com/in/deepaksharmaaiml/) · [Live demo](https://deep1037.github.io/modelwatch-mlops/)
