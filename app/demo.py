"""Bounded public portfolio demo. Full management API: app.main:app (local only)."""
from collections import deque
from pathlib import Path
from threading import RLock
from time import monotonic

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat

from app import main as core

app = FastAPI(title="ModelWatch public ML demo", version="0.1.0")
lock = RLock()
requests = deque()
MAX_PER_MINUTE = 120
MAX_BODY = 2048

class DemoFeatures(BaseModel):
    features: list[FiniteFloat] = Field(min_length=4, max_length=4)

@app.middleware("http")
async def bounded_demo(request: Request, call_next):
    if request.method == "POST":
        try:
            length = int(request.headers.get("content-length", "-1"))
        except ValueError:
            return JSONResponse({"detail": "Invalid content length"}, status_code=400)
        if length < 0 or length > MAX_BODY:
            return JSONResponse({"detail": "Demo accepts small numeric requests only"}, status_code=413)
    if request.url.path in {"/api/predict", "/api/drift"}:
        now = monotonic()
        with lock:
            while requests and now - requests[0] >= 60:
                requests.popleft()
            if len(requests) >= MAX_PER_MINUTE:
                return JSONResponse({"detail": "Demo busy; retry in one minute"}, status_code=429,
                                    headers={"Retry-After": "60"})
            requests.append(now)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response

@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/ui/")

@app.get("/health")
def health():
    return {"status": "ok", "demo": True, "active_version": core.active_version}

@app.get("/api/models")
def models():
    return core.models()

@app.get("/api/performance")
def performance():
    return core.performance()

@app.get("/api/predictions")
def predictions():
    # No shared visitor input or individual prediction history exposed.
    return []

@app.post("/api/predict")
def predict(req: DemoFeatures):
    # Only numeric Iris-like data is supported; no files or user records.
    if any(not 0 <= value <= 20 for value in req.features):
        raise HTTPException(422, "All input features must be between 0 and 20 cm")
    with lock:
        result = core.predict(core.PredictRequest(features=req.features))
        core.prediction_history.clear()
    return result

@app.get("/api/drift")
def drift():
    with lock:
        core.alerts.clear()
        result = core.drift()
        core.alerts.clear()
    return result

app.mount("/ui", StaticFiles(directory=Path(__file__).resolve().parent.parent / "static", html=True), name="ui")
