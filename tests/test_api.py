from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict():
    response = client.post("/api/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_drift_detection():
    response = client.get("/api/drift")
    assert response.status_code == 200
    assert "drift_detected" in response.json()


def test_submitted_samples_can_be_analyzed():
    response = client.post("/api/drift/analyze", json={"rows": [
        {"sepal length (cm)": 7.0, "sepal width (cm)": 3.2,
         "petal length (cm)": 5.5, "petal width (cm)": 2.0},
        {"sepal length (cm)": 7.2, "sepal width (cm)": 3.1,
         "petal length (cm)": 5.8, "petal width (cm)": 2.1},
    ]})
    assert response.status_code == 200
    assert "features" in response.json()


def test_training_and_rollback_keep_version_specific_baselines():
    import numpy as np
    import app.main as module
    initial = client.get("/health").json()["active_version"]
    snapshot = {key: value.copy() for key, value in module.baseline.items()}
    second = client.post("/api/train", json={"test_size": 0.5, "n_estimators": 10}).json()["version"]
    assert client.get("/health").json()["active_version"] == initial
    assert all(np.array_equal(value, module.baseline[key]) for key, value in snapshot.items())
    assert client.post(f"/api/models/{second}/activate").status_code == 200
    assert client.get("/api/drift").json()["model_version"] == second
    assert any(not np.array_equal(value, module.baseline[key]) for key, value in snapshot.items())
    assert client.post(f"/api/models/{initial}/activate").status_code == 200
    assert all(np.array_equal(value, module.baseline[key]) for key, value in snapshot.items())
    assert all("baseline" not in row for row in client.get("/api/models").json())


def test_empty_production_samples_do_not_report_false_stability():
    assert client.post("/api/drift/analyze", json={"rows": []}).status_code == 422
