from fastapi.testclient import TestClient
from app.demo import app, requests

client = TestClient(app)

def test_demo_dashboard_and_health():
    assert client.get("/").url.path == "/ui/"
    assert client.get("/health").json()["demo"] is True
    assert "ModelWatch" in client.get("/ui/").text

def test_prediction_and_drift_work():
    result = client.post("/api/predict", json={"features":[5.1,3.5,1.4,0.2]})
    assert result.status_code == 200
    assert result.json()["prediction"] == "setosa"
    assert client.get("/api/drift").json()["drift_detected"]
    assert client.get("/api/predictions").json() == []

def test_demo_blocks_management_and_invalid_payloads():
    assert client.post("/api/train", json={}).status_code == 404
    assert client.post("/api/models/v1/activate", json={}).status_code == 404
    assert client.post("/api/datasets/upload", files={"file":("x.csv", "data")}).status_code == 404
    assert client.post("/api/predict", json={"features":[-1,2,3,4]}).status_code == 422
    assert client.post("/api/predict", json={"features":[1]*500}).status_code in (413,422)

def test_demo_rate_limit():
    requests.clear()
    for _ in range(120):
        requests.append(__import__("time").monotonic())
    assert client.get("/api/drift").status_code == 429
    requests.clear()
