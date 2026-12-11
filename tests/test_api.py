from fastapi.testclient import TestClient

from app.main import app
from app.db.database import init_db


def test_health_endpoint():
    init_db()
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_sectors_endpoint():
    client = TestClient(app)
    response = client.get("/api/sectors")
    assert response.status_code == 200
    assert "technology" in response.json()["sectors"]
