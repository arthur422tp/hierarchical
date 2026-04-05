from fastapi.testclient import TestClient

from app.main import app


def test_available_texts_route_returns_json():
    client = TestClient(app)

    response = client.get("/available-texts")

    assert response.status_code == 200
    assert "available_texts" in response.json()
