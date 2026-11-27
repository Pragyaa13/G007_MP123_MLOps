from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
VALID_PAYLOAD = {
    "queue_wait_sec": 300,
    "agent_exp_months": 24,
    "previous_calls": 3,
    "issue_count": 2,
    "hour": 10,
    "caller_age": 35,
    "language": "english",
    "team": "Team Alpha"
}   
def test_valid_prediction():
    response = client.post(
        "/predict",
        json=VALID_PAYLOAD
    )

    assert response.status_code == 200
    assert "prediction" in response.json()
    assert isinstance(response.json()["prediction"], (int, float))
def test_negative_queue_wait():
    payload = VALID_PAYLOAD.copy()
    payload["queue_wait_sec"] = -10

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422    
def test_invalid_agent_experience():
    payload = VALID_PAYLOAD.copy()
    payload["agent_exp_months"] = 101

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422    