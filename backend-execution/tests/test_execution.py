import os
import sys

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pytest
from fastapi.testclient import TestClient
from main import app

pytestmark = pytest.mark.live_network

client = TestClient(app)

def test_load_execution_endpoint():
    target = os.getenv("TARGET_APP_URL", "http://127.0.0.1:8000")
    response = client.post("/execute/load", json={
        "target_url": target,
        "vus": 2,
        "duration": "2s"
    })
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["message"] == "Load test completed"
    assert "result" in json_data

def test_full_execution_endpoint():
    target = os.getenv("TARGET_APP_URL", "http://127.0.0.1:8000")
    payload = {
        "app_url": target,
        "tests": [
            {
                "test_id": "TEST_01",
                "name": "Navigate Home",
                "steps": [
                    {"action": "navigate", "input": target},
                    {"action": "wait", "input": {"selector": "body"}}
                ]
            }
        ]
    }
    # Deprecated (R-R14): queues an asynchronous run instead of running it inline.
    response = client.post("/execute-tests", json=payload)
    assert response.status_code == 202
    json_data = response.json()
    assert json_data["deprecated"] is True
    assert json_data["status_url"] == f"/runs/{json_data['run_id']}"
    assert response.headers.get("Deprecation") == "true"
