import os
import sys

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import pytest
from utils.api_runner import execute_api_test, execute_api_test_suite

pytestmark = pytest.mark.live_network

def test_api_runner_get_request():
    test_case = {
        "test_id": "API_TEST_01",
        "name": "Public API GET Check",
        "method": "GET",
        "url": "https://jsonplaceholder.typicode.com/posts/1",
        "expected_status": 200,
        "max_latency_ms": 5000,
        "assertions": [
            {"type": "json_key_exists", "key": "userId"},
            {"type": "body_contains", "value": "title"}
        ]
    }
    result = execute_api_test(test_case)
    assert result["status"] == "passed"
    assert result["status_code"] == 200
    assert result["response_time_ms"] > 0
    assert len(result["assertions"]) >= 3

def test_api_runner_suite():
    tests = [
        {
            "test_id": "API_S01",
            "name": "Suite GET",
            "method": "GET",
            "url": "https://jsonplaceholder.typicode.com/todos/1",
            "expected_status": 200
        }
    ]
    suite_res = execute_api_test_suite(tests)
    assert suite_res["status"] == "completed"
    assert suite_res["total_run"] == 1
    assert suite_res["passed"] == 1
