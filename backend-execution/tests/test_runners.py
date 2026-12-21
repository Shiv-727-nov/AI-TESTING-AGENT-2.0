import http.server
import os
import socketserver
import sys
import threading
from typing import Iterator

import pytest

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from utils.report_generator import generate_report
from utils.zap_runner import run_baseline_scan
from utils.k6_runner import run_load_test
from utils.playwright_runner import execute_playwright_test


class _TargetHandler(http.server.BaseHTTPRequestHandler):
    """A small page for the scanner and the load generator to work against.

    Deliberately missing security headers and serving a cookie with no flags,
    so a passive audit has something true to find rather than an empty result
    that would pass whether or not the scanner ran.
    """

    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        body = (
            b"<html><head><title>Target</title></head><body><h1>Target</h1>"
            b"<form action='/login' method='post'>"
            b"<input name='user'><input name='pw' type='password'>"
            b"</form></body></html>"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Set-Cookie", "session=fixture; Path=/")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:  # noqa: A003 - stdlib signature
        pass


@pytest.fixture(scope="module")
def target_app() -> Iterator[str]:
    """The URL these two tests scan and load.

    `TARGET_APP_URL` still wins when an operator sets it, which is what it was
    for. Without it the default used to be `http://127.0.0.1:8000` - a port
    nothing in this repository starts - so `test_zap_runner` failed whenever no
    unrelated process happened to be listening there, and `test_k6_runner`
    passed on a connection error because `"status" in res` is true of a failure
    too. Serving the page here makes both assert against something that exists.
    """
    configured = os.getenv("TARGET_APP_URL")
    if configured:
        yield configured
        return
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _TargetHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()
        server.server_close()

def test_report_generator_creates_files(tmp_path):
    output_dir = str(tmp_path)
    pw_results = [{"test_id": "T01", "status": "passed", "steps": [{"step": 1}]}]
    k6_res = {"status": "passed", "avg_response_time": 100.0}
    zap_res = {"status": "completed", "findings": []}

    res = generate_report(pw_results, k6_res, zap_res, output_dir, execution_time_seconds=1.5)
    
    assert "json_report" in res
    assert "html_report" in res
    assert "pdf_report" in res

    files = os.listdir(output_dir)
    assert any(f.endswith(".json") for f in files)
    assert any(f.endswith(".html") for f in files)
    assert any(f.endswith(".pdf") for f in files)

@pytest.mark.live_network
def test_zap_runner(target_app):
    res = run_baseline_scan(target_app)
    assert res["status"] in ["completed", "warning"], res.get("error")
    assert isinstance(res["findings"], list)
    # The page above has no security headers, so a scanner that ran has
    # something to say. An empty list would mean it did not.
    assert res["findings"], "a scan of an unhardened page reported nothing"


@pytest.mark.live_network
def test_k6_runner(target_app):
    res = run_load_test(target_app, vus=1, duration="1s")
    assert "status" in res
    # Asserted because `"status" in res` alone was true of a connection error:
    # this is what distinguishes a load test that ran from one that could not
    # reach anything.
    assert res["status"] in ("passed", "failed"), res.get("error")
    assert res.get("total_requests", 0) > 0, "no request reached the target"
