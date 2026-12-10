"""当前任务接回（2026-12-10：提交连接被重置后任务在跑却哪都看不到）。

GET /tasks/current 返回正在跑的任务元信息；409 带上当前 task_id/公司，
前端可接回轮询。真实 HTTP 服务 + mock _run_task，不跑模型。
"""
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent import server

TOKEN = "test-token"


@pytest.fixture()
def http_server(monkeypatch):
    server._tasks.clear()
    server._running_task_id = None
    monkeypatch.setattr(server, "TOKEN", TOKEN)
    monkeypatch.setattr(server, "list_companies", lambda: [
        {"code": "003032", "name": "传智教育", "years": [2025],
         "uploaded": False}])
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    server._tasks.clear()
    server._running_task_id = None


def _call(base, method, path, body=None, token=TOKEN):
    req = urllib.request.Request(
        base + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_current_task_lifecycle_and_409(http_server, monkeypatch):
    # 无任务：null；无鉴权：401（与其它接口同一套 Bearer）
    status, payload = _call(http_server, "GET", "/tasks/current", token=None)
    assert status == 401
    status, payload = _call(http_server, "GET", "/tasks/current")
    assert status == 200 and payload == {"current_task": None}

    release = threading.Event()

    def fake_run(task_id, body):
        release.wait(timeout=10)
        server._tasks[task_id]["status"] = "done"
        server._finish_task(task_id)

    monkeypatch.setattr(server, "_run_task", fake_run)
    status, payload = _call(http_server, "POST", "/tasks", {
        "code": "003032", "year": 2025, "api_key": "should-not-leak"})
    assert status == 202
    task_id = payload["task_id"]

    # 正在跑：元信息齐全，问题缺省值已填，不泄漏 api_key
    status, payload = _call(http_server, "GET", "/tasks/current")
    assert status == 200
    current = payload["current_task"]
    assert current["task_id"] == task_id
    assert current["code"] == "003032"
    assert current["company"] == "传智教育"
    assert current["year"] == 2025
    assert current["question"] == server.DEFAULT_QUESTION
    assert current["status"] == "running"
    assert abs(current["started_at"] - time.time()) < 60
    assert "should-not-leak" not in json.dumps(payload)

    # 再提交：409 带当前 task_id 与公司信息，可直接接回
    status, payload = _call(http_server, "POST", "/tasks", {
        "code": "600519", "year": 2025, "api_key": "x"})
    assert status == 409
    assert payload["task_id"] == task_id
    assert payload["code"] == "003032"
    assert payload["company"] == "传智教育"
    assert payload["year"] == 2025
    assert payload["current_task"]["task_id"] == task_id

    # 结束后回到 null
    release.set()
    for _ in range(50):
        status, payload = _call(http_server, "GET", "/tasks/current")
        if payload["current_task"] is None:
            break
        time.sleep(0.1)
    assert payload == {"current_task": None}
