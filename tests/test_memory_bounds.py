"""内存护栏（2026-12-10 OOM 教训）：上限/淘汰/串行/压缩。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent import server
from finance_agent.llm import MAX_OUTPUT_CHARS, MAX_TOKENS, OpenAICompatibleModel
from finance_agent.schemas import extract_json


@pytest.fixture(autouse=True)
def clean_state():
    server._tasks.clear()
    server._index_cache.clear()
    server._running_task_id = None
    yield
    server._tasks.clear()
    server._index_cache.clear()
    server._running_task_id = None


def test_index_cache_lru_evicts(monkeypatch):
    built = []
    monkeypatch.setattr(server, "_build_index",
                        lambda code, year: built.append(code) or object())
    a = server._get_index("A", 2025)
    server._get_index("B", 2025)
    assert server._get_index("A", 2025) is a  # 命中不重建，A 变最新
    server._get_index("C", 2025)  # 超上限淘汰最旧的 B
    assert list(server._index_cache) == ["A_2025", "C_2025"]
    assert built == ["A", "B", "C"]


def test_events_capped_and_seq_monotonic(monkeypatch):
    monkeypatch.setattr(server, "MAX_EVENTS_PER_TASK", 10)
    task = {"status": "running", "events": [], "next_seq": 0}
    for i in range(30):
        server._emit(task, {"type": "token", "stage": "writer",
                            "delta": f"字{i}"})
    server._emit(task, {"type": "stage_done", "stage": "writer",
                        "output": {"draft": "稿"}})
    assert len(task["events"]) <= 11
    seqs = [e["seq"] for e in task["events"]]
    assert seqs == sorted(seqs) and seqs[-1] == 31  # seq 不回退
    assert task["events"][-1]["type"] == "stage_done"  # 阶段事件不丢


def test_compact_and_evict_finished_tasks():
    for i in range(8):
        task = {"status": "done", "next_seq": 0, "events": [
            {"seq": 1, "type": "token", "delta": "x" * 100},
            {"seq": 2, "type": "task_done", "result": {}}]}
        server._tasks[f"t{i}"] = task
        server._finish_task(f"t{i}")
    assert len(server._tasks) == server.MAX_FINISHED_TASKS
    for task in server._tasks.values():
        assert all(e["type"] != "token" for e in task["events"])


def test_finish_releases_running_lock():
    server._tasks["t1"] = {"status": "done", "events": [], "next_seq": 0}
    server._running_task_id = "t1"
    server._finish_task("t1")
    assert server._running_task_id is None


def test_extract_json_rejects_oversize():
    with pytest.raises(ValueError, match="异常过长"):
        extract_json('{"a": "' + "x" * 130_000 + '"}')


def test_llm_output_caps_defined():
    assert 0 < MAX_TOKENS <= 8000
    assert 0 < MAX_OUTPUT_CHARS <= 100_000
    model = OpenAICompatibleModel(api_key="k", model="m",
                                  base_url="https://example.com/v1")
    assert model.model == "m"
