"""空输出回归（2026-12-10 找线三次输出为空报「找不到 JSON:」）。

形态：推理型模型思考 token 吃光 max_tokens / JSON 写进
reasoning_content，content 为空。修复：json mode、推理兜底、
空输出升级重试（要求从简直接出 JSON）、失败留日志。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent import llm as llm_mod
from finance_agent.llm import OpenAICompatibleModel
from finance_agent.roles import finder_turn
from finance_agent.runner import DirectRunner
from finance_agent.schemas import extract_json
from finance_agent.data import Evidence
from finance_agent.index import PageIndex

GOOD = {"response": "", "candidates": [
    {"line": "收入涨了却还亏", "numbers": [], "why": "最反常"}]}


def _chunks():
    return PageIndex([Evidence(
        doc_name="003032_2025_annual", page_num=71,
        text="营业总收入 379,371,427.41",
        full_page_text="营业总收入 379,371,427.41")]).retrieve("为什么亏损")


def test_extract_json_empty_clear_message():
    with pytest.raises(ValueError, match="输出为空"):
        extract_json("")
    with pytest.raises(ValueError, match="输出为空"):
        extract_json("   \n ")


class EmptyThenGoodRunner:
    def __init__(self):
        self.calls = 0
        self.prompts = []
        self.json_modes = []

    def run(self, role, task, on_token=None, json_mode=False):
        self.calls += 1
        self.prompts.append(task)
        self.json_modes.append(json_mode)
        return "" if self.calls == 1 else json.dumps(GOOD, ensure_ascii=False)


def test_empty_output_retries_with_brevity_and_json_mode():
    runner = EmptyThenGoodRunner()
    data = finder_turn(runner, "为什么亏损", _chunks(), [])
    assert data["candidates"][0]["line"] == "收入涨了却还亏"
    assert runner.calls == 2
    assert runner.json_modes == [True, True]
    assert "没有给出 JSON" in runner.prompts[1]
    assert "内容从简" in runner.prompts[1]
    assert "第一个字符必须是 {" in runner.prompts[0]


def test_empty_output_exhausted_message():
    class AlwaysEmpty:
        def run(self, role, task, on_token=None, json_mode=False):
            return "  "
    with pytest.raises(ValueError, match="输出为空"):
        finder_turn(AlwaysEmpty(), "为什么亏损", _chunks(), [])


class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_chat_json_mode_payload_and_reasoning_fallback(monkeypatch):
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(json)
        return _Resp(200, {"usage": {"prompt_tokens": 1,
                                     "completion_tokens": 2,
                                     "total_tokens": 3},
                           "choices": [{"finish_reason": "length",
                                        "message": {
                                            "content": "",
                                            "reasoning_content":
                                                '{"candidates": []}'}}]})

    import httpx
    monkeypatch.setattr(httpx, "post", fake_post)
    model = OpenAICompatibleModel(api_key="x", model="m",
                                  base_url="https://example.com/v1")
    out = model.chat("s", "只输出 JSON", json_mode=True)
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["max_tokens"] == llm_mod.MAX_TOKENS == 32_000
    assert out == '{"candidates": []}'  # 推理文本兜底
    assert model.last_finish_reason == "length"


def test_chat_json_mode_rejected_falls_back(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(dict(json))
        if "response_format" in json:
            return _Resp(400, {"error": "response_format unsupported"})
        return _Resp(200, {"choices": [{"finish_reason": "stop",
                                        "message": {"content": '{"a": 1}'}}]})

    import httpx
    monkeypatch.setattr(httpx, "post", fake_post)
    model = OpenAICompatibleModel(api_key="x", model="m",
                                  base_url="https://example.com/v1")
    assert model.chat("s", "只输出 JSON", json_mode=True) == '{"a": 1}'
    # 降级：剥 response_format 重试
    assert len(calls) == 2 and "response_format" not in calls[1]
    assert "thinking" not in calls[0] and "reasoning_effort" not in calls[0]
    # 记住端点不支持，下次不再试
    model.chat("s", "只输出 JSON", json_mode=True)
    assert "response_format" not in calls[2]


def test_direct_runner_passes_json_mode():
    class Model:
        last_usage = None

        def chat(self, system, user, json_mode=False):
            assert json_mode is True
            return json.dumps(GOOD, ensure_ascii=False)

    data = finder_turn(DirectRunner(Model()), "为什么亏损", _chunks(), [])
    assert data["candidates"]
