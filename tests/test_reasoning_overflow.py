"""推理独白吃光输出回归（2026-12-11 茅台找线失败）。

日志形态：model=deepseek-flash，content 为空、finish_reason=length、
reasoning_chars 13200/13365/17748、output_tokens=8000（上限）。
json mode 未被端点拒绝；根因是默认 thinking=high 的推理 token
计入 max_tokens。修复：JSON 角色 payload 关思考
（thinking.type=disabled + reasoning_effort=none，端点拒绝时逐级
降级）；extract_json 从长推理里捞最后一个完整 JSON；重试提示
识别推理独白形态。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.llm import OpenAICompatibleModel
from finance_agent.roles import finder_turn
from finance_agent.schemas import extract_json
from finance_agent.data import Evidence
from finance_agent.index import PageIndex

GOOD = {"response": "认输换线", "candidates": [
    {"line": "收入涨了却还亏", "numbers": [], "why": "最反常"}]}


def _chunks():
    return PageIndex([Evidence(
        doc_name="600519_2025_annual", page_num=54,
        text="营业收入 1688.38亿元",
        full_page_text="营业收入 1688.38亿元")]).retrieve("表现")


# ---- extract_json：推理独白里捞 JSON ----

def test_extract_reasoning_monologue_then_json():
    text = ("Let me reconstruct. I need to respond to challenger's "
            "attack, concede where defeated... {example} 引用 [p.54] "
            + "想了很多。{草稿} " * 20
            + "\n最终结果：\n" + json.dumps(GOOD, ensure_ascii=False))
    assert extract_json(text) == GOOD


def test_extract_reasoning_then_code_fence_json():
    text = ("让我想想挑战者的攻击。{不是json} " * 10
            + "\n```json\n" + json.dumps(GOOD, ensure_ascii=False)
            + "\n```")
    assert extract_json(text) == GOOD


def test_extract_pure_reasoning_no_json_raises():
    with pytest.raises(ValueError, match="找不到 JSON"):
        extract_json("Let me reconstruct. What evidence do I have "
                     "from the fragments? 营业收入 1688.38亿元 [p.54]")


def test_extract_first_object_semantics_kept():
    assert extract_json('{"a": 1} {"b": 2}') == {"a": 1}


# ---- llm payload：JSON 角色关思考 + 逐级降级 ----

class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def _ok(content='{"a": 1}'):
    return _Resp(200, {"choices": [{"finish_reason": "stop",
                                    "message": {"content": content}}]})


def test_json_mode_disables_thinking(monkeypatch):
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(json)
        return _ok()

    import httpx
    monkeypatch.setattr(httpx, "post", fake_post)
    model = OpenAICompatibleModel(api_key="k", model="deepseek-flash",
                                  base_url="https://api.deepseek.com")
    model.chat("s", "只输出 JSON", json_mode=True)
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["thinking"] == {"type": "disabled"}
    assert seen["reasoning_effort"] == "none"
    # 非 JSON 角色不带这些参数（写手/小白保持原行为）
    seen.clear()
    model.chat("s", "写一段话")
    assert "thinking" not in seen and "response_format" not in seen


def test_thinking_rejected_downgrades_stepwise(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(dict(json))
        if "thinking" in json:
            return _Resp(400, {"error": "thinking unsupported"})
        if "response_format" in json:
            return _Resp(400, {"error": "response_format unsupported"})
        return _ok()

    import httpx
    monkeypatch.setattr(httpx, "post", fake_post)
    model = OpenAICompatibleModel(api_key="k", model="m",
                                  base_url="https://example.com/v1")
    assert model.chat("s", "只输出 JSON", json_mode=True) == '{"a": 1}'
    assert len(calls) == 3
    assert "thinking" in calls[0] and "response_format" in calls[0]
    assert "thinking" not in calls[1] and "response_format" in calls[1]
    assert "response_format" not in calls[2]
    # 记住降级，下次直接裸请求
    model.chat("s", "只输出 JSON", json_mode=True)
    assert "thinking" not in calls[3]
    assert "response_format" not in calls[3]


# ---- run_json 重试：推理独白形态触发从简提示 ----

def test_reasoning_monologue_retry_brevity():
    class MonologueThenGood:
        def __init__(self):
            self.calls = 0
            self.prompts = []

        def run(self, role, task, on_token=None, json_mode=False):
            self.calls += 1
            self.prompts.append(task)
            if self.calls == 1:
                return ("Let me reconstruct. I need to respond to "
                        "challenger's attack... " * 50)
            return json.dumps(GOOD, ensure_ascii=False)

    runner = MonologueThenGood()
    data = finder_turn(runner, "表现如何", _chunks(), [])
    assert data["candidates"][0]["line"] == "收入涨了却还亏"
    assert runner.calls == 2
    assert "没有给出 JSON" in runner.prompts[1]
    assert "内容从简" in runner.prompts[1]
