"""JSON 容错 + 单步重试 + 失败保留进度测试（mock，不依赖网络与 key）。

背景：传智教育任务跑 2 分 18 秒死于模型 JSON 第 859 字符不合法
（Expecting ',' delimiter），整任务终止、进度全丢。
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.data import Evidence
from finance_agent.index import PageIndex
from finance_agent.pipeline import FinanceStoryPipeline, PipelineError
from finance_agent.roles import challenger_turn, finder_turn, writer_judge
from finance_agent.runner import DirectRunner
from finance_agent.schemas import CandidateThread, extract_json
from finance_agent import server


# ---- extract_json 容错修复 ----

def test_extract_trailing_comma():
    assert extract_json('{"a": 1, "b": [1, 2,],}') == {"a": 1, "b": [1, 2]}


def test_extract_chinese_structural_punct():
    text = '{"a"：1，"b"：[1，2，]，"c"："收入：3.79亿元，亏损"}'
    # 结构位置的：，修掉；字符串内容里的中文标点原样保留
    assert extract_json(text) == {"a": 1, "b": [1, 2],
                                  "c": "收入：3.79亿元，亏损"}


def test_extract_code_fence_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('好的，结果如下：{"a": 1} 以上就是全部。') == {"a": 1}
    assert extract_json('{"a": 1} {"b": 2}') == {"a": 1}  # 只取首个完整对象


def test_extract_unescaped_quotes():
    # 原故障形态：字符串内未转义引号 → Expecting ',' delimiter
    text = '{"line": "他说"收入涨了"却亏", "n": 3}'
    assert extract_json(text) == {"line": '他说"收入涨了"却亏', "n": 3}


def test_extract_single_and_chinese_quotes():
    assert extract_json("{'a': 'x', 'b': True, 'c': None}") == {
        "a": "x", "b": True, "c": None}
    assert extract_json('{"a": “中文引号”}') == {"a": "中文引号"}


def test_extract_missing_comma_and_control_char():
    assert extract_json('{"a": 1 "b": 2}') == {"a": 1, "b": 2}
    assert extract_json('{"a": "line1\nline2"}') == {"a": "line1\nline2"}


def test_extract_truncated_keeps_outer_structure():
    text = '{"candidates": [{"line": "x", "numbers": []}], "response": ""'
    data = extract_json(text)
    assert data["candidates"][0]["line"] == "x"
    assert data["response"] == ""


def test_extract_unfixable_raises():
    with pytest.raises(ValueError):
        extract_json("完全没有 json")
    with pytest.raises(ValueError):
        extract_json('{"a": }')


# ---- 单步重试 ----

GOOD_CANDIDATES = {"response": "", "candidates": [
    {"line": "收入涨了却还亏", "numbers": [], "why": "最反常"}]}
BAD = "抱歉，我先想想……（没有输出 JSON）"


class FlakyRunner:
    """前 fail_times 次输出坏 JSON，之后输出 good；记录 prompt 与 token。"""

    def __init__(self, good, fail_times=1):
        self.good = good
        self.fail_times = fail_times
        self.calls = 0
        self.prompts = []

    def run(self, role, task, on_token=None):
        self.calls += 1
        self.prompts.append(task)
        text = BAD if self.calls <= self.fail_times else self.good
        if on_token:
            on_token(text)
        return text


def _chunks():
    return PageIndex([Evidence(
        doc_name="003032_2025_annual", page_num=71,
        text="营业总收入 379,371,427.41",
        full_page_text="营业总收入 379,371,427.41")]).retrieve("为什么亏损")


def test_finder_retry_succeeds_and_tokens_not_duplicated():
    runner = FlakyRunner(json.dumps(GOOD_CANDIDATES, ensure_ascii=False))
    tokens = []
    data = finder_turn(runner, "为什么亏损", _chunks(), [],
                       on_token=tokens.append)
    assert data["candidates"][0]["line"] == "收入涨了却还亏"
    assert runner.calls == 2
    # 重试提示回喂解析错误并要求只输出合法 JSON
    assert "解析错误" in runner.prompts[1]
    assert "只输出一个合法的 JSON" in runner.prompts[1]
    # token 只推首试，重试不重复推送
    assert tokens == [BAD]


def test_challenger_and_writer_judge_retry():
    runner = FlakyRunner(json.dumps(
        {"attacks": [], "accepted": True, "verdict": "就是它",
         "final_thread": GOOD_CANDIDATES["candidates"][0]},
        ensure_ascii=False))
    candidates = [CandidateThread.model_validate(
        GOOD_CANDIDATES["candidates"][0])]
    data = challenger_turn(runner, "为什么亏损", _chunks(), candidates, [])
    assert data["accepted"] is True and runner.calls == 2

    runner = FlakyRunner(json.dumps(
        {"understood_ratio": 0.8, "judgement": "懂了", "done": True,
         "rewrite": ""}, ensure_ascii=False))
    data = writer_judge(runner, candidates[0], "稿子", "懂了", 2, 0)
    assert data["done"] is True and runner.calls == 2


def test_retry_exhausted_raises_after_3_attempts():
    runner = FlakyRunner("永远不是 JSON", fail_times=99)
    with pytest.raises(ValueError, match="共尝试 3 次"):
        finder_turn(runner, "为什么亏损", _chunks(), [])
    assert runner.calls == 3


def test_retry_usage_counted_once_per_attempt():
    class Model:
        def __init__(self):
            self.calls = 0
            self.last_usage = None

        def chat(self, system, user):
            self.calls += 1
            self.last_usage = {"input_tokens": 10, "output_tokens": 5,
                               "total_tokens": 15}
            return BAD if self.calls == 1 else json.dumps(
                GOOD_CANDIDATES, ensure_ascii=False)

    runner = DirectRunner(Model())
    finder_turn(runner, "为什么亏损", _chunks(), [])
    # 两次真实调用各计一次，不重复、不漏计
    assert runner.total_usage == {"input_tokens": 20, "output_tokens": 10,
                                  "total_tokens": 30, "calls": 2}


# ---- 失败保留进度 ----

class DiesOnRound2Finder:
    """第 1 轮找线/挑战者正常（不认可），第 2 轮找线永远坏 JSON。"""

    def __init__(self):
        self.finder_calls = 0

    def chat(self, system, user):
        if "找线分析师" in system and "你是挑战者" not in system:
            self.finder_calls += 1
            if self.finder_calls == 1:
                return json.dumps(GOOD_CANDIDATES, ensure_ascii=False)
            return BAD
        if "挑战者" in system:
            return json.dumps({"attacks": ["还不够核心"], "accepted": False,
                               "verdict": "再找", "final_thread": None},
                              ensure_ascii=False)
        raise AssertionError(system[:50])


def test_pipeline_failure_carries_partial_rounds():
    events = []
    pipeline = FinanceStoryPipeline(
        PageIndex([Evidence(doc_name="003032_2025_annual", page_num=71,
                            text="营业总收入 379,371,427.41",
                            full_page_text="营业总收入 379,371,427.41")]),
        DirectRunner(DiesOnRound2Finder()))
    with pytest.raises(PipelineError) as excinfo:
        pipeline.run("为什么亏损", on_event=events.append)
    partial = excinfo.value.partial
    assert partial["last_stage"] == "thread_finder"
    assert partial["last_round"] == 2
    # 第 1 轮完整保留：候选 + 攻击
    assert len(partial["thread_rounds"]) == 1
    assert partial["thread_rounds"][0]["candidates"][0]["line"] == "收入涨了却还亏"
    assert partial["thread_rounds"][0]["attacks"] == ["还不够核心"]
    stages = [(s["stage"], s["round"]) for s in partial["completed_stages"]]
    assert ("thread_finder", 1) in stages and ("challenger", 1) in stages
    assert partial["usage"]["total"]["calls"] > 0
    json.dumps(partial, ensure_ascii=False)  # 必须可序列化给前端


def test_server_task_error_carries_partial():
    task = {"status": "running", "events": [
        {"seq": 1, "type": "task_start"},
        {"seq": 2, "type": "token", "stage": "thread_finder", "delta": "x"},
        {"seq": 3, "type": "stage_done", "stage": "thread_finder",
         "round": 1, "output": {"candidates": []}},
    ]}
    partial = {"thread_rounds": [{"round": 1}], "writer_rounds": []}
    server._fail_task(task, PipelineError("ValueError: 坏 JSON", partial))
    assert task["status"] == "error"
    assert task["partial"] == partial
    error_event = task["events"][-1]
    assert error_event["type"] == "task_error"
    assert "坏 JSON" in error_event["error"]
    assert error_event["partial"] == partial
    # partial_events 带失败前事件但不带 token（体积/重复）
    assert [e["type"] for e in error_event["partial_events"]] == [
        "task_start", "stage_done"]
