"""token 统计 + 找线 agent 联网搜索测试（mock，不依赖网络/key）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.data import Evidence
from finance_agent.index import PageIndex
from finance_agent.pipeline import FinanceStoryPipeline
from finance_agent.roles import SIMPLE_LAY
from finance_agent.runner import DirectRunner

THREAD = {"line": "收入 3.79 亿元却还亏，减值窟窿在变大",
          "numbers": [{"label": "收入", "value": "3.79亿元",
                       "citation": {"doc_name": "003032_2025_annual",
                                    "page_num": 71}}],
          "why": "最反常"}
STORY = "收入 3.79 亿元，却还在亏钱？核心就一条：减值的窟窿在变大。接下来只看窟窿还变不变大。"


class UsageModel:
    """每次调用报固定 usage；找线先决定搜索、再提候选。"""

    def __init__(self):
        self.last_usage = None
        self.finder_prompts = []

    def chat(self, system, user):
        self.last_usage = {"input_tokens": 100, "output_tokens": 50,
                           "total_tokens": 150}
        if "找线分析师" in system and "你是挑战者" not in system:
            if "联网搜索工具" in user:
                return json.dumps({"queries": ["传智教育 行业背景"]})
            self.finder_prompts.append(user)
            return json.dumps({"response": "", "candidates": [THREAD]},
                              ensure_ascii=False)
        if "挑战者" in system:
            return json.dumps({"attacks": [], "accepted": True,
                               "verdict": "就是它", "final_thread": THREAD},
                              ensure_ascii=False)
        if "爆款写手" in system:
            if "understood_ratio" in user:
                return json.dumps({"understood_ratio": 0.8,
                                   "judgement": "懂了", "done": True,
                                   "rewrite": ""}, ensure_ascii=False)
            return STORY
        return "懂了。窟窿大。"


class FakeSearcher:
    def search(self, query, max_results=5):
        return [{"title": "行业新闻", "url": "https://example.com/a",
                 "content": "职业教育行业背景"}]


def _index():
    return PageIndex([Evidence(
        doc_name="003032_2025_annual", page_num=71,
        text="营业总收入 379,371,427.41",
        full_page_text="营业总收入 379,371,427.41")])


def test_usage_per_stage_and_total():
    model = UsageModel()
    events = []
    result = FinanceStoryPipeline(
        _index(), DirectRunner(model), searcher=FakeSearcher()).run(
        "为什么亏损", on_event=events.append)
    # thread_finder 2 次（搜索决策+候选），其余各 1 次
    assert result.usage["thread_finder"]["total_tokens"] == 300
    assert result.usage["challenger"]["total_tokens"] == 150
    assert result.usage["writer"]["total_tokens"] == 150
    assert result.usage["lay"]["total_tokens"] == 150
    assert result.usage["writer_judge"]["total_tokens"] == 150
    assert result.usage["total"]["total_tokens"] == 900
    done = {e["stage"]: e for e in events if e["type"] == "stage_done"}
    assert done["writer"]["usage"]["output_tokens"] == 50


def test_search_injected_with_source():
    model = UsageModel()
    events = []
    FinanceStoryPipeline(_index(), DirectRunner(model),
                         searcher=FakeSearcher()).run(
        "为什么亏损", on_event=events.append)
    searches = [e for e in events if e["type"] == "search"]
    assert searches and searches[0]["query"] == "传智教育 行业背景"
    assert searches[0]["results"][0]["url"] == "https://example.com/a"
    assert "联网搜索结果" in model.finder_prompts[0]
    assert "example.com" in model.finder_prompts[0]


def test_no_searcher_no_search_call():
    model = UsageModel()
    events = []
    result = FinanceStoryPipeline(_index(), DirectRunner(model)).run(
        "为什么亏损", on_event=events.append)
    assert not [e for e in events if e["type"] == "search"]
    assert result.usage["thread_finder"]["calls"] == 1
    assert result.thread_stop_reason == "accepted"


def test_simple_lay_persona():
    assert "刚会说话" in SIMPLE_LAY.system_prompt
    assert "听不懂" in SIMPLE_LAY.system_prompt
