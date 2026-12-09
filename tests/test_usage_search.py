"""token 统计 + 分析师联网搜索 + 新画像提示词测试（mock，不依赖网络/key）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.data import Evidence
from finance_agent.index import PageIndex
from finance_agent.pipeline import FinanceStoryPipeline
from finance_agent.roles import lay_role
from finance_agent.runner import DirectRunner
from finance_agent.schemas import UserProfile

BRIEF = {"summary": "收入增长仍亏损", "points": [
    {"category": "clue", "claim": "收入 3.79 亿元但减值扩大",
     "value": "379,371,427.41",
     "citation": {"doc_name": "003032_2025_annual", "page_num": 71}}]}
STORY = """## 一句话结论
收入 3.79 亿元 [003032_2025_annual p.71]，但仍在亏损。
## 发生了什么
收入增长。
## 为什么重要
增长未转化为盈利。
## 风险
减值风险。
## 下季度关注点
看减值。"""


class UsageModel:
    """每次调用报固定 usage；分析师先决定搜索、再出要点。"""

    def __init__(self):
        self.last_usage = None
        self.brief_prompts = []

    def chat(self, system, user):
        self.last_usage = {"input_tokens": 100, "output_tokens": 50,
                           "total_tokens": 150}
        if "专业财报分析师" in system:
            if "联网搜索工具" in user:
                return json.dumps({"queries": ["传智教育 行业背景"]})
            self.brief_prompts.append(user)
            return json.dumps(BRIEF, ensure_ascii=False)
        if "财经专栏" in system:
            return STORY
        return json.dumps({"questions": []})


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
    # brief 阶段 2 次调用（搜索决策+要点），lay 1 次，story 1 次
    assert result.usage["brief"]["total_tokens"] == 300
    assert result.usage["lay_questions"]["total_tokens"] == 150
    assert result.usage["story"]["total_tokens"] == 150
    assert result.usage["total"]["total_tokens"] == 600
    assert result.usage["total"]["input_tokens"] == 400
    done = {e["stage"]: e for e in events if e["type"] == "stage_done"}
    assert done["brief"]["usage"]["calls"] == 2
    assert done["story"]["usage"]["output_tokens"] == 50


def test_analyst_search_injected_with_source():
    model = UsageModel()
    events = []
    FinanceStoryPipeline(_index(), DirectRunner(model),
                         searcher=FakeSearcher()).run(
        "为什么亏损", on_event=events.append)
    searches = [e for e in events if e["type"] == "search"]
    assert searches and searches[0]["query"] == "传智教育 行业背景"
    assert searches[0]["results"][0]["url"] == "https://example.com/a"
    assert "联网搜索结果" in model.brief_prompts[0]
    assert "example.com" in model.brief_prompts[0]


def test_no_searcher_no_search_call():
    model = UsageModel()
    events = []
    result = FinanceStoryPipeline(_index(), DirectRunner(model)).run(
        "为什么亏损", on_event=events.append)
    assert not [e for e in events if e["type"] == "search"]
    assert result.usage["brief"]["calls"] == 1


def test_lay_persona_is_struggling_high_schooler():
    role = lay_role(UserProfile())
    assert "九年义务教育" in role.system_prompt
    assert "高一学生" in role.system_prompt
    assert "挑刺" in role.system_prompt
