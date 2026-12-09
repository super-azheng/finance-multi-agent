"""事件流 + 数字人性化核查测试：mock 模型，不依赖网络与 key。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.data import Evidence
from finance_agent.index import PageIndex, RetrievedChunk
from finance_agent.pipeline import FinanceStoryPipeline
from finance_agent.runner import DirectRunner
from finance_agent.schemas import ProfessionalBrief, Story
from finance_agent.verify import verify_story

BRIEF = {"summary": "收入增长仍亏损", "points": [
    {"category": "key_number", "claim": "营业总收入 379,371,427.41 元",
     "value": "379,371,427.41",
     "citation": {"doc_name": "003032_2025_annual", "page_num": 71}},
    {"category": "key_number", "claim": "归母净亏损 -90,448,463.80 元",
     "value": "-90,448,463.80",
     "citation": {"doc_name": "003032_2025_annual", "page_num": 71}},
]}
STORY = """## 一句话结论
收入 3.79 亿元，归母净亏损 9044.85 万元 [003032_2025_annual p.71]。
## 发生了什么
收入增长但仍亏损。
## 为什么会这样
生意变大，成本控制住。
## 为什么重要
增长未转化为盈利。
## 风险
减值风险。
## 下季度关注点
看收入与减值。"""


class MockModel:
    def chat(self, system, user):
        if "专业财报分析师" in system:
            if "复述的理解" in user:
                return json.dumps({"verdict": "correct", "objections": [],
                                   "answers": [], "core_points_covered": True,
                                   "missing_core_points": []}, ensure_ascii=False)
            return json.dumps(BRIEF, ensure_ascii=False)
        if "财经专栏" in system:
            return STORY
        if "口述总结" in user:
            return json.dumps({"summary": "收入 3.79 亿元但还亏钱。",
                               "understood_points": ["收入", "亏损"],
                               "still_unclear": []}, ensure_ascii=False)
        return json.dumps({"understanding": "收入涨了但还是亏的。",
                           "questions": [], "understood_core": True},
                          ensure_ascii=False)


def test_pipeline_emits_stage_events():
    pages = [Evidence(doc_name="003032_2025_annual", page_num=71,
                      text="营业总收入 379,371,427.41 归母净亏损 -90,448,463.80",
                      full_page_text="营业总收入 379,371,427.41 归母净亏损 -90,448,463.80")]
    events = []
    result = FinanceStoryPipeline(PageIndex(pages), DirectRunner(MockModel())).run(
        "为什么亏损", on_event=events.append)
    stages = [(e["type"], e["stage"]) for e in events if e["type"] != "token"]
    assert stages == [
        ("stage_start", "retrieve"), ("stage_done", "retrieve"),
        ("stage_start", "brief"), ("stage_done", "brief"),
        ("stage_start", "dialogue_lay"), ("stage_done", "dialogue_lay"),
        ("stage_start", "dialogue_pro"), ("stage_done", "dialogue_pro"),
        ("stage_start", "lay_summary"), ("stage_done", "lay_summary"),
        ("stage_start", "story"), ("stage_done", "story"),
        ("stage_start", "verify"), ("stage_done", "verify"),
    ]
    assert any(e["type"] == "token" and e["stage"] == "story" for e in events)
    assert result.verification.passed


def test_verify_accepts_humanized_units():
    brief = ProfessionalBrief.model_validate(BRIEF)
    chunks = [RetrievedChunk("003032_2025_annual", 71,
                             "379,371,427.41 -90,448,463.80", 1.0)]
    assert verify_story(Story(markdown=STORY), brief, chunks).passed
    bad = Story(markdown=STORY.replace("3.79", "9.99"))
    assert not verify_story(bad, brief, chunks).passed
