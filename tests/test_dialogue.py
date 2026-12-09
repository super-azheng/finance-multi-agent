"""对话循环测试：理解→异议→搞清终止 / 最大轮数 / 口述总结 / 故事受众。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.data import Evidence
from finance_agent.index import PageIndex
from finance_agent.pipeline import FinanceStoryPipeline
from finance_agent.roles import STORYTELLER
from finance_agent.runner import DirectRunner

BRIEF = {"summary": "收入增长仍亏损", "points": [
    {"category": "key_number", "claim": "收入 3.79 亿元",
     "value": "379,371,427.41",
     "citation": {"doc_name": "003032_2025_annual", "page_num": 71}}]}
STORY = """## 一句话结论
收入 3.79 亿元 [003032_2025_annual p.71]，但还亏钱。
## 发生了什么
卖的东西变多了。
## 为什么会这样
花钱的地方也变多了。
## 为什么重要
赚的钱还不够花。
## 风险
可能继续亏。
## 下季度关注点
看还亏不亏。"""


def _index():
    return PageIndex([Evidence(
        doc_name="003032_2025_annual", page_num=71,
        text="营业总收入 379,371,427.41",
        full_page_text="营业总收入 379,371,427.41")])


class NeverUnderstandsModel:
    """非专业永远不懂、专业永远判定没搞清：验证最大轮数终止。"""

    def __init__(self):
        self.lay_turns = 0
        self.story_prompt = ""

    def chat(self, system, user):
        if "专业财报分析师" in system:
            if "复述的理解" in user:
                return json.dumps({
                    "verdict": "wrong", "objections": ["收入涨不等于赚钱"],
                    "answers": [{"answer": "像小卖部卖得多但进货更贵。",
                                 "citations": [{"doc_name": "003032_2025_annual",
                                                "page_num": 71}]}],
                    "core_points_covered": False,
                    "missing_core_points": ["利润和收入的区别"]},
                    ensure_ascii=False)
            return json.dumps(BRIEF, ensure_ascii=False)
        if "财经专栏" in system:
            self.story_prompt = user
            return STORY
        if "口述总结" in user:
            return json.dumps({"summary": "收入涨了但还是亏，我大概懂了。",
                               "understood_points": ["收入"],
                               "still_unclear": ["利润"]}, ensure_ascii=False)
        self.lay_turns += 1
        return json.dumps({
            "understanding": "收入涨了就是赚钱了。",
            "questions": [{"category": "number_relation",
                           "question": "收入涨了为什么还亏？",
                           "related_claim": "收入 3.79 亿元"}],
            "understood_core": False}, ensure_ascii=False)


def test_dialogue_stops_at_max_rounds_then_summary():
    model = NeverUnderstandsModel()
    events = []
    result = FinanceStoryPipeline(_index(), DirectRunner(model)).run(
        "为什么亏损", on_event=events.append)
    assert len(result.dialogue) == 5  # 最大轮数
    assert result.dialogue_stop_reason == "max_rounds"
    assert all(d.verdict == "wrong" and d.objections for d in result.dialogue)
    assert result.lay_summary is not None
    assert result.lay_summary.still_unclear == ["利润"]
    # 故事以口述总结为素材
    assert "口述总结" in model.story_prompt
    assert "收入涨了但还是亏，我大概懂了" in model.story_prompt
    # 事件含每轮对话与总结，usage 多轮累加
    rounds = [e["round"] for e in events
              if e["type"] == "stage_done" and e["stage"] == "dialogue_lay"]
    assert rounds == [1, 2, 3, 4, 5]
    assert any(e["stage"] == "lay_summary" for e in events)
    assert result.verification.passed
    assert result.story.missing_sections() == []


def test_storyteller_audience_is_grade_seven():
    assert "小学六年级" in STORYTELLER.system_prompt
    assert "初一" in STORYTELLER.system_prompt
    assert "每层一段" in STORYTELLER.system_prompt
