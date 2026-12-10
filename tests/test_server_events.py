"""事件流测试：新管线阶段顺序 + token 流（mock，不依赖网络与 key）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.data import Evidence
from finance_agent.index import PageIndex
from finance_agent.pipeline import FinanceStoryPipeline
from finance_agent.runner import DirectRunner

THREAD = {"line": "收入 3.79 亿元却亏 9044.85 万元，旧账在还债",
          "numbers": [
              {"label": "收入", "value": "3.79亿元",
               "citation": {"doc_name": "003032_2025_annual", "page_num": 71}},
              {"label": "亏损", "value": "9044.85万元",
               "citation": {"doc_name": "003032_2025_annual", "page_num": 71}}],
          "why": "最反常"}
STORY = "收入 3.79 亿元，却亏了 9044.85 万元？核心就一条：赚的钱在填旧账。接下来只看亏损收不收窄。"


class MockModel:
    def chat(self, system, user):
        if "找线分析师" in system and "你是挑战者" not in system:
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
        return "懂了。赚的钱，填旧账。"


def test_pipeline_emits_stage_events():
    pages = [Evidence(doc_name="003032_2025_annual", page_num=71,
                      text="营业总收入 379,371,427.41 归母净亏损 -90,448,463.80",
                      full_page_text="营业总收入 379,371,427.41")]
    events = []
    result = FinanceStoryPipeline(PageIndex(pages), DirectRunner(MockModel())).run(
        "为什么亏损", on_event=events.append)
    stages = [(e["type"], e["stage"]) for e in events if e["type"] != "token"]
    assert stages == [
        ("stage_start", "retrieve"), ("stage_done", "retrieve"),
        ("stage_start", "thread_finder"), ("stage_done", "thread_finder"),
        ("stage_start", "challenger"), ("stage_done", "challenger"),
        ("stage_start", "writer"), ("stage_done", "writer"),
        ("stage_start", "lay"), ("stage_done", "lay"),
        ("stage_start", "writer_judge"), ("stage_done", "writer_judge"),
    ]
    assert any(e["type"] == "token" and e["stage"] == "writer" for e in events)
    assert any(e["type"] == "token" and e["stage"] == "lay" for e in events)
    assert result.story.markdown == STORY
    assert result.thread_stop_reason == "accepted"
    assert result.writer_stop_reason == "understood"
