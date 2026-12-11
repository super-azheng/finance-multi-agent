"""两组对话循环边界测试：挑战者永不认可 / 小白永不懂 → 最大轮数终止。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.data import Evidence
from finance_agent.index import PageIndex
from finance_agent.pipeline import FinanceStoryPipeline
from finance_agent.roles import CHALLENGER, SIMPLE_LAY, THREAD_FINDER, VIRAL_WRITER
from finance_agent.runner import DirectRunner

CANDIDATES = {"response": "我坚持。", "candidates": [
    {"line": "收入涨了却还亏，旧账窟窿在变大",
     "numbers": [{"label": "收入", "value": "3.79亿元",
                  "citation": {"doc_name": "003032_2025_annual", "page_num": 71}}],
     "why": "最反常"}]}
STORY = "收入涨到 3.79 亿元，却还亏钱？核心就一条：旧账窟窿在变大。接下来只看窟窿还变不变大。"


def _index():
    return PageIndex([Evidence(
        doc_name="003032_2025_annual", page_num=71,
        text="营业总收入 379,371,427.41",
        full_page_text="营业总收入 379,371,427.41")])


class StubbornModel:
    """挑战者永远不认可、小白永远听不懂：验证两组循环都到上限停。"""

    def chat(self, system, user):
        if "找线分析师" in system and "你是挑战者" not in system:
            return json.dumps(CANDIDATES, ensure_ascii=False)
        if "挑战者" in system:
            return json.dumps({"attacks": ["还不够核心"], "accepted": False,
                               "verdict": "再找", "final_thread": None},
                              ensure_ascii=False)
        if "爆款写手" in system:
            if "understood_ratio" in user:
                return json.dumps({"understood_ratio": 0.2,
                                   "judgement": "没懂", "done": False,
                                   "rewrite": STORY}, ensure_ascii=False)
            return STORY
        return "听不懂。"


def test_both_loops_stop_at_max_rounds():
    events = []
    result = FinanceStoryPipeline(_index(), DirectRunner(StubbornModel())).run(
        "为什么亏损", on_event=events.append)
    assert len(result.thread_rounds) == 5
    assert result.thread_stop_reason == "max_rounds"
    assert result.final_thread is not None  # 兜底用最后一轮候选
    assert len(result.writer_rounds) == 5
    assert result.writer_stop_reason == "max_rounds"
    assert result.story.markdown == STORY
    finder_rounds = [e["round"] for e in events
                     if e["type"] == "stage_done" and e["stage"] == "thread_finder"]
    assert finder_rounds == [1, 2, 3, 4, 5]
    lay_rounds = [e["round"] for e in events
                  if e["type"] == "stage_done" and e["stage"] == "lay"]
    assert lay_rounds == [1, 2, 3, 4, 5]


def test_writer_and_lay_personas():
    assert "钩子" in VIRAL_WRITER.system_prompt
    assert "800-1000字" in VIRAL_WRITER.system_prompt
    assert "最多10个数字" in VIRAL_WRITER.system_prompt
    assert "因果链" in VIRAL_WRITER.system_prompt
    # 小白理解能力保持不变
    assert "刚会说话" in SIMPLE_LAY.system_prompt
    assert "智商特别低" in SIMPLE_LAY.system_prompt


def test_finder_and_challenger_dig_deep():
    # 找线要挖完整因果链，挑战者只停留在表面不认可、逼挖深
    assert "因果链" in THREAD_FINDER.system_prompt
    assert "证据链" in THREAD_FINDER.system_prompt
    assert "表面现象" in CHALLENGER.system_prompt
    assert "挖深" in CHALLENGER.system_prompt
