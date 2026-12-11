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
          "cause": "以前的应收款和资产不值账面价，一次认亏填旧窟窿",
          "why": "最反常",
          "implication": "生意在变大，但扭亏取决于旧窟窿",
          "watch_signal": "减值还会不会继续扩大"}
STORY = ("收入涨到 3.79 亿元，却还是亏了 9044.85 万元？这家公司今年最核心的一条线，"
         "不是生意没做大，而是旧账在还债。学生多了，课卖得多了，钱看着是进来了；"
         "可以前赊出去的账、以前买贵了的资产，现在发现不值当初那个价，只能一次认亏。"
         "说白了，就像小店客人多了一半，却发现以前记在本子上的欠条收不回来，"
         "今年赚的钱先拿去填这个旧窟窿，填完还不够，所以账面上还是亏的。"
         "这对公司意味着什么？生意本身在变大，但能不能真正赚钱，要看旧窟窿还会不会"
         "继续变大。接下来就看一个信号：这种认亏还会不会再来——不再来，扭亏就有戏；"
         "还来，收入涨再多也白搭。"
         "把这件事再说透一点：收入变大说明课还在卖、学生还愿意来，这是生意的基本盘，没有塌。"
         "真正拖后腿的是以前留下的旧账：赊出去收不回来的钱、账面上记着却已经不值那个价的资产，"
         "这些窟窿以前藏在账本里，今年被一次翻出来认掉，所以利润被直接打成了负数。"
         "这就像小店今年客人明显多了，流水也上去了，可老板年底一盘账，发现前几年记在本子上的欠条"
         "有一大半收不回来，还得把以前高价囤的货按现在的价格重新算一遍，赚的钱先填这些坑，"
         "填完还差一截，账面自然就是亏的。客人多不多和今年亏不亏，在这里是两件不同的事。"
         "所以看这家公司，不能只看收入涨没涨，更要看旧窟窿还剩多少、还会不会继续往外冒。"
         "要是这种认亏只是一次性的，把旧账清干净之后，生意本身变大的势头就能慢慢变成真利润；"
         "要是年年都来这么一回，那就说明窟窿还没填完，收入涨得再好看也只是表面热闹。"
         "说到底，这条线一句话就能讲清：生意在长大，但旧账在还债，还没还完之前，扭亏就还差一口气。"
         "接下来盯的信号也很简单：下一份财报里，这种一次认亏的金额是变小了还是又变大了。"
         "变小，说明旧账在收尾，公司离真正赚钱就近了一步；变大，说明窟窿比想象中深，还得继续填。"
         "在信号明朗之前，对这家公司最准确的说法就是：基本盘还在，包袱还没卸完。"
         "等包袱卸完那天，再看它赚不赚钱，才是真正的答案。")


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
