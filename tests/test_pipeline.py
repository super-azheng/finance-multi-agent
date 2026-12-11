"""新管线测试：找线↔挑战者、爆款写手↔小白，脚本化 mock，不依赖网络与 key。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.comprehension import evaluate_comprehension, make_quiz
from finance_agent.data import Evidence
from finance_agent.index import PageIndex
from finance_agent.pipeline import FinanceStoryPipeline
from finance_agent.runner import CrewAIRunner, DirectRunner
from finance_agent.schemas import ProfessionalBrief, Story, UserProfile
from finance_agent.verify import verify_story

BRIEF = {
    "summary": "AMD 2022 年营收增长",
    "points": [
        {"category": "key_number", "claim": "AMD 2022 年营收 236 亿美元",
         "value": "$23.6 billion",
         "citation": {"doc_name": "AMD_2022_10K", "page_num": 12}},
        {"category": "yoy_change", "claim": "毛利率 45%", "value": "45%",
         "citation": {"doc_name": "AMD_2022_10K", "page_num": 12}},
    ],
}

CANDIDATES = {
    "response": "",
    "candidates": [
        {"line": "卖得多，赚得也厚：营收 23.6 billion，毛利率 45%",
         "cause": "产品有竞争力，客人愿意多掏钱，成本没吃掉利润",
         "numbers": [
             {"label": "营收", "value": "23.6 billion",
              "citation": {"doc_name": "AMD_2022_10K", "page_num": 12}},
             {"label": "毛利率", "value": "45%",
              "citation": {"doc_name": "AMD_2022_10K", "page_num": 12}}],
         "why": "增长和赚钱本事都在",
         "implication": "增长有质量，不是靠降价换销量",
         "watch_signal": "毛利率会不会变薄"},
        {"line": "只是卖得多而已",
         "numbers": [{"label": "营收", "value": "23.6 billion",
                      "citation": {"doc_name": "AMD_2022_10K", "page_num": 12}}],
         "why": "规模"},
    ],
}

FINAL_THREAD = CANDIDATES["candidates"][0]
GOOD_STORY = ("卖了 23.6 billion 的东西，还越卖越赚？这家公司今年最值得看的，"
              "不是卖得多，而是卖得厚。说白了，每卖 100 块的东西，光毛利就能留下 45 块，"
              "这说明它卖的不是便宜货，客人愿意为它的东西多掏钱，成本也没有把利润吃掉。"
              "为什么这条最重要？因为光卖得多不算本事，降价也能卖多；卖得多还卖得厚，"
              "才说明产品本身有竞争力，赚的钱不是靠一时运气。对公司来说，这意味着后面"
              "只要守住这个赚钱的本事，增长就是有质量的；要是哪天毛利变薄了，哪怕卖得"
              "再多，也可能是在拿利润换销量。接下来就看一个信号：毛赚的钱会不会变少——"
              "不变少，这条线就还成立；变少了，就要重新想想它到底靠什么赚钱。"
              "把这件事再往深里想一层，卖得厚背后其实是两件事同时成立：一是客人认这个牌子和产品，"
              "愿意付更高的价钱；二是公司自己把成本管得住，没有为了抢生意把利润让出去。"
              "这两件事缺了任何一件，毛利都会被挤薄，故事就讲不下去了。反过来，只要这两件事还在，"
              "公司就有底气把赚到的钱再投回产品和研发，形成一个越卖越强、越强越卖得厚的循环。"
              "当然，风险也不是没有：对手降价、原材料涨价、客人换口味，任何一样都可能让这条线松动，"
              "所以看这家公司，不能只盯着卖了多少，更要盯着每一笔买卖到底留下了多少。"
              "说到底，销量是面子，毛利是里子；面子可以靠降价撑起来，里子却只能靠真本事。"
              "这就是为什么这条主线值得放在最前面讲：它一句话就说清了这家公司靠什么赚钱、"
              "再打个比方，两家店卖同样的东西，一家靠打折招揽客人，忙得脚不沾地却赚不到几个钱；"
              "另一家东西贵一点，客人还是排队来买，老板不用拼命降价也能把钱赚到手。"
              "前者是拿力气换流水，后者是拿本事换利润，时间一长，谁活得更滋润一眼就能看出来。"
              "放到这家公司身上也是一样：它今年最值得看的不是规模又大了多少，而是这份卖得厚的能力还在不在。"
              "只要这份能力还在，增长就是健康的，赚到的钱也能反过来滋养下一轮增长；"
              "要是这份能力开始松动，哪怕表面数字还好看，底下的根基其实已经在慢慢变虚了。"
              "这个赚钱的本事稳不稳、以及接下来该盯着哪里看。")
BAD_STORY = GOOD_STORY.replace("23.6", "99.9")


class ScriptedModel:
    """挑战者第一轮攻击、第二轮认可；小白第一轮听不懂、第二轮懂了。"""

    def __init__(self):
        self.challenger_calls = 0
        self.lay_calls = 0
        self.writer_prompts = []

    def chat(self, system: str, user: str) -> str:
        if "找线分析师" in system and "你是挑战者" not in system:
            if "联网搜索工具" in user:
                return json.dumps({"queries": []})
            return json.dumps(CANDIDATES, ensure_ascii=False)
        if "挑战者" in system:
            self.challenger_calls += 1
            if self.challenger_calls == 1:
                return json.dumps({
                    "attacks": ["第2条太表面，删掉故事照样成立"],
                    "accepted": False,
                    "verdict": "第1条有戏，再确认毛利率撑得住",
                    "final_thread": None}, ensure_ascii=False)
            return json.dumps({
                "attacks": [], "accepted": True,
                "verdict": "第1条四关全过，就是它",
                "final_thread": FINAL_THREAD}, ensure_ascii=False)
        if "爆款写手" in system:
            self.writer_prompts.append(user)
            if "understood_ratio" in user:
                if self.lay_calls <= 1:
                    return json.dumps({
                        "understood_ratio": 0.3,
                        "judgement": "小白只听懂卖得多，毛赚没懂",
                        "done": False, "rewrite": GOOD_STORY},
                        ensure_ascii=False)
                return json.dumps({
                    "understood_ratio": 0.8,
                    "judgement": "复述对了核心，懂得七七八八",
                    "done": True, "rewrite": ""}, ensure_ascii=False)
            return "AMD 营收 23.6 billion，毛利率 45%，表现不错。"
        if "智商特别低" in system:
            self.lay_calls += 1
            return "听不懂。毛赚是啥？" if self.lay_calls == 1 else \
                "懂了。他卖得多。卖一百，赚四十五。"
        if "非专业" in system or "散户" in system:
            question = user.rsplit("问题：", 1)[-1]
            return "23.6" if "营收" in question else "45%"
        raise AssertionError(f"未预期的 system prompt: {system[:50]}")


def make_index() -> PageIndex:
    return PageIndex([Evidence(
        doc_name="AMD_2022_10K", page_num=12,
        text="Revenue 23.6 billion, gross margin 45%",
        full_page_text="AMD revenue for fiscal 2022 was $23.6 billion. "
                       "Gross margin was 45 percent.") ])


def test_pipeline_two_dialogue_loops(tmp_path):
    model = ScriptedModel()
    pipeline = FinanceStoryPipeline(make_index(), DirectRunner(model), UserProfile())
    result = pipeline.run("AMD 2022 年营收为什么增长？", artifacts_dir=tmp_path)
    assert len(result.thread_rounds) == 2
    assert result.thread_rounds[0].attacks
    assert result.thread_stop_reason == "accepted"
    assert result.final_thread is not None
    assert "毛利率" in result.final_thread.line
    # 主线挖深字段齐全：因果链/意味着什么/看什么信号
    assert result.final_thread.cause
    assert result.final_thread.implication
    assert result.final_thread.watch_signal
    assert len(result.writer_rounds) == 2
    assert result.writer_stop_reason == "understood"
    assert result.writer_rounds[-1].understood_ratio == 0.8
    assert result.story.markdown == GOOD_STORY
    assert 800 <= len(result.story.markdown) <= 1000
    # 写手上下文只有主线数字，没有证据原文
    assert "fiscal 2022" not in model.writer_prompts[0]
    assert (tmp_path / "pipeline.json").exists()
    assert (tmp_path / "story.md").exists()


def test_verify_tool_still_available():
    brief = ProfessionalBrief.model_validate(BRIEF)
    chunks = make_index().retrieve("AMD revenue")
    assert verify_story(Story(markdown=GOOD_STORY), brief, chunks).passed
    bad = verify_story(Story(markdown=BAD_STORY), brief, chunks)
    assert not bad.passed and any("99.9" in m for m in bad.mismatches)


def test_comprehension_quiz_scoring():
    brief = ProfessionalBrief.model_validate(BRIEF)
    assert len(make_quiz(brief)) == 2
    score = evaluate_comprehension(
        DirectRunner(ScriptedModel()), UserProfile(), brief,
        Story(markdown=GOOD_STORY))
    assert score.total == 2 and score.correct == 2 and score.rate == 1.0


def test_crewai_runner_executes_role():
    pipeline = FinanceStoryPipeline(
        make_index(), CrewAIRunner(ScriptedModel()), UserProfile())
    result = pipeline.run("AMD 2022 年营收为什么增长？")
    assert result.story.markdown == GOOD_STORY
