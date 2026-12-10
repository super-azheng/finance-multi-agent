"""五步流水线测试：脚本化 mock 模型，不依赖网络与 key。"""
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
        {
            "category": "key_number",
            "claim": "AMD 2022 年营收 236 亿美元",
            "value": "$23.6 billion",
            "citation": {"doc_name": "AMD_2022_10K", "page_num": 12},
        },
        {
            "category": "yoy_change",
            "claim": "毛利率 45%",
            "value": "45%",
            "citation": {"doc_name": "AMD_2022_10K", "page_num": 12},
        },
    ],
}

QUESTIONS = {
    "understanding": "我理解是 AMD 卖东西赚了更多钱，但毛利率是啥我不懂。",
    "understood_core": False,
    "questions": [
        {"category": "term", "question": "毛利率是什么意思？", "related_claim": "毛利率 45%"},
        {"category": "so_what", "question": "营收增长对散户意味着什么？", "related_claim": ""},
    ]
}

ANSWERS = {
    "verdict": "partially_correct",
    "objections": ["营收增长不等于利润增长，还要看毛利率"],
    "core_points_covered": True,
    "missing_core_points": [],
    "answers": [
        {"answer": "毛利率 45% 就是卖 100 块东西毛赚 45 块 [AMD_2022_10K p.12]。",
         "citations": [{"doc_name": "AMD_2022_10K", "page_num": 12}]},
        {"answer": "营收 23.6 billion 说明生意在变大 [AMD_2022_10K p.12]。",
         "citations": [{"doc_name": "AMD_2022_10K", "page_num": 12}]},
    ]
}

GOOD_STORY = "AMD 今年卖了 23.6 billion 的东西，生意在变大。核心就一条：卖 100 块能毛赚 45 块，赚钱的本事还在。接下来只看毛赚的钱会不会变少——不变少，增长就是真的。"

BAD_STORY = GOOD_STORY.replace("23.6", "99.9")


class ScriptedModel:
    """按 system prompt 分发脚本化输出；故事第一次给错数字，验证打回。"""

    def __init__(self, bad_first_story: bool = True):
        self.bad_first_story = bad_first_story
        self.story_calls = 0
        self.lay_calls = 0

    def chat(self, system: str, user: str) -> str:
        if "专业财报分析师" in system:
            if "复述的理解" in user:
                return json.dumps(ANSWERS, ensure_ascii=False)
            return json.dumps(BRIEF, ensure_ascii=False)
        if "财经专栏作者" in system:
            self.story_calls += 1
            if self.bad_first_story and self.story_calls == 1:
                return BAD_STORY
            return GOOD_STORY
        if "非专业" in system or "散户" in system:
            if "只根据下面这篇故事" in user:
                question = user.rsplit("问题：", 1)[-1]
                return "23.6" if "营收" in question else "45%"
            if "口述总结" in user:
                return json.dumps({
                    "summary": "AMD 卖了 23.6 billion 的东西，毛利率 45%。",
                    "understood_points": ["营收", "毛利率"],
                    "still_unclear": []}, ensure_ascii=False)
            self.lay_calls += 1
            return json.dumps(QUESTIONS, ensure_ascii=False)
        raise AssertionError(f"未预期的 system prompt: {system[:50]}")


def make_index() -> PageIndex:
    return PageIndex([
        Evidence(
            doc_name="AMD_2022_10K", page_num=12,
            text="Revenue 23.6 billion, gross margin 45%",
            full_page_text="AMD revenue for fiscal 2022 was $23.6 billion. "
                           "Gross margin was 45 percent.",
        )
    ])


def test_pipeline_full_flow_with_rewrite(tmp_path):
    model = ScriptedModel(bad_first_story=True)
    pipeline = FinanceStoryPipeline(make_index(), DirectRunner(model), UserProfile())
    result = pipeline.run("AMD 2022 年营收为什么增长？", artifacts_dir=tmp_path)
    assert len(result.brief.points) == 2
    assert len(result.qa_rounds) == 1
    assert len(result.dialogue) == 1
    assert result.dialogue[0].verdict == "partially_correct"
    assert result.dialogue[0].objections
    assert result.dialogue_stop_reason == "understood"
    assert result.lay_summary is not None and "23.6" in result.lay_summary.summary
    assert [qa.question.category.value for qa in result.qa_rounds[0]] == ["term", "so_what"]
    assert result.rewrite_count == 1  # 错数字被核查打回一次
    assert result.verification.passed
    assert result.story.missing_sections() == []
    assert (tmp_path / "pipeline.json").exists()
    assert (tmp_path / "story.md").exists()


def test_verify_catches_wrong_number_and_form_violations():
    brief = ProfessionalBrief.model_validate(BRIEF)
    chunks = make_index().retrieve("AMD revenue")
    assert verify_story(Story(markdown=GOOD_STORY), brief, chunks).passed
    bad = verify_story(Story(markdown=BAD_STORY), brief, chunks)
    assert not bad.passed and any("99.9" in m for m in bad.mismatches)
    headed = verify_story(Story(markdown="## 结论\n营收 23.6"), brief, chunks)
    assert not headed.passed and any("标题" in m for m in headed.mismatches)
    long = verify_story(Story(markdown="营收 23.6。" + "很长" * 100), brief, chunks)
    assert not long.passed and any("150" in m for m in long.mismatches)
    many = verify_story(
        Story(markdown="营收 23.6，毛利率 45%，还有 23.6 和 45%。"), brief, chunks)
    assert not many.passed and any("数字" in m for m in many.mismatches)


def test_comprehension_quiz_scoring():
    brief = ProfessionalBrief.model_validate(BRIEF)
    quiz = make_quiz(brief)
    assert len(quiz) == 2
    model = ScriptedModel()
    score = evaluate_comprehension(
        DirectRunner(model), UserProfile(), brief, Story(markdown=GOOD_STORY)
    )
    assert score.total == 2 and score.correct == 2 and score.rate == 1.0


def test_crewai_runner_executes_role():
    model = ScriptedModel(bad_first_story=False)
    pipeline = FinanceStoryPipeline(make_index(), CrewAIRunner(model), UserProfile())
    result = pipeline.run("AMD 2022 年营收为什么增长？")
    assert result.verification.passed
    assert result.story.missing_sections() == []
