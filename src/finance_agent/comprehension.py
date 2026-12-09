"""理解度评估：故事讲清楚没有，用答题量化。

题目由专业要点确定性生成（每条带数字的要点一道题，
金标就是要点里的数字），非专业 Agent 只能看最终故事答题。
答对率即理解度；与 FinanceBench 找数准确率构成双层评估：
第一层测专业 Agent 找数对不对，第二层测故事讲没讲懂。
"""
from __future__ import annotations

from dataclasses import dataclass

from .evaluate import answer_correct
from .roles import lay_role
from .runner import RoleRunner
from .schemas import ProfessionalBrief, Story, UserProfile


@dataclass
class QuizItem:
    question: str
    gold: str


@dataclass
class ComprehensionScore:
    total: int
    correct: int
    details: list[dict]

    @property
    def rate(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def __str__(self) -> str:
        return f"理解度 {self.correct}/{self.total} = {self.rate:.1%}"


def make_quiz(brief: ProfessionalBrief, max_items: int = 5) -> list[QuizItem]:
    items = []
    for point in brief.points:
        if point.value:
            items.append(
                QuizItem(
                    question=f"根据故事，{point.claim}，其中关键数字是多少？",
                    gold=point.value,
                )
            )
        if len(items) >= max_items:
            break
    return items


def evaluate_comprehension(
    runner: RoleRunner,
    profile: UserProfile,
    brief: ProfessionalBrief,
    story: Story,
) -> ComprehensionScore:
    quiz = make_quiz(brief)
    details, correct = [], 0
    for item in quiz:
        answer = runner.run(
            lay_role(profile),
            f"只根据下面这篇故事回答问题，不要用故事之外的知识。\n\n"
            f"故事：\n{story.markdown}\n\n问题：{item.question}\n只回答数字本身。",
        )
        ok = answer_correct(answer, item.gold)
        correct += int(ok)
        details.append(
            {"question": item.question, "gold": item.gold,
             "answer": answer, "correct": ok}
        )
    return ComprehensionScore(total=len(quiz), correct=correct, details=details)
