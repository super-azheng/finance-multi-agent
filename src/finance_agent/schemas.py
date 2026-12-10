"""多 Agent 流水线的结构化中间产物。

每一步的输出都落成 pydantic 模型并可序列化为 JSON：
调试时能看清是哪一步出了问题，评估时能对中间产物单独计分，
而不是只看最终故事对不对。
"""
from __future__ import annotations

import json
import re
from enum import Enum

from pydantic import BaseModel, Field


class Citation(BaseModel):
    doc_name: str
    page_num: int

    def format(self) -> str:
        return f"[{self.doc_name} p.{self.page_num}]"


class KeyPoint(BaseModel):
    """专业 Agent 的一条要点：结论 + 数字 + 出处，三者缺一不可。"""

    category: str = Field(description="key_number / yoy_change / management / risk")
    claim: str
    value: str = ""  # 关键数字原文，如 "$23.6 billion" / "12.5%"
    citation: Citation


class ProfessionalBrief(BaseModel):
    summary: str
    points: list[KeyPoint]


class QuestionCategory(str, Enum):
    TERM = "term"  # 术语不懂
    NUMBER_RELATION = "number_relation"  # 数字之间关系不懂
    SO_WHAT = "so_what"  # 对我意味着什么


class LayQuestion(BaseModel):
    category: QuestionCategory
    question: str
    related_claim: str = ""  # 针对哪条要点提问


class AnsweredQuestion(BaseModel):
    question: LayQuestion
    answer: str
    citations: list[Citation] = []


class DialogueRound(BaseModel):
    """一轮非专业↔专业对话：理解+提问 → 异议/判定+回答。"""

    round: int
    understanding: str = ""  # 非专业用自己的话复述的理解
    questions: list[LayQuestion] = []
    verdict: str = ""  # correct | partially_correct | wrong（专业对理解的判定）
    objections: list[str] = []  # 专业提出的异议/纠正
    answers: list[AnsweredQuestion] = []
    core_points_covered: bool = False  # 专业判定核心要点已搞清
    missing_core_points: list[str] = []


class LaySummary(BaseModel):
    """非专业对话结束后的口述总结，故事 Agent 的主要素材。"""

    summary: str
    understood_points: list[str] = []
    still_unclear: list[str] = []


# 最终回复硬约束（az 定）：一条核心主线讲透，短到普通人愿意看完。
STORY_MAX_CHARS = 150
STORY_MAX_NUMBERS = 3


class Story(BaseModel):
    markdown: str

    def missing_sections(self) -> list[str]:
        # 旧分层结构已废弃，保留方法兼容既有调用方。
        return []


class VerificationResult(BaseModel):
    passed: bool
    mismatches: list[str] = []  # 故事中找不到证据支撑的数字
    checked_numbers: list[str] = []


class UserProfile(BaseModel):
    """用户知识画像：注入非专业 Agent 的 prompt，让提问贴合真实用户。"""

    persona: str = (
        "刚接受完九年义务教育、成绩不太好的高一学生，"
        "很多概念不熟，脑子一根筋，智力背景差、智力也一般"
    )
    known: list[str] = []
    unknown: list[str] = ["会计术语", "财报结构", "百分比背后的基数", "利润和现金的区别"]


class ThreadNumber(BaseModel):
    """支撑主线的一个数字：标签 + 人性化数值 + 出处（写手只能用这些）。"""

    label: str = ""
    value: str
    citation: Citation | None = None


class CandidateThread(BaseModel):
    """一条候选主线：一句话 + 最多 3 个支撑数字 + 为什么最核心。"""

    line: str
    numbers: list[ThreadNumber] = []
    why: str = ""


class ThreadRound(BaseModel):
    """找线↔挑战者一轮：候选主线 → 逐条攻击 → 是否认可只剩一条。"""

    round: int
    candidates: list[CandidateThread] = []
    finder_response: str = ""  # 找线对上一轮攻击的回应/修正说明
    attacks: list[str] = []
    accepted: bool = False
    verdict: str = ""


class WriterRound(BaseModel):
    """爆款写手↔小白一轮：稿子 → 小白反应 → 写手判断懂了几成。"""

    round: int
    draft: str
    lay_reaction: str = ""
    writer_judgement: str = ""
    understood_ratio: float = 0.0  # 写手估计小白懂了几成（0~1）


class PipelineResult(BaseModel):
    question: str
    # 新管线产物
    final_thread: CandidateThread | None = None
    thread_rounds: list[ThreadRound] = []
    thread_stop_reason: str = ""  # accepted | max_rounds
    writer_rounds: list[WriterRound] = []
    writer_stop_reason: str = ""  # understood | max_rounds
    story: Story
    usage: dict = {}  # 每阶段 token + total，见 pipeline
    # 旧六阶段兼容字段（新管线不再产出，历史数据可读）
    brief: ProfessionalBrief | None = None
    qa_rounds: list[list[AnsweredQuestion]] = []
    dialogue: list[DialogueRound] = []
    lay_summary: LaySummary | None = None
    dialogue_stop_reason: str = ""
    verification: VerificationResult | None = None
    rewrite_count: int = 0


def extract_json(text: str) -> dict:
    """从模型输出里抽 JSON：容忍 ```json 代码块和前后废话。"""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fence.group(1) if fence else text
    if not candidate.startswith("{"):
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"模型输出中找不到 JSON: {text[:200]}")
        candidate = candidate[start : end + 1]
    return json.loads(candidate)
