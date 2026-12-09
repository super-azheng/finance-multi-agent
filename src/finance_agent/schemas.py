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


# 讲故事 Agent 的固定结构：标题写死，完整性可自动校验
STORY_SECTIONS = ["一句话结论", "发生了什么", "为什么重要", "风险", "下季度关注点"]


class Story(BaseModel):
    markdown: str

    def missing_sections(self) -> list[str]:
        return [s for s in STORY_SECTIONS if s not in self.markdown]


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


class PipelineResult(BaseModel):
    question: str
    brief: ProfessionalBrief
    qa_rounds: list[list[AnsweredQuestion]]
    story: Story
    verification: VerificationResult
    rewrite_count: int = 0
    usage: dict = {}  # 每阶段 token + total，见 pipeline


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
