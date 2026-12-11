"""核查：故事里的关键数字必须能在证据里找到。

工具校验优先于再找一个 Agent 复核：数字比对是确定性的，
模型复核反而可能把对的改错。规则：
- 抽故事中全部数字（排除页码引用里的数字和年份）；
- 每个数字要在证据数字集合（要点 value + 证据片段原文）里
  找到容差内匹配（相对误差 1%，百分比接受 12.5 与 0.125）；
- 找不到即记为 mismatch，打回讲故事 Agent 重写。
"""
from __future__ import annotations

import re

from .evaluate import extract_numbers
from .index import RetrievedChunk
from .schemas import (STORY_MAX_CHARS, STORY_MAX_NUMBERS, STORY_MIN_CHARS,
                      ProfessionalBrief, Story, VerificationResult)

_CITATION_SPAN_RE = re.compile(r"\[[^\[\]]+?\s+p\.\d+\]")


# 讲解性数字豁免：100 是百分比讲解基数（「卖 100 块毛赚 45 块」），
# 不是财报数字；年份同理。豁免清单保持最小，避免放过真错误。
_EXEMPT = {100.0}


def _story_numbers(markdown: str) -> list[float]:
    # 先去掉引用 [DOC p.59]，页码不是财报数字
    text = _CITATION_SPAN_RE.sub(" ", markdown)
    return [
        n for n in extract_numbers(text)
        if n not in _EXEMPT and not (1990 <= n <= 2100 and n == int(n))
    ]


def _evidence_numbers(brief: ProfessionalBrief, chunks: list[RetrievedChunk]) -> list[float]:
    nums: list[float] = []
    for point in brief.points:
        nums += extract_numbers(point.value)
        nums += extract_numbers(point.claim)
    for chunk in chunks:
        nums += extract_numbers(chunk.text)
    # 百分比双写法 + 金额人性化换算（万元/亿元/万亿元，两位小数在 1% 容差内）
    scaled: list[float] = []
    for n in nums:
        scaled += [n / 100, n * 100, n / 1e4, n / 1e8, n / 1e12,
                   abs(n), abs(n) / 1e4, abs(n) / 1e8, abs(n) / 1e12]
    return nums + scaled


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.01, 0.01 * abs(b))


def verify_story(
    story: Story, brief: ProfessionalBrief, chunks: list[RetrievedChunk]
) -> VerificationResult:
    evidence = _evidence_numbers(brief, chunks)
    checked, mismatches = [], []
    for num in _story_numbers(story.markdown):
        checked.append(str(num))
        if not any(_close(num, e) for e in evidence):
            mismatches.append(f"数字 {num:g} 在证据中找不到出处")
    # 形式硬约束：一条主线挖深讲透、约800-1000字、无标题无列表（引用不计字数）
    text = _CITATION_SPAN_RE.sub("", story.markdown).strip()
    if len(text) < STORY_MIN_CHARS:
        mismatches.append(f"全文 {len(text)} 字，少于 {STORY_MIN_CHARS} 字下限，内容不够，把主线因果链讲透")
    if len(text) > STORY_MAX_CHARS:
        mismatches.append(f"全文 {len(text)} 字，超过 {STORY_MAX_CHARS} 字上限，只留一条主线")
    if len(checked) > STORY_MAX_NUMBERS:
        mismatches.append(f"用了 {len(checked)} 个数字，超过 {STORY_MAX_NUMBERS} 个上限，只留主线上的数字")
    if re.search(r"(?m)^\s*(#{1,6}\s|[-*+]\s|\d+[.、]\s)", text):
        mismatches.append("不要标题和列表，沿主线讲完")
    return VerificationResult(
        passed=not mismatches, mismatches=mismatches, checked_numbers=checked
    )
