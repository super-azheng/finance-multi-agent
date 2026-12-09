"""评估计分：数值容差比对 + 文本归一化 + 引用页码命中。

计分口径（写死在这里，改口径要改这里并在 README 说明）：
- 金标答案能抽出数字时，按数值题计分：从模型答案抽全部数字，
  任一数字与金标相对误差 <= 1%（或绝对误差 <= 0.01）即算对。
  百分比金标（如 "12.5%"）同时接受 12.5 与 0.125 两种写法。
- 金标抽不出数字时，按文本题计分：归一化（小写、去标点/空白）后
  金标是模型答案子串，或模型答案是金标子串（长度比 >= 0.5）算对。
- 引用命中：模型引用的 (doc_name, page) 与金标证据页有交集。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")


def extract_numbers(text: str) -> list[float]:
    nums = []
    for m in _NUMBER_RE.findall(text or ""):
        try:
            nums.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return nums


def _close(a: float, b: float, rel_tol: float = 0.01, abs_tol: float = 0.01) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * abs(b))


def numeric_match(prediction: str, gold: str) -> bool | None:
    """数值比对。金标无数字时返回 None，表示应走文本比对。"""
    gold_nums = extract_numbers(gold)
    if not gold_nums:
        return None
    target = gold_nums[0]
    candidates = extract_numbers(prediction)
    if "%" in gold:
        candidates = candidates + [c * 100 for c in candidates]
    return any(_close(c, target) for c in candidates)


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", (text or "").lower())


def text_match(prediction: str, gold: str) -> bool:
    p, g = _normalize(prediction), _normalize(gold)
    if not g:
        return False
    if g in p:
        return True
    return bool(p) and p in g and len(p) >= 0.5 * len(g)


def answer_correct(prediction: str, gold: str) -> bool:
    result = numeric_match(prediction, gold)
    if result is not None:
        return result
    return text_match(prediction, gold)


def citation_hit(
    cited: list[tuple[str, int]], gold_pages: set[tuple[str, int]]
) -> bool:
    return bool(set(cited) & gold_pages)


@dataclass
class ScoreSummary:
    total: int
    correct: int
    citation_hits: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def citation_rate(self) -> float:
        return self.citation_hits / self.total if self.total else 0.0

    def __str__(self) -> str:
        return (
            f"答对 {self.correct}/{self.total} = {self.accuracy:.1%}，"
            f"引用页码命中 {self.citation_hits}/{self.total} = {self.citation_rate:.1%}"
        )


def format_citation(doc_name: str, page_num: int) -> str:
    return f"[{doc_name} p.{page_num}]"


_CITATION_RE = re.compile(r"\[([^\[\]]+?)\s+p\.(\d+)\]")


def parse_citations(text: str) -> list[tuple[str, int]]:
    return [(m.group(1).strip(), int(m.group(2))) for m in _CITATION_RE.finditer(text or "")]
