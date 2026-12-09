"""FinanceBench 公开样本解析。

样本文件 financebench_merged.jsonl，每行一题，关键字段：
financebench_id / company / doc_name / question / answer /
evidence: [{evidence_text, evidence_page_num, evidence_text_full_page, doc_name}]
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Evidence:
    doc_name: str
    page_num: int
    text: str
    full_page_text: str = ""


@dataclass
class Question:
    financebench_id: str
    company: str
    doc_name: str
    question: str
    answer: str
    evidence: list[Evidence] = field(default_factory=list)
    question_type: str = ""
    question_reasoning: str = ""

    @property
    def gold_pages(self) -> set[tuple[str, int]]:
        """金标证据页集合 {(doc_name, page_num)}，用于引用命中评估。"""
        return {(e.doc_name, e.page_num) for e in self.evidence}


def parse_row(row: dict) -> Question:
    evidence = [
        Evidence(
            doc_name=e.get("doc_name") or row.get("doc_name", ""),
            page_num=int(e["evidence_page_num"]),
            text=e.get("evidence_text", ""),
            full_page_text=e.get("evidence_text_full_page", ""),
        )
        for e in row.get("evidence", [])
    ]
    return Question(
        financebench_id=row["financebench_id"],
        company=row.get("company", ""),
        doc_name=row.get("doc_name", ""),
        question=row["question"],
        answer=str(row["answer"]),
        evidence=evidence,
        question_type=row.get("question_type") or "",
        question_reasoning=row.get("question_reasoning") or "",
    )


def load_questions(path: str | Path) -> list[Question]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"数据文件不存在: {path}，先运行 python scripts/download_data.py"
        )
    questions = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(parse_row(json.loads(line)))
    return questions


def corpus_pages(questions: list[Question]) -> list[Evidence]:
    """把全部证据页去重后作为第一块的检索语料。

    注意口径：这是证据页集合，不是完整财报 PDF，检索难度低于真实场景。
    全量 PDF 接入在路线图第三块。
    """
    seen: dict[tuple[str, int], Evidence] = {}
    for q in questions:
        for e in q.evidence:
            seen.setdefault((e.doc_name, e.page_num), e)
    return list(seen.values())
