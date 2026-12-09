"""单 Agent RAG 基线：检索 → 回答 → 引用页码。

这是多 Agent 版本的对照组。评估时同一脚本跑基线与多 Agent，
差值即多角色分工的增益。
"""
from __future__ import annotations

from dataclasses import dataclass

from .evaluate import format_citation, parse_citations
from .index import PageIndex, RetrievedChunk
from .llm import ChatModel

SYSTEM_PROMPT = """You are a financial analyst answering questions about SEC filings.
Answer ONLY from the provided evidence excerpts. If the evidence does not
contain the answer, say "I don't know" instead of guessing.
Show any calculation step by step, then give the final answer.
Cite every number you use with its source in the exact format [DOC_NAME p.PAGE],
copying DOC_NAME and PAGE from the excerpt headers."""

USER_TEMPLATE = """Evidence excerpts:
{excerpts}

Question: {question}"""


@dataclass
class BaselineAnswer:
    answer: str
    citations: list[tuple[str, int]]
    retrieved: list[RetrievedChunk]


class SingleAgentBaseline:
    def __init__(self, index: PageIndex, model: ChatModel, top_k: int = 5) -> None:
        self.index = index
        self.model = model
        self.top_k = top_k

    def answer(self, question: str) -> BaselineAnswer:
        chunks = self.index.retrieve(question, top_k=self.top_k)
        excerpts = "\n\n".join(
            f"{format_citation(c.doc_name, c.page_num)}\n{c.text}" for c in chunks
        )
        answer = self.model.chat(
            SYSTEM_PROMPT, USER_TEMPLATE.format(excerpts=excerpts, question=question)
        )
        return BaselineAnswer(
            answer=answer, citations=parse_citations(answer), retrieved=chunks
        )
