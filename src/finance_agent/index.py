"""LlamaIndex 索引与检索。

第一块用 BM25 检索（无需 embedding 模型与额外 key），
语料块 = 证据页全文，元数据带 doc_name / page_num 供引用。
第三块再加向量检索 + rerank 做混合检索。
"""
from __future__ import annotations

from dataclasses import dataclass

from .data import Evidence


@dataclass
class RetrievedChunk:
    doc_name: str
    page_num: int
    text: str
    score: float


class PageIndex:
    def __init__(self, pages: list[Evidence]) -> None:
        from llama_index.core import Document
        from llama_index.core.node_parser import TokenTextSplitter
        from llama_index.retrievers.bm25 import BM25Retriever

        docs = [
            Document(
                text=p.full_page_text or p.text,
                metadata={"doc_name": p.doc_name, "page_num": p.page_num},
            )
            for p in pages
        ]
        # TokenTextSplitter 而非 SentenceSplitter：财报页以表格为主，
        # 且不依赖 NLTK 语料下载，离线可跑
        splitter = TokenTextSplitter(chunk_size=1024, chunk_overlap=128)
        nodes = splitter.get_nodes_from_documents(docs)
        self._retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=5)
        self.node_count = len(nodes)
        self.page_count = len(pages)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        # bm25s 要求 k <= 语料节点数，小语料时自动收紧
        self._retriever.similarity_top_k = min(top_k, self.node_count)
        results = self._retriever.retrieve(query)
        return [
            RetrievedChunk(
                doc_name=r.node.metadata.get("doc_name", ""),
                page_num=int(r.node.metadata.get("page_num", 0)),
                text=r.node.get_content(),
                score=float(r.score or 0.0),
            )
            for r in results
        ]
