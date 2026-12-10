"""A股财报 PDF 索引：按页提取文本、切块、CJK bigram BM25 检索。

为什么不用现有 PageIndex（LlamaIndex BM25Retriever）：其默认
token_pattern 把无空格的中文整句切成一个 token，中文查询全零分
（已给 LlamaIndex 提 issue #24812）。这里自带字符 bigram 分词的
Okapi BM25，零新依赖，接口与 PageIndex.retrieve 一致，
五步流水线可直接换用。切块保留页码元数据供引用。
"""
from __future__ import annotations

import io
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .index import RetrievedChunk

_CJK = re.compile(r"[一-鿿]")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?")


def tokenize(text: str) -> list[str]:
    """CJK 段切字符 bigram（单字段保留单字），拉丁/数字按词切。"""
    tokens: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if len(buf) == 1:
            tokens.append(buf[0])
        else:
            tokens.extend(buf[i] + buf[i + 1] for i in range(len(buf) - 1))
        buf.clear()

    for ch in text.lower():
        if _CJK.match(ch):
            buf.append(ch)
        else:
            if buf:
                flush()
            # 拉丁词在下方统一抽取，这里只断 CJK 段
    if buf:
        flush()
    tokens.extend(_TOKEN.findall(text.lower()))
    return tokens


MAX_PAGES = 800          # 年报一般 <500 页；防异常 PDF 把内存撑爆
MAX_TOTAL_CHARS = 1_500_000  # 正常年报提取文本约 20-40 万字


def extract_pages(pdf_bytes: bytes) -> list[str]:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []
    total = 0
    for page in reader.pages[:MAX_PAGES]:
        text = page.extract_text() or ""
        total += len(text)
        if total > MAX_TOTAL_CHARS:
            pages.append(text[: MAX_TOTAL_CHARS - (total - len(text))])
            break
        pages.append(text)
    return pages


@dataclass
class Chunk:
    doc_name: str
    page_num: int  # 1-based，与 PDF 页码一致
    text: str


def chunk_pages(
    doc_name: str, pages: list[str], chunk_chars: int = 1200, overlap: int = 150
) -> list[Chunk]:
    """按页切块：块不跨页，页码引用才准确；长页滑窗切分带重叠。"""
    chunks: list[Chunk] = []
    for i, text in enumerate(pages, start=1):
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_chars]
            chunks.append(Chunk(doc_name=doc_name, page_num=i, text=piece))
            if start + chunk_chars >= len(text):
                break
            start += chunk_chars - overlap
    return chunks


class AShareIndex:
    """单份/多份 A股财报的 BM25 索引，retrieve 接口同 PageIndex。"""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.page_count = len({(c.doc_name, c.page_num) for c in chunks})
        self.node_count = len(chunks)
        self._tf = [Counter(tokenize(c.text)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg_len = sum(self._len) / max(len(self._len), 1)
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {
            t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()
        }

    @classmethod
    def from_pdf(cls, doc_name: str, pdf_path: str | Path) -> "AShareIndex":
        pages = extract_pages(Path(pdf_path).read_bytes())
        return cls(chunk_pages(doc_name, pages))

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []
        k1, b = 1.5, 0.75
        scores: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            for t in q_tokens:
                f = tf.get(t, 0)
                if not f:
                    continue
                denom = f + k1 * (1 - b + b * self._len[i] / self._avg_len)
                score += self._idf.get(t, 0.0) * f * (k1 + 1) / denom
            if score > 0:
                scores.append((score, i))
        scores.sort(reverse=True)
        return [
            RetrievedChunk(
                doc_name=self.chunks[i].doc_name,
                page_num=self.chunks[i].page_num,
                text=self.chunks[i].text,
                score=score,
            )
            for score, i in scores[:top_k]
        ]
