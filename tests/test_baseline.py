"""基线链路测试：mock 模型 + 真实 BM25 检索，不依赖网络与 key。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.baseline import SingleAgentBaseline
from finance_agent.data import Evidence
from finance_agent.index import PageIndex


class FakeModel:
    def __init__(self):
        self.last_user = ""

    def chat(self, system: str, user: str) -> str:
        self.last_user = user
        return "Capital expenditure was $1,577 million [3M_2018_10K p.59]."


def make_index() -> PageIndex:
    pages = [
        Evidence(
            doc_name="3M_2018_10K",
            page_num=59,
            text="Purchases of property, plant and equipment (1,577)",
            full_page_text=(
                "Consolidated Statement of Cash Flows. "
                "Purchases of property, plant and equipment (PP&E) (1,577) (1,373). "
                "Net cash provided by operating activities 6,439."
            ),
        ),
        Evidence(
            doc_name="AMD_2022_10K",
            page_num=12,
            text="Revenue increased",
            full_page_text="AMD revenue for fiscal 2022 was $23.6 billion, "
            "driven by data center segment growth.",
        ),
    ]
    return PageIndex(pages)


def test_retrieval_finds_relevant_page():
    index = make_index()
    chunks = index.retrieve("capital expenditure purchases of property plant equipment")
    assert chunks
    assert chunks[0].doc_name == "3M_2018_10K"
    assert chunks[0].page_num == 59


def test_baseline_answer_with_citation():
    model = FakeModel()
    baseline = SingleAgentBaseline(make_index(), model)
    result = baseline.answer("What is the FY2018 capital expenditure amount for 3M?")
    assert result.citations == [("3M_2018_10K", 59)]
    # 检索到的证据确实进了 prompt，且带引用头
    assert "[3M_2018_10K p.59]" in model.last_user
