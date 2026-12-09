"""A股数据层离线测试：爬虫解析/挑选、存储清单、切块页码、中文检索。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.ashare_index import AShareIndex, chunk_pages, tokenize
from finance_agent.cninfo import parse_announcements, pick_full_report
from finance_agent.constituents import select_constituents
from finance_agent.statements import extract_key_metrics, market_prefix
from finance_agent.storage import (
    LocalReportStorage,
    Manifest,
    ManifestEntry,
    report_key,
)

PAYLOAD = {
    "announcements": [
        {
            "secCode": "601398", "secName": "工商银行",
            "announcementTitle": "工商银行2025年度报告",
            "announcementTime": 1774627200000,
            "adjunctUrl": "finalpage/2026-03-28/1225047240.PDF",
            "adjunctSize": 9072,
        },
        {
            "secCode": "601398", "secName": "工商银行",
            "announcementTitle": "工商银行2025年度报告摘要",
            "announcementTime": 1774627200000,
            "adjunctUrl": "finalpage/2026-03-28/1225046871.PDF",
            "adjunctSize": 314,
        },
        {
            "secCode": "601398", "secName": "工商银行",
            "announcementTitle": "工商银行H股公告-2025年年度报告",
            "announcementTime": 1774627200000,
            "adjunctUrl": "finalpage/2026-03-28/999.PDF",
            "adjunctSize": 9000,
        },
    ]
}


def test_pick_full_report_excludes_summary_and_hshare():
    anns = parse_announcements(PAYLOAD)
    picked = pick_full_report(anns, 2025, "annual")
    assert picked is not None
    assert picked.title == "工商银行2025年度报告"
    assert picked.pdf_url == (
        "https://static.cninfo.com.cn/finalpage/2026-03-28/1225047240.PDF"
    )
    assert picked.disclose_date == "2026-03-28"


def test_pick_full_report_none_when_only_summary():
    anns = parse_announcements(PAYLOAD)[1:2]
    assert pick_full_report(anns, 2025, "annual") is None


def test_storage_and_manifest_roundtrip(tmp_path):
    storage = LocalReportStorage(tmp_path / "reports")
    key = report_key("601398", 2025, "annual")
    assert key == "601398/2025/annual.pdf"
    assert not storage.exists(key)
    path = storage.put(key, b"%PDF-fake")
    assert storage.exists(key)
    assert storage.get(key) == b"%PDF-fake"
    assert storage.list_keys() == [key]

    manifest = Manifest(tmp_path / "manifest.db")
    entry = ManifestEntry(
        code="601398", name="工商银行", year=2025, report_type="annual",
        title="工商银行2025年度报告", disclose_date="2026-03-28",
        storage_key=key, local_path=path, pages=300, size_bytes=9,
        sha256="abc", source_url="https://static.cninfo.com.cn/x.PDF",
    )
    manifest.upsert(entry)
    assert manifest.get("601398", 2025, "annual") == entry
    assert manifest.get("600519", 2025, "annual") is None
    assert len(manifest.list_all()) == 1
    manifest.close()


def test_select_constituents_filters_ipo_tiny_holdings():
    rows = [
        {"股票代码": "000651", "股票名称": "格力电器", "占净值比例": 4.08},
        {"股票代码": 601398, "股票名称": "工商银行", "占净值比例": 1.39},
        {"股票代码": "301666", "股票名称": "大普微", "占净值比例": 0.0},
    ]
    picked = select_constituents(rows)
    assert [c["code"] for c in picked] == ["000651", "601398"]


def test_extract_key_metrics_bank_fields():
    records = [{
        "REPORT_DATE_NAME": "2025年报",
        "OPERATE_INCOME": 838270000000.0,
        "NETPROFIT": 370766000000.0,
        "PARENT_NETPROFIT": 368562000000.0,
    }]
    rows = extract_key_metrics("profit", records)
    assert rows[0]["revenue"] == 838270000000.0
    assert rows[0]["parent_net_profit"] == 368562000000.0
    assert market_prefix("601398") == "SH"
    assert market_prefix("000651") == "SZ"


def test_chunk_pages_keeps_page_numbers():
    pages = ["第一页内容" * 10, "第二页" * 400]
    chunks = chunk_pages("doc", pages, chunk_chars=200, overlap=20)
    assert chunks[0].page_num == 1
    assert all(c.page_num == 2 for c in chunks[1:])
    assert len(chunks) > 2  # 长页被滑窗切开


def test_chinese_bm25_retrieval():
    assert "故乡" in tokenize("低头思故乡")
    chunks = chunk_pages("poems", [
        "床前明月光疑是地上霜举头望明月低头思故乡",
        "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少",
        "工商银行2025年营业收入增长净利润保持稳定",
    ])
    index = AShareIndex(chunks)
    hits = index.retrieve("故乡", top_k=2)
    assert hits and hits[0].page_num == 1 and hits[0].score > 0
    hits = index.retrieve("营业收入 净利润", top_k=2)
    assert hits and hits[0].page_num == 3
