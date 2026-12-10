"""上传 PDF 入库 + 任务问题可选（mock/离线）。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent import server


def _pdf_with_text(text: str) -> bytes:
    """手写最小单页 PDF（ASCII 文本），pypdf 可提取。"""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, obj)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (
        len(objs) + 1, xref)
    return bytes(out)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    server._index_cache.clear()
    return tmp_path


def test_save_upload_stores_and_lists(data_dir):
    data = _pdf_with_text("Revenue 100 profit 10 annual report")
    info = server.save_upload("某某公司2024年年度报告.pdf", data)
    assert info["uploaded"] is True
    assert info["year"] == 2024
    assert info["name"] == "某某公司"
    companies = server.list_companies()
    assert companies[0]["code"] == info["code"]
    assert companies[0]["name"] == "某某公司"
    assert companies[0]["years"] == [2024]
    assert companies[0]["uploaded"] is True
    # 同文件重复上传复用，不产生第二条
    again = server.save_upload("某某公司2024年年度报告.pdf", data)
    assert again["code"] == info["code"]
    assert len(server.list_companies()) == 1
    # 能建索引供任务检索
    index = server._get_index(info["code"], 2024)
    assert index.retrieve("Revenue")


def test_save_upload_rejects_bad_files(data_dir):
    with pytest.raises(ValueError, match="不是 PDF"):
        server.save_upload("a.pdf", b"not a pdf at all")
    with pytest.raises(ValueError, match="空"):
        server.save_upload("a.pdf", b"")
    with pytest.raises(ValueError, match="太大"):
        server.save_upload("a.pdf", b"%PDF" + b"x" * (server.MAX_UPLOAD_BYTES + 1))
    with pytest.raises(ValueError, match="解析失败|提取不到"):
        server.save_upload("a.pdf", b"%PDF-1.4 garbage")


def test_identify_report_from_text():
    name, year = server._identify_report(
        "report.pdf", ["贵州茅台酒股份有限公司 2025年年度报告 公司名称：贵州茅台"])
    assert year == 2025
    assert "茅台" in name
    name, year = server._identify_report("随便.pdf", ["no info"])
    assert name == "随便" and year is None


def test_default_question():
    assert server.DEFAULT_QUESTION == "帮我理解这家公司的表现"
