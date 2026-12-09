"""巨潮资讯（cninfo）定期报告爬虫。

巨潮是证监会指定披露平台，沪深北三市年报/半年报/季报 PDF 全在此，
免费免 key。接口要点（2026-12 实测）：
- 先 GET 通知页拿 JSESSIONID cookie，再 POST hisAnnouncement/query；
  不带 cookie 返回空列表。
- stock 参数格式 "<代码>,<orgId>"，orgId 从
  /new/data/szse_stock.json 全量股票表查（格式不统一，不能拼）。
- category 分类：category_ndbg_szsh 年报 / category_bndbg_szsh 半年报 /
  category_yjdbg_szsh 一季报 / category_sjdbg_szsh 三季报。
- adjunctUrl 是带披露日期的相对路径，PDF 在 static.cninfo.com.cn。
- pageSize 上限 30；按公司+分类+年份查一页足够。
礼貌限速：请求间隔 >=1s，失败指数退避重试，已下载按清单跳过。
只下定期报告全文：排除标题含「摘要」「H股公告」「英文版」的。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta

import httpx

from .storage import Manifest, ManifestEntry, ReportStorage, report_key, sha256_hex

BASE = "https://www.cninfo.com.cn"
STATIC = "https://static.cninfo.com.cn"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "Chrome/120 Safari/537.36"
)

# report_type -> (cninfo category, 标题关键词模板, 披露年份偏移)
# 年报在次年 1-4 月披露，其余在当年披露；seDate 按披露年份过滤。
REPORT_TYPES: dict[str, tuple[str, str, int]] = {
    "annual": ("category_ndbg_szsh", "{year}年年度报告", 1),
    "semi": ("category_bndbg_szsh", "{year}年半年度报告", 0),
    "q1": ("category_yjdbg_szsh", "{year}年第一季度报告", 0),
    "q3": ("category_sjdbg_szsh", "{year}年第三季度报告", 0),
}
# 标题写法变体：如「工商银行2025年度报告」「2025年年度报告」
_TITLE_ALIASES = {
    "annual": ["{year}年年度报告", "{year}年度报告"],
    "semi": ["{year}年半年度报告", "{year}半年度报告"],
    "q1": ["{year}年第一季度报告"],
    "q3": ["{year}年第三季度报告"],
}
_EXCLUDE = ("摘要", "H股公告", "英文版", "更正公告")


@dataclass
class Announcement:
    code: str
    name: str
    title: str
    disclose_date: str
    adjunct_url: str
    size_kb: int

    @property
    def pdf_url(self) -> str:
        return f"{STATIC}/{self.adjunct_url}"


def parse_announcements(payload: dict) -> list[Announcement]:
    out = []
    for a in payload.get("announcements") or []:
        ts = a.get("announcementTime") or 0
        date = (
            datetime.fromtimestamp(ts / 1000, tz=timezone(timedelta(hours=8)))
            .strftime("%Y-%m-%d")
            if ts
            else ""
        )
        out.append(
            Announcement(
                code=a.get("secCode", ""),
                name=a.get("secName", ""),
                title=re.sub(r"<[^>]+>", "", a.get("announcementTitle", "")),
                disclose_date=date,
                adjunct_url=a.get("adjunctUrl", ""),
                size_kb=int(a.get("adjunctSize") or 0),
            )
        )
    return out


def pick_full_report(
    anns: list[Announcement], year: int, report_type: str
) -> Announcement | None:
    """从候选公告里挑定期报告全文（排除摘要/H股/英文版/更正公告）。

    同名多份（如更正后重发）取披露日期最新、体积最大者。
    """
    aliases = [t.format(year=year) for t in _TITLE_ALIASES[report_type]]
    cands = [
        a
        for a in anns
        if any(alias in a.title for alias in aliases)
        and not any(x in a.title for x in _EXCLUDE)
        and a.adjunct_url.lower().endswith(".pdf")
    ]
    if not cands:
        return None
    return max(cands, key=lambda a: (a.disclose_date, a.size_kb))


class CninfoClient:
    def __init__(self, min_interval: float = 1.0, timeout: float = 60.0) -> None:
        self.min_interval = min_interval
        self._last = 0.0
        self._client = httpx.Client(
            headers={"User-Agent": UA, "Referer": f"{BASE}/new/commonUrl?url=disclosure/list/notice"},
            timeout=timeout,
            follow_redirects=True,
        )
        self._org_ids: dict[str, str] | None = None
        self._bootstrapped = False

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def _request(self, method: str, url: str, **kw) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(3):
            self._throttle()
            try:
                resp = self._client.request(method, url, **kw)
                resp.raise_for_status()
                return resp
            except httpx.HTTPError as e:
                last_exc = e
                time.sleep(2**attempt)
        raise RuntimeError(f"cninfo 请求失败（重试3次）: {url}") from last_exc

    def _bootstrap(self) -> None:
        if not self._bootstrapped:
            self._request("GET", f"{BASE}/new/commonUrl?url=disclosure/list/notice")
            self._bootstrapped = True

    def org_id(self, code: str) -> str:
        if self._org_ids is None:
            self._bootstrap()
            resp = self._request("GET", f"{BASE}/new/data/szse_stock.json")
            self._org_ids = {
                s["code"]: s["orgId"] for s in resp.json().get("stockList", [])
            }
        if code not in self._org_ids:
            raise ValueError(f"巨潮股票表中找不到代码 {code}")
        return self._org_ids[code]

    def query(self, code: str, year: int, report_type: str) -> list[Announcement]:
        self._bootstrap()
        category, _, offset = REPORT_TYPES[report_type]
        disclose_year = year + offset
        form = {
            "pageNum": "1",
            "pageSize": "30",
            "column": "szse",
            "tabName": "fulltext",
            "plate": "",
            "stock": f"{code},{self.org_id(code)}",
            "searchkey": "",
            "secid": "",
            "category": category,
            "trade": "",
            "seDate": f"{disclose_year}-01-01~{disclose_year}-12-31",
            "sortName": "",
            "sortType": "",
            "isHLtitle": "true",
        }
        resp = self._request("POST", f"{BASE}/new/hisAnnouncement/query", data=form)
        return parse_announcements(resp.json())

    def download_pdf(self, ann: Announcement) -> bytes:
        resp = self._request("GET", ann.pdf_url)
        data = resp.content
        if not data.startswith(b"%PDF"):
            raise RuntimeError(f"下载内容不是 PDF: {ann.pdf_url}")
        return data

    def close(self) -> None:
        self._client.close()


def fetch_report(
    client: CninfoClient,
    storage: ReportStorage,
    manifest: Manifest,
    code: str,
    year: int,
    report_type: str = "annual",
    force: bool = False,
) -> ManifestEntry:
    """下载一份定期报告并登记清单；已下载（清单+文件都在）则跳过。"""
    key = report_key(code, year, report_type)
    existing = manifest.get(code, year, report_type)
    if existing and storage.exists(key) and not force:
        return existing

    ann = pick_full_report(client.query(code, year, report_type), year, report_type)
    if ann is None:
        raise LookupError(f"巨潮未找到 {code} {year} {report_type} 全文报告")
    data = client.download_pdf(ann)
    local = storage.put(key, data)

    import logging
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    from pypdf import PdfReader
    import io

    pages = len(PdfReader(io.BytesIO(data)).pages)
    entry = ManifestEntry(
        code=code,
        name=ann.name,
        year=year,
        report_type=report_type,
        title=ann.title,
        disclose_date=ann.disclose_date,
        storage_key=key,
        local_path=local,
        pages=pages,
        size_bytes=len(data),
        sha256=sha256_hex(data),
        source_url=ann.pdf_url,
    )
    manifest.upsert(entry)
    return entry
