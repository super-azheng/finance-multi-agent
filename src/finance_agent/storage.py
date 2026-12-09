"""报告原文存储抽象：本地磁盘实现 + OSS 接口预留。

设计取舍（见 README「A股数据层」）：50 家量级本地磁盘零成本；
扩到 500 家/全市场时切阿里云 OSS（同地域内网取回免费），
只换实现不换调用方。OSS 实现只留接口与配置占位，不真连、
不写任何真实密钥（配置走环境变量 OSS_ENDPOINT / OSS_BUCKET /
OSS_ACCESS_KEY_ID / OSS_ACCESS_KEY_SECRET）。
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


def report_key(code: str, year: int, report_type: str) -> str:
    """统一对象命名：<代码>/<年份>/<类型>.pdf，本地与 OSS 共用。"""
    return f"{code}/{year}/{report_type}.pdf"


class ReportStorage(Protocol):
    def exists(self, key: str) -> bool: ...
    def put(self, key: str, data: bytes) -> str: ...
    def get(self, key: str) -> bytes: ...
    def local_path(self, key: str) -> Path | None: ...
    def list_keys(self) -> list[str]: ...


class LocalReportStorage:
    """本地磁盘实现：root/<代码>/<年份>/<类型>.pdf。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key

    def exists(self, key: str) -> bool:
        p = self._path(key)
        return p.exists() and p.stat().st_size > 0

    def put(self, key: str, data: bytes) -> str:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".pdf.part")
        tmp.write_bytes(data)
        tmp.replace(p)  # 原子落盘，避免半截文件被当成已下载
        return str(p)

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def local_path(self, key: str) -> Path | None:
        p = self._path(key)
        return p if p.exists() else None

    def list_keys(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(
            str(p.relative_to(self.root)) for p in self.root.rglob("*.pdf")
        )


class OssReportStorage:
    """阿里云 OSS 实现占位：接口与本地一致，启用时在此接 oss2 SDK。

    配置只从环境变量读（OSS_ENDPOINT/OSS_BUCKET/OSS_ACCESS_KEY_ID/
    OSS_ACCESS_KEY_SECRET），仓库内不出现任何真实密钥。
    """

    def __init__(self) -> None:
        self.endpoint = os.environ.get("OSS_ENDPOINT", "")
        self.bucket = os.environ.get("OSS_BUCKET", "")

    def _not_ready(self) -> NotImplementedError:
        return NotImplementedError(
            "OSS 存储尚未启用：当前用 LocalReportStorage；"
            "扩容时在此接 oss2 SDK，配置走环境变量"
        )

    def exists(self, key: str) -> bool:
        raise self._not_ready()

    def put(self, key: str, data: bytes) -> str:
        raise self._not_ready()

    def get(self, key: str) -> bytes:
        raise self._not_ready()

    def local_path(self, key: str) -> Path | None:
        return None  # OSS 无本地路径，调用方走 get()

    def list_keys(self) -> list[str]:
        raise self._not_ready()


@dataclass
class ManifestEntry:
    code: str
    name: str
    year: int
    report_type: str  # annual / semi / q1 / q3
    title: str
    disclose_date: str  # YYYY-MM-DD
    storage_key: str
    local_path: str
    pages: int
    size_bytes: int
    sha256: str
    source_url: str


class Manifest:
    """SQLite 清单：下载去重、断点续爬、索引定位都靠它。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS reports (
                code TEXT, name TEXT, year INTEGER, report_type TEXT,
                title TEXT, disclose_date TEXT, storage_key TEXT,
                local_path TEXT, pages INTEGER, size_bytes INTEGER,
                sha256 TEXT, source_url TEXT,
                PRIMARY KEY (code, year, report_type))"""
        )
        self._conn.commit()

    def upsert(self, e: ManifestEntry) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO reports VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                e.code, e.name, e.year, e.report_type, e.title,
                e.disclose_date, e.storage_key, e.local_path, e.pages,
                e.size_bytes, e.sha256, e.source_url,
            ),
        )
        self._conn.commit()

    def get(self, code: str, year: int, report_type: str) -> ManifestEntry | None:
        row = self._conn.execute(
            "SELECT * FROM reports WHERE code=? AND year=? AND report_type=?",
            (code, year, report_type),
        ).fetchone()
        return ManifestEntry(**dict(row)) if row else None

    def list_all(self) -> list[ManifestEntry]:
        rows = self._conn.execute(
            "SELECT * FROM reports ORDER BY code, year, report_type"
        ).fetchall()
        return [ManifestEntry(**dict(r)) for r in rows]

    def close(self) -> None:
        self._conn.close()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
