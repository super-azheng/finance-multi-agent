"""AKShare 三表（利润表/资产负债表/现金流量表）关键字段。

数据源为东方财富（AKShare *_by_yearly_em 接口，2026-12 实测可用），
按年取数。只抽关键字段存本地 JSON，供核查环节与故事数字比对；
原始三表全字段不入库。字段名在银行/一般企业间有差异，
用候选字段列表按序取第一个非空。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# 关键指标 -> 候选字段（按序）
KEY_FIELDS: dict[str, dict[str, list[str]]] = {
    "profit": {
        "revenue": ["TOTAL_OPERATE_INCOME", "OPERATE_INCOME"],
        "net_profit": ["NETPROFIT"],
        "parent_net_profit": ["PARENT_NETPROFIT"],
    },
    "balance": {
        "total_assets": ["TOTAL_ASSETS"],
        "total_liabilities": ["TOTAL_LIABILITIES"],
        "total_equity": ["TOTAL_EQUITY", "TOTAL_PARENT_EQUITY"],
    },
    "cashflow": {
        "operating_cashflow": ["NETCASH_OPERATE"],
        "investing_cashflow": ["NETCASH_INVEST"],
        "financing_cashflow": ["NETCASH_FINANCE"],
    },
}


def market_prefix(code: str) -> str:
    """东财接口 symbol 格式 SH600519 / SZ000001 / BJ920118。"""
    if code.startswith(("6", "9")) and not code.startswith("92"):
        return "SH"
    if code.startswith(("0", "2", "3")):
        return "SZ"
    return "BJ"


def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def extract_key_metrics(sheet: str, records: list[dict]) -> list[dict]:
    """从三表记录（dict 列表）抽关键字段，按报告期降序保留原序。"""
    out = []
    for r in records:
        row = {"period": r.get("REPORT_DATE_NAME", "")}
        for metric, candidates in KEY_FIELDS[sheet].items():
            row[metric] = next(
                (_clean(r.get(c)) for c in candidates if _clean(r.get(c)) is not None),
                None,
            )
        out.append(row)
    return out


def fetch_statements(code: str) -> dict:
    """真实调用 AKShare 取三表关键字段（年度口径）。"""
    import akshare as ak

    symbol = market_prefix(code) + code
    fetchers = {
        "profit": ak.stock_profit_sheet_by_yearly_em,
        "balance": ak.stock_balance_sheet_by_yearly_em,
        "cashflow": ak.stock_cash_flow_sheet_by_yearly_em,
    }
    result: dict = {"code": code, "source": "AKShare 东方财富三表（年度）"}
    for sheet, fn in fetchers.items():
        df = fn(symbol=symbol)
        result[sheet] = extract_key_metrics(sheet, df.to_dict("records"))
    return result


def save_statements(data: dict, root: str | Path) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{data['code']}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
