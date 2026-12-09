"""红利低波50成分股名单：南方红利低波50ETF(515450) 持仓。

指数成分股本身无免费官方接口，用 ETF 披露持仓近似：半年报/年报
披露全部持仓（季报只披露前十大+），过滤占净值比例>0 的即成分股，
另有打新配售的微量持仓（比例 0.00）需排除。2026 年半年报实测
恰好 50 只。名单是公开信息，可提交仓库，但注明来源与时点；
指数调仓后需重新生成（scripts/ashare.py constituents）。
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

ETF_CODE = "515450"
ETF_NAME = "南方红利低波50ETF"


def select_constituents(rows: list[dict]) -> list[dict]:
    """从一期持仓明细里选成分股：占净值比例>0，按比例降序。"""
    picked = [r for r in rows if float(r.get("占净值比例") or 0) > 0]
    picked.sort(key=lambda r: -float(r["占净值比例"]))
    return [
        {
            "code": str(r["股票代码"]).zfill(6),
            "name": r["股票名称"],
            "weight_pct": float(r["占净值比例"]),
        }
        for r in picked
    ]


def fetch_constituents(years: list[int] | None = None) -> dict:
    """真实获取：从最近年份往前找第一期全量披露（成分股>=40 只）。"""
    import akshare as ak

    today = date.today()
    for year in years or [today.year, today.year - 1]:
        df = ak.fund_portfolio_hold_em(symbol=ETF_CODE, date=str(year))
        if df is None or df.empty:
            continue
        # 季度列形如「2026年2季度股票投资明细」，按出现顺序即时间顺序
        for period in reversed(list(df["季度"].unique())):
            rows = df[df["季度"] == period].to_dict("records")
            picked = select_constituents(rows)
            if len(picked) >= 40:  # 全量披露期（半年报/年报）
                return {
                    "etf_code": ETF_CODE,
                    "etf_name": ETF_NAME,
                    "index": "标普中国A股大盘红利低波50指数",
                    "source": "AKShare fund_portfolio_hold_em（东方财富基金持仓）",
                    "as_of_period": period,
                    "fetched_at": today.isoformat(),
                    "count": len(picked),
                    "constituents": picked,
                }
    raise RuntimeError("未找到 ETF 全量持仓披露期，无法确定成分股名单")


def save_constituents(data: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_constituents(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["constituents"]
