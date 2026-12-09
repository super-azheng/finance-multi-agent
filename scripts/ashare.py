#!/usr/bin/env python3
"""A股数据层 CLI：成分股名单 / 巨潮定期报告下载 / AKShare 三表。

用法：
  python scripts/ashare.py constituents            # 生成红利低波50名单
  python scripts/ashare.py download --codes 601398,600519,601088 --year 2025
  python scripts/ashare.py download --all-constituents --year 2025 --type annual
  python scripts/ashare.py statements --codes 601398
  python scripts/ashare.py list                    # 查看本地清单

数据落 data/ashare/（PDF/三表/清单库不入库，成分股名单入库）。
全量 50 家年报约 400MB，礼貌限速 1s/请求，约几分钟到十几分钟。
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from finance_agent.cninfo import CninfoClient, fetch_report
from finance_agent.constituents import (
    fetch_constituents,
    load_constituents,
    save_constituents,
)
from finance_agent.statements import fetch_statements, save_statements
from finance_agent.storage import LocalReportStorage, Manifest

DATA = ROOT / "data" / "ashare"
CONSTITUENTS = DATA / "constituents.json"


def _storage_manifest() -> tuple[LocalReportStorage, Manifest]:
    return LocalReportStorage(DATA / "reports"), Manifest(DATA / "manifest.db")


def cmd_constituents(_args) -> int:
    data = fetch_constituents()
    path = save_constituents(data, CONSTITUENTS)
    print(f"{data['etf_name']}({data['etf_code']}) 成分股 {data['count']} 只"
          f"（{data['as_of_period']}，{data['fetched_at']} 获取）-> {path}")
    for c in data["constituents"][:10]:
        print(f"  {c['code']} {c['name']} {c['weight_pct']}%")
    return 0


def cmd_download(args) -> int:
    if args.all_constituents:
        codes = [c["code"] for c in load_constituents(CONSTITUENTS)]
    else:
        codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    storage, manifest = _storage_manifest()
    client = CninfoClient()
    ok = fail = 0
    try:
        for code in codes:
            try:
                e = fetch_report(
                    client, storage, manifest, code, args.year, args.type,
                    force=args.force,
                )
                print(f"{e.code} {e.name} {e.year} {e.report_type}: "
                      f"{e.pages}页 {e.size_bytes/1e6:.1f}MB 披露{e.disclose_date} {e.local_path}")
                ok += 1
            except Exception as exc:  # 单家失败不中断批量
                print(f"{code} 失败: {exc}", file=sys.stderr)
                fail += 1
    finally:
        client.close()
        manifest.close()
    print(f"完成 {ok} 家，失败 {fail} 家")
    return 0 if fail == 0 else 1


def cmd_statements(args) -> int:
    codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    for code in codes:
        data = fetch_statements(code)
        path = save_statements(data, DATA / "statements")
        latest = data["profit"][0] if data["profit"] else {}
        print(f"{code} 三表 -> {path}；最新{latest.get('period')} "
              f"营收={latest.get('revenue')} 归母净利润={latest.get('parent_net_profit')}")
    return 0


def cmd_list(_args) -> int:
    _, manifest = _storage_manifest()
    for e in manifest.list_all():
        print(f"{e.code} {e.name} {e.year} {e.report_type} {e.pages}页 "
              f"{e.size_bytes/1e6:.1f}MB {e.disclose_date} {e.storage_key}")
    manifest.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("constituents")
    p = sub.add_parser("download")
    p.add_argument("--codes", default="")
    p.add_argument("--all-constituents", action="store_true")
    p.add_argument("--year", type=int, required=True, help="报告年份（年报为报告期年份）")
    p.add_argument("--type", choices=["annual", "semi", "q1", "q3"], default="annual")
    p.add_argument("--force", action="store_true", help="已下载也重新下")
    p = sub.add_parser("statements")
    p.add_argument("--codes", required=True)
    sub.add_parser("list")
    args = parser.parse_args()
    return {
        "constituents": cmd_constituents,
        "download": cmd_download,
        "statements": cmd_statements,
        "list": cmd_list,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
