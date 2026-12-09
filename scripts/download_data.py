#!/usr/bin/env python3
"""下载 FinanceBench 公开样本（150 题）到 data/。

来源：https://huggingface.co/datasets/PatronusAI/financebench
许可：CC BY-NC 4.0，仅限非商业学习用途。数据集不提交进仓库。
"""
import sys
from pathlib import Path

import httpx

URL = (
    "https://huggingface.co/datasets/PatronusAI/financebench"
    "/resolve/main/financebench_merged.jsonl"
)
DEST = Path(__file__).resolve().parent.parent / "data" / "financebench_merged.jsonl"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"下载 {URL}")
    with httpx.stream("GET", URL, follow_redirects=True, timeout=120) as resp:
        resp.raise_for_status()
        with DEST.open("wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    lines = sum(1 for _ in DEST.open(encoding="utf-8"))
    print(f"已保存 {DEST}，共 {lines} 题")
    return 0


if __name__ == "__main__":
    sys.exit(main())
