#!/usr/bin/env python3
"""跑单 Agent 基线评估。

用法：
  python scripts/evaluate.py --limit 5     # 抽样 5 题验证链路
  python scripts/evaluate.py               # 全量 150 题

模型配置走环境变量 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。
结果逐题打印并汇总答对率与引用页码命中率，同时存 results/baseline.jsonl。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from finance_agent.baseline import SingleAgentBaseline
from finance_agent.data import corpus_pages, load_questions
from finance_agent.evaluate import ScoreSummary, answer_correct, citation_hit
from finance_agent.index import PageIndex
from finance_agent.llm import OpenAICompatibleModel


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--data", default=str(ROOT / "data" / "financebench_merged.jsonl")
    )
    args = parser.parse_args()

    questions = load_questions(args.data)
    pages = corpus_pages(questions)
    print(f"题目 {len(questions)}，语料证据页 {len(pages)}")
    index = PageIndex(pages)
    print(f"索引节点 {index.node_count}")
    baseline = SingleAgentBaseline(index, OpenAICompatibleModel(), top_k=args.top_k)

    subset = questions[: args.limit] if args.limit else questions
    records = []
    correct = hits = 0
    for i, q in enumerate(subset, 1):
        result = baseline.answer(q.question)
        ok = answer_correct(result.answer, q.answer)
        hit = citation_hit(result.citations, q.gold_pages)
        correct += ok
        hits += hit
        print(f"[{i}/{len(subset)}] {'✓' if ok else '✗'} {q.company} "
              f"gold={q.answer!r} 引用命中={hit}")
        records.append({
            "financebench_id": q.financebench_id,
            "company": q.company,
            "question": q.question,
            "gold": q.answer,
            "prediction": result.answer,
            "correct": ok,
            "citation_hit": hit,
            "citations": result.citations,
        })

    summary = ScoreSummary(total=len(subset), correct=correct, citation_hits=hits)
    print(summary)
    out = ROOT / "results" / "baseline.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"逐题结果已存 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
