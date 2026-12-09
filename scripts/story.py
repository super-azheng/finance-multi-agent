#!/usr/bin/env python3
"""财报故事 CLI：输入公司/问题，输出最终故事 markdown。

用法：
  python scripts/story.py --question "AMD 2022 年营收为什么增长，对散户意味着什么？"
  python scripts/story.py --company AMD --question "..." --runner crewai

模型配置走环境变量 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。
中间产物（要点/问答/核查）落盘 results/story/ 便于调试。
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from finance_agent.data import corpus_pages, load_questions
from finance_agent.llm import OpenAICompatibleModel
from finance_agent.index import PageIndex
from finance_agent.pipeline import FinanceStoryPipeline
from finance_agent.runner import CrewAIRunner, DirectRunner
from finance_agent.schemas import UserProfile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    parser.add_argument("--company", default="", help="拼到问题前面缩小检索范围")
    parser.add_argument("--runner", choices=["crewai", "direct"], default="crewai")
    parser.add_argument("--known", default="", help="用户已知领域，逗号分隔")
    parser.add_argument("--unknown", default="会计术语,财报结构")
    parser.add_argument("--data", default=str(ROOT / "data" / "financebench_merged.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "results" / "story"))
    args = parser.parse_args()

    questions = load_questions(args.data)
    index = PageIndex(corpus_pages(questions))
    model = OpenAICompatibleModel()
    runner = CrewAIRunner(model) if args.runner == "crewai" else DirectRunner(model)
    profile = UserProfile(
        known=[s for s in args.known.split(",") if s],
        unknown=[s for s in args.unknown.split(",") if s],
    )
    pipeline = FinanceStoryPipeline(index, runner, profile)
    query = f"{args.company} {args.question}".strip()
    result = pipeline.run(query, artifacts_dir=args.out)
    print(result.story.markdown)
    print(
        f"\n---\n核查：{'通过' if result.verification.passed else '未通过 ' + str(result.verification.mismatches)}"
        f"（重写 {result.rewrite_count} 次，问答 {len(result.qa_rounds)} 轮）"
        f"\n中间产物：{args.out}/pipeline.json",
        file=sys.stderr,
    )
    return 0 if result.verification.passed else 1


if __name__ == "__main__":
    sys.exit(main())
