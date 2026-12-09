"""五步流水线编排。

1. 专业 Agent 读证据出结构化要点
2. 非专业 Agent 按用户画像提问（最多 2 轮）
3. 专业 Agent 逐个大白话回答（带引用）
4. 讲故事 Agent 编织最终内容（固定五段结构）
5. 工具核查数字与证据一致性，不通过带反馈打回重写（最多 2 轮）

循环控制在这里而不是 CrewAI process 里：条件回边是确定性逻辑，
不该交给模型决定；角色执行本身可走 CrewAI（见 runner.py）。
"""
from __future__ import annotations

import json
from pathlib import Path

from .index import PageIndex
from .roles import lay_questions, professional_answers, professional_brief, tell_story
from .runner import RoleRunner
from .schemas import PipelineResult, UserProfile
from .verify import verify_story


class FinanceStoryPipeline:
    def __init__(
        self,
        index: PageIndex,
        runner: RoleRunner,
        profile: UserProfile | None = None,
        top_k: int = 8,
        max_qa_rounds: int = 2,
        max_rewrites: int = 2,
    ) -> None:
        self.index = index
        self.runner = runner
        self.profile = profile or UserProfile()
        self.top_k = top_k
        self.max_qa_rounds = max_qa_rounds
        self.max_rewrites = max_rewrites

    def run(self, question: str, artifacts_dir: str | Path | None = None) -> PipelineResult:
        chunks = self.index.retrieve(question, top_k=self.top_k)
        brief = professional_brief(self.runner, question, chunks)

        qa_rounds = []
        answered_so_far = []
        for _ in range(self.max_qa_rounds):
            questions = lay_questions(self.runner, self.profile, brief, answered_so_far)
            if not questions:
                break
            answered = professional_answers(self.runner, questions, brief, chunks)
            qa_rounds.append(answered)
            answered_so_far += answered

        story = tell_story(self.runner, question, brief, answered_so_far)
        verification = verify_story(story, brief, chunks)
        rewrites = 0
        while not verification.passed and rewrites < self.max_rewrites:
            rewrites += 1
            story = tell_story(
                self.runner, question, brief, answered_so_far,
                feedback="；".join(verification.mismatches),
            )
            verification = verify_story(story, brief, chunks)

        result = PipelineResult(
            question=question, brief=brief, qa_rounds=qa_rounds,
            story=story, verification=verification, rewrite_count=rewrites,
        )
        if artifacts_dir:
            path = Path(artifacts_dir)
            path.mkdir(parents=True, exist_ok=True)
            (path / "pipeline.json").write_text(
                result.model_dump_json(indent=2), encoding="utf-8"
            )
            (path / "story.md").write_text(story.markdown, encoding="utf-8")
        return result
