"""五步流水线编排。

1. 专业 Agent 读证据出结构化要点
2. 非专业 Agent 按用户画像提问（最多 2 轮）
3. 专业 Agent 逐个大白话回答（带引用）
4. 讲故事 Agent 编织最终内容（固定五段结构）
5. 工具核查数字与证据一致性，不通过带反馈打回重写（最多 2 轮）

循环控制在这里而不是 CrewAI process 里：条件回边是确定性逻辑，
不该交给模型决定；角色执行本身可走 CrewAI（见 runner.py）。

on_event 回调（前端实时视图用）：事件 dict 含 type/stage，
type ∈ stage_start/token/stage_done；token 带 delta，
stage_done 带该阶段结构化产出 output。阶段 id：
retrieve/brief/lay_questions/answers/story/verify（问答带 round，
故事重写带 attempt）。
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

    def run(self, question: str, artifacts_dir: str | Path | None = None,
            on_event=None) -> PipelineResult:
        def emit(type_: str, stage: str, **kw) -> None:
            if on_event:
                on_event({"type": type_, "stage": stage, **kw})

        def token_cb(stage: str, **kw):
            return lambda delta: emit("token", stage, delta=delta, **kw)

        emit("stage_start", "retrieve")
        chunks = self.index.retrieve(question, top_k=self.top_k)
        emit("stage_done", "retrieve", output={
            "chunks": [{"doc_name": c.doc_name, "page_num": c.page_num,
                        "score": round(c.score, 3),
                        "preview": c.text[:160]} for c in chunks]})

        emit("stage_start", "brief")
        brief = professional_brief(self.runner, question, chunks,
                                   on_token=token_cb("brief"))
        emit("stage_done", "brief", output=brief.model_dump())

        qa_rounds = []
        answered_so_far = []
        for round_no in range(1, self.max_qa_rounds + 1):
            emit("stage_start", "lay_questions", round=round_no)
            questions = lay_questions(self.runner, self.profile, brief,
                                      answered_so_far,
                                      on_token=token_cb("lay_questions", round=round_no))
            emit("stage_done", "lay_questions", round=round_no,
                 output={"questions": [q.model_dump(mode="json") for q in questions]})
            if not questions:
                break
            emit("stage_start", "answers", round=round_no)
            answered = professional_answers(self.runner, questions, brief, chunks,
                                            on_token=token_cb("answers", round=round_no))
            emit("stage_done", "answers", round=round_no,
                 output={"answers": [a.model_dump(mode="json") for a in answered]})
            qa_rounds.append(answered)
            answered_so_far += answered

        attempt = 1
        emit("stage_start", "story", attempt=attempt)
        story = tell_story(self.runner, question, brief, answered_so_far,
                           on_token=token_cb("story", attempt=attempt))
        emit("stage_done", "story", attempt=attempt,
             output={"markdown": story.markdown})
        emit("stage_start", "verify", attempt=attempt)
        verification = verify_story(story, brief, chunks)
        emit("stage_done", "verify", attempt=attempt,
             output=verification.model_dump())
        rewrites = 0
        while not verification.passed and rewrites < self.max_rewrites:
            rewrites += 1
            attempt += 1
            emit("stage_start", "story", attempt=attempt,
                 feedback="；".join(verification.mismatches))
            story = tell_story(
                self.runner, question, brief, answered_so_far,
                feedback="；".join(verification.mismatches),
                on_token=token_cb("story", attempt=attempt),
            )
            emit("stage_done", "story", attempt=attempt,
                 output={"markdown": story.markdown})
            emit("stage_start", "verify", attempt=attempt)
            verification = verify_story(story, brief, chunks)
            emit("stage_done", "verify", attempt=attempt,
                 output=verification.model_dump())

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
