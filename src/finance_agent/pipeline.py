"""流水线编排。

1. 专业 Agent 读证据出结构化要点（核心要点）
2. 非专业↔专业对话循环（最多 5 轮）：非专业先复述理解再提问，
   专业判定理解对错、提异议、回答，并判定核心要点是否搞清；
   搞清即停，到上限也停
3. 非专业口述总结自己的理解
4. 讲故事 Agent 根据口述总结编故事（受众初一学生，分层标题）
5. 工具核查数字与证据一致性，不通过带反馈打回重写（最多 2 轮）

循环控制在这里而不是 CrewAI process 里：条件回边是确定性逻辑，
不该交给模型决定；角色执行本身可走 CrewAI（见 runner.py）。

on_event 回调（前端实时视图用）：事件 dict 含 type/stage，
type ∈ stage_start/token/stage_done；token 带 delta，
stage_done 带该阶段结构化产出 output。阶段 id：
retrieve/brief/dialogue_lay/dialogue_pro/lay_summary/story/verify（对话带 round，
故事重写带 attempt）。
"""
from __future__ import annotations

import json
from pathlib import Path

from .index import PageIndex
from .roles import (analyst_search_queries, lay_summarize, lay_turn,
                    professional_brief, professional_dialogue_reply,
                    tell_story)
from .runner import RoleRunner
from .schemas import DialogueRound, PipelineResult, UserProfile
from .verify import verify_story


class FinanceStoryPipeline:
    def __init__(
        self,
        index: PageIndex,
        runner: RoleRunner,
        profile: UserProfile | None = None,
        top_k: int = 8,
        max_dialogue_rounds: int = 5,
        max_rewrites: int = 2,
        searcher=None,
    ) -> None:
        self.index = index
        self.runner = runner
        self.profile = profile or UserProfile()
        self.top_k = top_k
        self.max_dialogue_rounds = max_dialogue_rounds
        self.max_rewrites = max_rewrites
        self.searcher = searcher

    def run(self, question: str, artifacts_dir: str | Path | None = None,
            on_event=None) -> PipelineResult:
        def emit(type_: str, stage: str, **kw) -> None:
            if on_event:
                on_event({"type": type_, "stage": stage, **kw})

        def token_cb(stage: str, **kw):
            return lambda delta: emit("token", stage, delta=delta, **kw)

        usage_by_stage: dict[str, dict] = {}

        def usage_snapshot() -> dict:
            return dict(getattr(self.runner, "total_usage", {}) or {})

        def stage_usage(stage: str, before: dict) -> dict:
            after = usage_snapshot()
            delta = {k: int(after.get(k, 0)) - int(before.get(k, 0))
                     for k in ("input_tokens", "output_tokens",
                               "total_tokens", "calls")}
            agg = usage_by_stage.setdefault(
                stage, {"input_tokens": 0, "output_tokens": 0,
                        "total_tokens": 0, "calls": 0})
            for k, v in delta.items():
                agg[k] += v
            return delta

        emit("stage_start", "retrieve")
        chunks = self.index.retrieve(question, top_k=self.top_k)
        emit("stage_done", "retrieve", output={
            "chunks": [{"doc_name": c.doc_name, "page_num": c.page_num,
                        "score": round(c.score, 3),
                        "preview": c.text[:160]} for c in chunks]})

        emit("stage_start", "brief")
        before = usage_snapshot()
        web_results = []
        if self.searcher is not None:
            queries = analyst_search_queries(self.runner, question, chunks)
            for q in queries:
                try:
                    results = self.searcher.search(q)
                except Exception as exc:  # 搜索失败不阻断流水线
                    emit("search", "brief", query=q, error=str(exc), results=[])
                    continue
                web_results += results
                emit("search", "brief", query=q, results=[
                    {"title": r.get("title", ""), "url": r.get("url", "")}
                    for r in results])
        brief = professional_brief(self.runner, question, chunks,
                                   on_token=token_cb("brief"),
                                   web_results=web_results or None)
        emit("stage_done", "brief", output=brief.model_dump(),
             usage=stage_usage("brief", before))

        dialogue: list[DialogueRound] = []
        answered_so_far = []
        stop_reason = "max_rounds"
        for round_no in range(1, self.max_dialogue_rounds + 1):
            emit("stage_start", "dialogue_lay", round=round_no)
            before = usage_snapshot()
            understanding, questions, lay_understood = lay_turn(
                self.runner, self.profile, brief, dialogue,
                on_token=token_cb("dialogue_lay", round=round_no))
            emit("stage_done", "dialogue_lay", round=round_no,
                 output={"understanding": understanding,
                         "questions": [q.model_dump(mode="json") for q in questions],
                         "understood_core": lay_understood},
                 usage=stage_usage("dialogue_lay", before))
            emit("stage_start", "dialogue_pro", round=round_no)
            before = usage_snapshot()
            reply = professional_dialogue_reply(
                self.runner, understanding, questions, brief, chunks,
                on_token=token_cb("dialogue_pro", round=round_no))
            emit("stage_done", "dialogue_pro", round=round_no,
                 output={"verdict": reply["verdict"],
                         "objections": reply["objections"],
                         "answers": [a.model_dump(mode="json") for a in reply["answers"]],
                         "core_points_covered": reply["core_points_covered"],
                         "missing_core_points": reply["missing_core_points"]},
                 usage=stage_usage("dialogue_pro", before))
            dialogue.append(DialogueRound(
                round=round_no, understanding=understanding, questions=questions,
                verdict=reply["verdict"], objections=reply["objections"],
                answers=reply["answers"],
                core_points_covered=reply["core_points_covered"],
                missing_core_points=reply["missing_core_points"]))
            answered_so_far += reply["answers"]
            # 终止判定：专业判定核心要点已搞清即停（专业是判定者，
            # 非专业自评只作参考）；到最大轮数也停。
            if reply["core_points_covered"]:
                stop_reason = "understood"
                break

        emit("stage_start", "lay_summary")
        before = usage_snapshot()
        lay_summary = lay_summarize(self.runner, self.profile, brief, dialogue,
                                    on_token=token_cb("lay_summary"))
        emit("stage_done", "lay_summary", output=lay_summary.model_dump(),
             usage=stage_usage("lay_summary", before))

        attempt = 1
        emit("stage_start", "story", attempt=attempt)
        before = usage_snapshot()
        story = tell_story(self.runner, question, brief, answered_so_far,
                           on_token=token_cb("story", attempt=attempt),
                           lay_summary=lay_summary)
        emit("stage_done", "story", attempt=attempt,
             output={"markdown": story.markdown},
             usage=stage_usage("story", before))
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
            before = usage_snapshot()
            story = tell_story(
                self.runner, question, brief, answered_so_far,
                feedback="；".join(verification.mismatches),
                on_token=token_cb("story", attempt=attempt),
                lay_summary=lay_summary,
            )
            emit("stage_done", "story", attempt=attempt,
                 output={"markdown": story.markdown},
                 usage=stage_usage("story", before))
            emit("stage_start", "verify", attempt=attempt)
            verification = verify_story(story, brief, chunks)
            emit("stage_done", "verify", attempt=attempt,
                 output=verification.model_dump())

        total = usage_snapshot() or {"input_tokens": 0, "output_tokens": 0,
                                      "total_tokens": 0, "calls": 0}
        result = PipelineResult(
            question=question, brief=brief,
            qa_rounds=[d.answers for d in dialogue],
            dialogue=dialogue, lay_summary=lay_summary,
            dialogue_stop_reason=stop_reason,
            story=story, verification=verification, rewrite_count=rewrites,
            usage={**usage_by_stage, "total": total},
        )
        if artifacts_dir:
            path = Path(artifacts_dir)
            path.mkdir(parents=True, exist_ok=True)
            (path / "pipeline.json").write_text(
                result.model_dump_json(indent=2), encoding="utf-8"
            )
            (path / "story.md").write_text(story.markdown, encoding="utf-8")
        return result
