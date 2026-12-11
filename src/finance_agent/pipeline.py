"""流水线编排（az 定版重构）：两组对话循环，一条主线讲透。

1. 找线 agent ↔ 挑战者 agent 不断交互：找线读年报证据提出候选主线，
   挑战者逐条攻击（删掉还成立吗/真反常还是表面热闹/数字撑得住吗/
   有没有更核心的线被漏掉/挖得够不够深：因果链完整吗、证据链够吗），
   找线回应/修正/换线，把单一主线挖深；挑战者认可只剩
   最有价值的一条为止，最多 5 轮。
2. 爆款写手 agent ↔ 小白 agent 交流：写手只拿到最终主线+支撑数字
   （上下文无其他数字，防编造），写爆款文体（钩子开头、短句口语、
   约800-1000字、最多10个数字）；小白智商特别低、刚会说话，
   只能最笨的话复述或说听不懂。
   写手根据反应改写，直到写手判断小白懂得七七八八为止，最多 5 轮。

不要核查 agent（az 明确去掉）：数字准确性靠写手上下文只有主线数字，
外加确定性的形式检查（字数/数字个数）不让写手提前收尾。

JSON agent（找线/挑战者/写手判断）解析失败只重试该步（共 3 次），
坏 JSON 先经 extract_json 容错修复；仍失败抛 PipelineError，
partial 带已完成轮次/阶段/usage，任务失败不丢进度。
on_event 事件：type ∈ stage_start/token/stage_done/search，
stage ∈ retrieve/thread_finder/challenger/writer/lay/writer_judge
（对话阶段带 round），stage_done 带 output 与 usage。
"""
from __future__ import annotations

import re
from pathlib import Path

from .index import PageIndex
from .roles import (analyst_search_queries, challenger_turn, finder_turn,
                    lay_react, writer_draft, writer_judge)
from .runner import RoleRunner
from .schemas import (STORY_MAX_CHARS, STORY_MAX_NUMBERS, STORY_MIN_CHARS,
                      CandidateThread,
                      PipelineResult, Story, ThreadRound, UserProfile,
                      WriterRound)

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


class PipelineError(RuntimeError):
    """流水线失败，带已完成进度 partial（轮次/阶段输出/usage）。

    server 把 partial 随 task_error 事件和 status 响应返回，前端
    能保存展示失败前的进度，而不是整任务白跑。partial 结构：
    {last_stage, last_round, thread_rounds, writer_rounds,
     final_thread, completed_stages, usage}，均为 JSON 可序列化。
    """

    def __init__(self, message: str, partial: dict | None = None):
        super().__init__(message)
        self.partial = partial or {}


def count_numbers(text: str) -> int:
    return len(_NUMBER_RE.findall(text or ""))


class FinanceStoryPipeline:
    def __init__(
        self,
        index: PageIndex,
        runner: RoleRunner,
        profile: UserProfile | None = None,
        top_k: int = 8,
        max_thread_rounds: int = 5,
        max_writer_rounds: int = 5,
        searcher=None,
        **_legacy_kwargs,  # 旧参数（max_dialogue_rounds 等）兼容忽略
    ) -> None:
        self.index = index
        self.runner = runner
        self.profile = profile or UserProfile()
        self.top_k = top_k
        self.max_thread_rounds = max_thread_rounds
        self.max_writer_rounds = max_writer_rounds
        self.searcher = searcher

    def run(self, question: str, artifacts_dir: str | Path | None = None,
            on_event=None) -> PipelineResult:
        """失败时抛 PipelineError，partial 带已完成轮次/阶段/usage。"""
        self._progress: dict = {
            "last_stage": None, "last_round": None,
            "thread_rounds": [], "writer_rounds": [],
            "final_thread": None, "completed_stages": [],
            "usage_by_stage": {},
        }
        try:
            return self._run(question, artifacts_dir, on_event)
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(
                f"{type(exc).__name__}: {exc}",
                partial=self._partial_snapshot(),
            ) from exc

    def _partial_snapshot(self) -> dict:
        p = getattr(self, "_progress", {})
        final = p.get("final_thread")
        return {
            "last_stage": p.get("last_stage"),
            "last_round": p.get("last_round"),
            "thread_rounds": [r.model_dump(mode="json")
                              for r in p.get("thread_rounds", [])],
            "writer_rounds": [r.model_dump(mode="json")
                              for r in p.get("writer_rounds", [])],
            "final_thread": (final.model_dump(mode="json")
                             if final is not None else None),
            "completed_stages": list(p.get("completed_stages", [])),
            "usage": {**p.get("usage_by_stage", {}),
                      "total": dict(getattr(self.runner,
                                            "total_usage", {}) or {})},
        }

    def _run(self, question: str, artifacts_dir: str | Path | None = None,
             on_event=None) -> PipelineResult:
        def emit(type_: str, stage: str, **kw) -> None:
            self._progress["last_stage"] = stage
            if "round" in kw:
                self._progress["last_round"] = kw["round"]
            if type_ == "stage_done":
                self._progress["completed_stages"].append(
                    {"stage": stage, "round": kw.get("round"),
                     "output": kw.get("output")})
            if on_event:
                on_event({"type": type_, "stage": stage, **kw})

        def token_cb(stage: str, **kw):
            return lambda delta: emit("token", stage, delta=delta, **kw)

        usage_by_stage: dict[str, dict] = {}
        self._progress["usage_by_stage"] = usage_by_stage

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

        # 联网搜索（找线 agent 自决，失败不阻断）
        web_results = []
        if self.searcher is not None:
            before = usage_snapshot()
            queries = analyst_search_queries(self.runner, question, chunks)
            stage_usage("thread_finder", before)
            for q in queries:
                try:
                    results = self.searcher.search(q)
                except Exception as exc:
                    emit("search", "thread_finder", query=q,
                         error=str(exc), results=[])
                    continue
                web_results = (web_results + results)[:9]  # 上限防膨胀
                emit("search", "thread_finder", query=q, results=[
                    {"title": r.get("title", ""), "url": r.get("url", "")}
                    for r in results])

        # ---- 第一组：找线 ↔ 挑战者 ----
        thread_rounds: list[ThreadRound] = []
        self._progress["thread_rounds"] = thread_rounds
        final_thread: CandidateThread | None = None
        thread_stop = "max_rounds"
        for round_no in range(1, self.max_thread_rounds + 1):
            emit("stage_start", "thread_finder", round=round_no)
            before = usage_snapshot()
            try:
                found = finder_turn(
                    self.runner, question, chunks, thread_rounds,
                    on_token=token_cb("thread_finder", round=round_no),
                    web_results=web_results or None)
            except ValueError as exc:
                # 只兜空候选，坏 JSON 仍按原语义失败保留进度
                if "candidates" not in str(exc):
                    raise
                # 本轮找线重试耗尽仍无候选：前面轮次已有候选就不整任务失败，
                # 落到下面用最近一轮非空候选兜底；一轮都没有才抛。
                if any(r.candidates for r in thread_rounds):
                    break
                raise
            candidates = [CandidateThread.model_validate(c)
                          for c in found.get("candidates", [])][:3]
            finder_response = str(found.get("response", ""))
            emit("stage_done", "thread_finder", round=round_no,
                 output={"response": finder_response,
                         "candidates": [c.model_dump(mode="json")
                                        for c in candidates]},
                 usage=stage_usage("thread_finder", before))

            emit("stage_start", "challenger", round=round_no)
            before = usage_snapshot()
            verdict_data = challenger_turn(
                self.runner, question, chunks, candidates, thread_rounds,
                on_token=token_cb("challenger", round=round_no))
            attacks = [str(a) for a in verdict_data.get("attacks", [])]
            accepted = bool(verdict_data.get("accepted"))
            verdict = str(verdict_data.get("verdict", ""))
            proposed = verdict_data.get("final_thread")
            emit("stage_done", "challenger", round=round_no,
                 output={"attacks": attacks, "accepted": accepted,
                         "verdict": verdict,
                         "final_thread": proposed if accepted else None},
                 usage=stage_usage("challenger", before))
            thread_rounds.append(ThreadRound(
                round=round_no, candidates=candidates,
                finder_response=finder_response, attacks=attacks,
                accepted=accepted, verdict=verdict))
            if accepted and proposed:
                final_thread = CandidateThread.model_validate(proposed)
                thread_stop = "accepted"
                break
            if accepted and candidates:  # 认可但没给 final_thread：取首条
                final_thread = candidates[0]
                thread_stop = "accepted"
                break
        if final_thread is None:
            # 到最大轮数仍未认可：用最后一轮首条候选兜底，不让任务失败
            last = next((r.candidates for r in reversed(thread_rounds)
                         if r.candidates), [])
            if not last:
                raise RuntimeError("找线 agent 未提出任何候选主线")
            final_thread = last[0]
        final_thread.numbers = final_thread.numbers[:STORY_MAX_NUMBERS]
        self._progress["final_thread"] = final_thread

        # ---- 第二组：爆款写手 ↔ 小白 ----
        writer_rounds: list[WriterRound] = []
        self._progress["writer_rounds"] = writer_rounds
        writer_stop = "max_rounds"
        draft = ""
        for round_no in range(1, self.max_writer_rounds + 1):
            if round_no == 1:
                emit("stage_start", "writer", round=round_no)
                before = usage_snapshot()
                draft = writer_draft(
                    self.runner, final_thread,
                    on_token=token_cb("writer", round=round_no))
                emit("stage_done", "writer", round=round_no,
                     output={"draft": draft},
                     usage=stage_usage("writer", before))

            emit("stage_start", "lay", round=round_no)
            before = usage_snapshot()
            reaction = lay_react(
                self.runner, draft, on_token=token_cb("lay", round=round_no))
            emit("stage_done", "lay", round=round_no,
                 output={"reaction": reaction},
                 usage=stage_usage("lay", before))

            emit("stage_start", "writer_judge", round=round_no)
            before = usage_snapshot()
            judged = writer_judge(
                self.runner, final_thread, draft, reaction,
                char_count=len(draft), number_count=count_numbers(draft),
                on_token=token_cb("writer_judge", round=round_no))
            ratio = float(judged.get("understood_ratio") or 0)
            judgement = str(judged.get("judgement", ""))
            rewrite = str(judged.get("rewrite", "")).strip()
            form_ok = (STORY_MIN_CHARS <= len(draft) <= STORY_MAX_CHARS
                       and count_numbers(draft) <= STORY_MAX_NUMBERS)
            done = bool(judged.get("done")) and ratio >= 0.7 and form_ok
            emit("stage_done", "writer_judge", round=round_no,
                 output={"understood_ratio": ratio, "judgement": judgement,
                         "done": done},
                 usage=stage_usage("writer_judge", before))
            writer_rounds.append(WriterRound(
                round=round_no, draft=draft, lay_reaction=reaction,
                writer_judgement=judgement, understood_ratio=ratio))
            if done:
                writer_stop = "understood"
                break
            if round_no < self.max_writer_rounds:
                if not rewrite:
                    break  # 写手没给改写稿，保留当前稿收尾
                draft = rewrite
                emit("stage_start", "writer", round=round_no + 1)
                emit("token", "writer", round=round_no + 1, delta=draft)
                emit("stage_done", "writer", round=round_no + 1,
                     output={"draft": draft},
                     usage=stage_usage("writer", usage_snapshot()))

        story = Story(markdown=draft)
        total = usage_snapshot() or {"input_tokens": 0, "output_tokens": 0,
                                      "total_tokens": 0, "calls": 0}
        result = PipelineResult(
            question=question, final_thread=final_thread,
            thread_rounds=thread_rounds, thread_stop_reason=thread_stop,
            writer_rounds=writer_rounds, writer_stop_reason=writer_stop,
            story=story, usage={**usage_by_stage, "total": total},
        )
        if artifacts_dir:
            path = Path(artifacts_dir)
            path.mkdir(parents=True, exist_ok=True)
            (path / "pipeline.json").write_text(
                result.model_dump_json(indent=2), encoding="utf-8")
            (path / "story.md").write_text(story.markdown, encoding="utf-8")
        return result
