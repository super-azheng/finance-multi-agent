"""角色执行器：同一套角色 prompt，两种跑法。

- DirectRunner：直接调 ChatModel。测试和调试用，零框架开销。
- CrewAIRunner：每个角色是一次 CrewAI Agent+Task+Crew 执行，
  模型通过自定义 BaseLLM 接入同一 ChatModel（OpenAI 兼容接口，
  配置走环境变量）。流水线的循环（问答轮次、核查打回）由
  pipeline.py 控制，因为 CrewAI 的 sequential process 不支持
  「校验不过就带着反馈重跑上一步」这种条件回边；角色编排
  本身（人设、目标、任务描述）交给 CrewAI。
"""
from __future__ import annotations

import inspect
import os
from dataclasses import dataclass
from typing import Protocol

from .llm import ChatModel


@dataclass
class Role:
    name: str
    goal: str
    backstory: str
    system_prompt: str


class RoleRunner(Protocol):
    def run(self, role: Role, task: str, on_token=None,
            json_mode: bool = False) -> str: ...


def _accepts_json_mode(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "json_mode" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class DirectRunner:
    """累计 token 用量：total_usage 为全任务累计，模型不返回 usage 时为零。"""

    def __init__(self, model: ChatModel) -> None:
        self.model = model
        self.total_usage = {"input_tokens": 0, "output_tokens": 0,
                            "total_tokens": 0, "calls": 0}

    def run(self, role: Role, task: str, on_token=None,
            json_mode: bool = False) -> str:
        if hasattr(self.model, "last_usage"):
            self.model.last_usage = None
        stream = getattr(self.model, "chat_stream", None)
        if on_token is not None and stream is not None:
            kw = {"json_mode": json_mode} if _accepts_json_mode(stream) else {}
            text = stream(role.system_prompt, task, on_token, **kw)
        else:
            kw = ({"json_mode": json_mode}
                  if _accepts_json_mode(self.model.chat) else {})
            text = self.model.chat(role.system_prompt, task, **kw)
            if on_token is not None and text:
                on_token(text)
        usage = getattr(self.model, "last_usage", None) or {}
        for k in ("input_tokens", "output_tokens", "total_tokens"):
            self.total_usage[k] += int(usage.get(k) or 0)
        self.total_usage["calls"] += 1
        return text


class CrewAIRunner:
    def __init__(self, model: ChatModel) -> None:
        self.model = model

    def run(self, role: Role, task: str, on_token=None,
            json_mode: bool = False) -> str:
        os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
        from crewai import Agent, Crew, Process, Task
        from crewai.llms.base_llm import BaseLLM

        chat_model = self.model
        system_prompt = role.system_prompt

        class _ChatModelLLM(BaseLLM):
            def call(self, messages, tools=None, callbacks=None,
                     available_functions=None, from_task=None,
                     from_agent=None, response_model=None):
                # CrewAI 会拼自己的 system（人设）；我们用角色的
                # system_prompt 替换，保证两种 runner 行为一致
                user = "\n".join(
                    str(m.get("content", ""))
                    for m in messages
                    if m.get("role") != "system"
                )
                return chat_model.chat(system_prompt, user)

            def supports_function_calling(self) -> bool:
                return False

            def supports_stop_words(self) -> bool:
                return False

            def get_context_window_size(self) -> int:
                return 128000

        agent = Agent(
            role=role.name,
            goal=role.goal,
            backstory=role.backstory,
            llm=_ChatModelLLM(model="openai-compatible"),
            verbose=False,
        )
        crew_task = Task(
            description=task,
            expected_output="严格按任务要求输出，不要多余解释",
            agent=agent,
        )
        crew = Crew(
            agents=[agent], tasks=[crew_task],
            process=Process.sequential, verbose=False,
        )
        return crew.kickoff().raw
