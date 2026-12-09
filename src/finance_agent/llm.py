"""OpenAI 兼容模型客户端。配置只从环境变量读，key 绝不进仓库。

环境变量：
- LLM_API_KEY   必填
- LLM_BASE_URL  默认 https://api.openai.com/v1
- LLM_MODEL     必填，如 deepseek-chat / gpt-4o-mini
"""
from __future__ import annotations

import os
from typing import Protocol


class ChatModel(Protocol):
    def chat(self, system: str, user: str) -> str: ...


class OpenAICompatibleModel:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.base_url = (
            base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "")
        self.timeout = timeout
        self.last_usage: dict | None = None
        if not self.api_key:
            raise RuntimeError("缺少环境变量 LLM_API_KEY")
        if not self.model:
            raise RuntimeError("缺少环境变量 LLM_MODEL")

    def chat(self, system: str, user: str) -> str:
        import httpx

        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        self.last_usage = _usage(data.get("usage"))
        return data["choices"][0]["message"]["content"]


    def chat_stream(self, system: str, user: str, on_token=None) -> str:
        """流式调用：逐 delta 回调 on_token，返回完整文本。"""
        import httpx
        import json as _json

        parts: list[str] = []
        with httpx.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=self.timeout,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = _json.loads(data)
                except Exception:
                    continue
                if chunk.get("usage"):
                    self.last_usage = _usage(chunk["usage"])
                choices = chunk.get("choices") or []
                delta = choices[0]["delta"].get("content") or "" if choices else ""
                if delta:
                    parts.append(delta)
                    if on_token:
                        on_token(delta)
        return "".join(parts)


def _usage(raw) -> dict | None:
    if not raw:
        return None
    return {
        "input_tokens": int(raw.get("prompt_tokens") or 0),
        "output_tokens": int(raw.get("completion_tokens") or 0),
        "total_tokens": int(raw.get("total_tokens") or 0),
    }
