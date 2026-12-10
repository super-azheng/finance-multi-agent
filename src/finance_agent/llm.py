"""OpenAI 兼容模型客户端。配置只从环境变量读，key 绝不进仓库。

环境变量：
- LLM_API_KEY   必填
- LLM_BASE_URL  默认 https://api.openai.com/v1
- LLM_MODEL     必填，如 deepseek-chat / gpt-4o-mini
"""
from __future__ import annotations

import os
from typing import Protocol

# 内存护栏（2026-12-10 OOM 教训：云主机仅 1.9GB）：单次模型输出
# 必须有硬上限。正常角色输出（JSON 主线/400 字短文）远小于此；
# 模型一旦复读/失控生成，无上限流式累积会把进程撑到 GB 级被 OOM kill。
MAX_TOKENS = 4000
MAX_OUTPUT_CHARS = 60_000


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
                "max_tokens": MAX_TOKENS,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        self.last_usage = _usage(data.get("usage"))
        return (data["choices"][0]["message"]["content"] or "")[:MAX_OUTPUT_CHARS]


    def chat_stream(self, system: str, user: str, on_token=None) -> str:
        """流式调用：逐 delta 回调 on_token，返回完整文本。"""
        import httpx
        import json as _json

        parts: list[str] = []
        total_chars = 0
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
                "max_tokens": MAX_TOKENS,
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
                    total_chars += len(delta)
                    if total_chars > MAX_OUTPUT_CHARS:
                        raise RuntimeError(
                            "模型输出异常过长，已中断这一步（防内存溢出），"
                            "请重试")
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
