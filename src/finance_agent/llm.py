"""OpenAI 兼容模型客户端。配置只从环境变量读，key 绝不进仓库。

环境变量：
- LLM_API_KEY   必填
- LLM_BASE_URL  默认 https://api.openai.com/v1
- LLM_MODEL     必填，如 deepseek-chat / gpt-4o-mini
"""
from __future__ import annotations

import os
import sys
from typing import Protocol

# 内存护栏（2026-12-10 OOM 教训：云主机仅 1.9GB）：单次模型输出
# 必须有硬上限。正常角色输出（JSON 主线/400 字短文）远小于此；
# 模型一旦复读/失控生成，无上限流式累积会把进程撑到 GB 级被 OOM kill。
# 8000 而非 4000：推理型模型（deepseek-flash 等）思考 token 也计入
# max_tokens，4000 会被推理吃光、content 为空（2026-12-10 找线
# 三次输出为空、报「找不到 JSON:」即此形态）。字符上限仍兜底内存。
MAX_TOKENS = 8000
MAX_OUTPUT_CHARS = 60_000


class ChatModel(Protocol):
    def chat(self, system: str, user: str) -> str: ...


class OpenAICompatibleModel:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 180.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.base_url = (
            base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "")
        self.timeout = timeout
        self.last_usage: dict | None = None
        # 最近一次调用诊断（空输出排查用，不含 key/正文）
        self.last_finish_reason: str | None = None
        self.last_reasoning_chars = 0
        self._json_mode_ok = True  # 端点拒绝 response_format 后记住，不再试
        self._thinking_ok = True  # 端点拒绝 thinking 参数后记住，不再试
        if not self.api_key:
            raise RuntimeError("缺少环境变量 LLM_API_KEY")
        if not self.model:
            raise RuntimeError("缺少环境变量 LLM_MODEL")

    def _payload(self, system: str, user: str, json_mode: bool,
                 stream: bool) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
        }
        if json_mode and self._json_mode_ok:
            # 强制合法 JSON 对象输出（DeepSeek/OpenAI 均支持）；
            # prompt 里已有「只输出 JSON」字样，满足其前置要求
            payload["response_format"] = {"type": "json_object"}
        if json_mode and self._thinking_ok:
            # JSON 角色关思考：deepseek-flash 默认 thinking=high，
            # 推理 token 计入 max_tokens，找线/挑战者证据量大时
            # 推理独白能吃光 8000 上限、content 为空、finish=length
            # （2026-12-10/11 两次找线失败均为此形态，json mode
            # 本身未被端点拒绝）。DeepSeek 官方参数：
            # thinking.type=disabled / reasoning_effort=none。
            payload["thinking"] = {"type": "disabled"}
            payload["reasoning_effort"] = "none"
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _downgrade(self, json_mode: bool) -> bool:
        """400/422 时逐级剥掉可选参数重试：先 thinking（非 OpenAI
        标准参数，最可能被其他兼容端点拒），再 response_format。
        返回是否还有可剥参数（True=应重试）。剥掉的记住不再试。"""
        if not json_mode:
            return False
        if self._thinking_ok:
            self._thinking_ok = False
            print("[llm] endpoint rejected request, retry without "
                  "thinking params", file=sys.stderr, flush=True)
            return True
        if self._json_mode_ok:
            self._json_mode_ok = False
            print("[llm] endpoint rejected request, retry without "
                  "response_format", file=sys.stderr, flush=True)
            return True
        return False

    def _note_empty(self, content: str, reasoning: str) -> str:
        """content 为空时留诊断日志；JSON 模式下推理文本兜底返回
        （个别模型把 JSON 写进 reasoning_content），供 extract_json 捞。"""
        self.last_reasoning_chars = len(reasoning or "")
        if (content or "").strip():
            return content
        print(f"[llm] empty content: model={self.model} "
              f"finish_reason={self.last_finish_reason} "
              f"reasoning_chars={self.last_reasoning_chars} "
              f"usage={self.last_usage}", file=sys.stderr, flush=True)
        return reasoning or ""

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        import httpx

        for attempt in (1, 2, 3):
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=self._payload(system, user, json_mode, stream=False),
                timeout=self.timeout,
            )
            if resp.status_code in (400, 422) and self._downgrade(json_mode):
                continue
            resp.raise_for_status()
            break
        data = resp.json()
        self.last_usage = _usage(data.get("usage"))
        choice = (data.get("choices") or [{}])[0]
        self.last_finish_reason = choice.get("finish_reason")
        message = choice.get("message") or {}
        content = (message.get("content") or "")[:MAX_OUTPUT_CHARS]
        if json_mode and not content.strip():
            content = self._note_empty(
                content, (message.get("reasoning_content") or "")
                [:MAX_OUTPUT_CHARS])
        elif not content.strip():
            self._note_empty(content, message.get("reasoning_content") or "")
            content = ""
        return content

    def chat_stream(self, system: str, user: str, on_token=None,
                    json_mode: bool = False) -> str:
        """流式调用：逐 delta 回调 on_token，返回完整文本。"""
        import httpx
        import json as _json

        parts: list[str] = []
        reasoning_parts: list[str] = []
        total_chars = 0
        for attempt in (1, 2, 3):
            parts, reasoning_parts, total_chars = [], [], 0
            with httpx.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=self._payload(system, user, json_mode, stream=True),
                timeout=self.timeout,
            ) as resp:
                if (resp.status_code in (400, 422)
                        and self._downgrade(json_mode)):
                    resp.read()
                    continue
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
                    if not choices:
                        continue
                    if choices[0].get("finish_reason"):
                        self.last_finish_reason = choices[0]["finish_reason"]
                    delta_obj = choices[0].get("delta") or {}
                    reasoning = delta_obj.get("reasoning_content") or ""
                    if reasoning and total_chars <= MAX_OUTPUT_CHARS:
                        reasoning_parts.append(reasoning)
                    delta = delta_obj.get("content") or ""
                    if delta:
                        total_chars += len(delta)
                        if total_chars > MAX_OUTPUT_CHARS:
                            raise RuntimeError(
                                "模型输出异常过长，已中断这一步（防内存溢出），"
                                "请重试")
                        parts.append(delta)
                        if on_token:
                            on_token(delta)
            break
        content = "".join(parts)
        if not content.strip():
            fallback = self._note_empty(content, "".join(reasoning_parts))
            # 非 JSON 角色（写手/小白）不能拿推理文本当正文
            return fallback if json_mode else ""
        self.last_reasoning_chars = sum(len(p) for p in reasoning_parts)
        return content


def _usage(raw) -> dict | None:
    if not raw:
        return None
    return {
        "input_tokens": int(raw.get("prompt_tokens") or 0),
        "output_tokens": int(raw.get("completion_tokens") or 0),
        "total_tokens": int(raw.get("total_tokens") or 0),
    }
