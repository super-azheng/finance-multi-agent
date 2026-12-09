"""联网搜索工具（Tavily）：给分析师查行业背景/公司动态。

key 只从环境变量 TAVILY_API_KEY 读（服务端复用沙盒后端已配置的
key，部署时注入容器 env），绝不落盘、不回显。无 key 时
from_env() 返回 None，流水线自动跳过联网。
"""
from __future__ import annotations

import os


class TavilySearcher:
    def __init__(self, api_key: str, timeout: float = 20.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "TavilySearcher | None":
        key = os.environ.get("TAVILY_API_KEY", "").strip()
        return cls(key) if key else None

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        import httpx

        resp = httpx.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"query": query, "max_results": max_results,
                  "search_depth": "basic"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return [
            {"title": r.get("title", ""), "url": r.get("url", ""),
             "content": (r.get("content") or "")[:600]}
            for r in resp.json().get("results", [])
        ]
