"""财报多 Agent HTTP 服务：异步任务 + 增量事件流，供前端实时视图。

- POST /tasks {code, year, endpoint, model, api_key}
  -> {task_id}；只需选公司/年报，问题可选（缺省「帮我理解这家公司的表现」，
  known/unknown 兼容旧客户端可传可不传）。后台线程跑两组对话循环流水线
  （找线↔挑战者、爆款写手↔小白），模型配置只在内存用，不落盘、不进日志、不回显。
- POST /uploads {filename, pdf_base64} -> {code, name, year, uploaded}
  手动上传年报 PDF：校验大小/格式/可解析文本后入库到数据目录，
  之后出现在 GET /companies 列表里，可直接选它建任务。
- GET /tasks/current -> {current_task: {task_id, code, company, year,
  question, started_at, status} | null}
  当前正在跑的任务（串行化同时至多一个）；无任务时 current_task 为 null。
  前端提交时连接被重置/刷新页面后，靠它接回正在跑的任务继续轮询事件。
- GET /tasks/{id}/events?after=N -> {status, events:[{seq,ts,type,stage,...}], partial}
  事件 type: task_start/stage_start/token/stage_done/task_done/task_error。
  失败时 task_error 与响应 partial 带已完成轮次/阶段，partial_events 带
  失败前的非 token 事件，前端可保存展示失败进度（新增字段，向后兼容）。
- GET /companies -> 本地已有年报的公司清单
- GET /health

鉴权：环境变量 FINANCE_TOKEN 设置时要求 Bearer；数据目录
FINANCE_DATA_DIR（默认仓库 data/），端口 FINANCE_PORT（默认 8770）。
零框架依赖（stdlib http.server），部署镜像只需 pypdf/pydantic/httpx。
"""
from __future__ import annotations

import base64
import gc
import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(os.environ.get("FINANCE_DATA_DIR", ROOT / "data"))
TOKEN = os.environ.get("FINANCE_TOKEN", "")
PORT = int(os.environ.get("FINANCE_PORT", "8770"))

COMPANY_NAMES = {
    "601398": "工商银行", "600519": "贵州茅台",
    "601088": "中国神华", "003032": "传智教育",
}

DEFAULT_QUESTION = "帮我理解这家公司的表现"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024  # 30MB，年报 PDF 一般远小于此

# ---- 内存护栏（2026-12-10 OOM 教训：云主机仅 1.9GB，进程曾涨到
# 1.5GB 被内核杀掉）----
# 根因组合：模型输出无上限 + token 事件逐 delta 全量驻留 + 任务/索引
# 缓存永不清理 + 任务可并发。以下上限与 llm.MAX_TOKENS 一起兜底。
MAX_INDEX_CACHE = 2      # 索引 LRU：最多驻留 2 份年报索引
MAX_FINISHED_TASKS = 5   # 已结束任务最多保留 5 个（含结果/事件）
MAX_EVENTS_PER_TASK = 4000  # 单任务事件上限，超了丢最旧 token 事件

_tasks: "OrderedDict[str, dict]" = OrderedDict()
_lock = threading.Lock()
_index_cache: "OrderedDict[str, object]" = OrderedDict()
_running_task_id: str | None = None  # 串行化：同时只跑一个分析任务


def _rss_mb() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def list_companies() -> list[dict]:
    out = []
    reports = DATA_DIR / "ashare" / "reports"
    if reports.exists():
        for code_dir in sorted(reports.iterdir()):
            years = sorted(
                int(y.name) for y in code_dir.iterdir()
                if y.is_dir() and (y / "annual.pdf").exists()
            )
            if years:
                name = COMPANY_NAMES.get(code_dir.name, code_dir.name)
                uploaded = False
                meta_file = code_dir / "meta.json"
                if meta_file.exists():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        name = meta.get("name") or name
                        uploaded = bool(meta.get("uploaded"))
                    except (ValueError, OSError):
                        pass
                out.append({"code": code_dir.name, "name": name,
                            "years": years, "uploaded": uploaded})
    return out


def _identify_report(filename: str, pages: list[str]) -> tuple[str, int | None]:
    """从文件名/前几页文本尽量识别公司名与年报年份，识别不了用文件名。"""
    stem = Path(filename or "").stem.strip()
    head = "\n".join(pages[:3])
    year = None
    for src in (stem, head):
        m = re.search(r"(20\d{2})\s*年(?:年度报告|度报告|年报|报告)", src)
        if m:
            year = int(m.group(1))
            break
    if year is None:
        m = re.search(r"(20\d{2})", stem)
        if m:
            year = int(m.group(1))
    name = ""
    m = re.search(r"公司名称[：:\s]*([^\n，。；]{2,30})", head)
    if m:
        name = m.group(1).strip()
    if not name:
        m = re.search(r"([\u4e00-\u9fffA-Za-z0-9]{2,20}(?:股份有限公司|有限公司|集团))", head)
        if m:
            name = m.group(1).strip()
    if not name:
        # 文件名去掉年份/报告类后缀当公司名
        name = re.sub(r"20\d{2}.*$", "", stem).strip(" _-") or stem or "上传的年报"
    return name, year


def save_upload(filename: str, data: bytes) -> dict:
    """校验并入库上传的年报 PDF，返回 {code,name,year,uploaded}。

    入库位置 reports/upload-<sha256前10位>/<year>/annual.pdf + meta.json，
    同一份文件重复上传直接复用（内容哈希去重，不覆盖已有公司年报）。
    校验失败抛 ValueError（人话信息，前端直接展示）。
    """
    if not data:
        raise ValueError("文件是空的，请重新选择 PDF")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"PDF 太大了（{len(data) / 1024 / 1024:.1f}MB），上限 30MB")
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise ValueError("这不是 PDF 文件，请上传年报 PDF")
    from .ashare_index import extract_pages

    try:
        pages = extract_pages(data)
    except Exception:
        raise ValueError("PDF 解析失败，文件可能损坏或加密，换一份试试")
    if not any(p.strip() for p in pages):
        raise ValueError("PDF 里提取不到文字（可能是扫描图片版），暂时读不了")
    name, year = _identify_report(filename, pages)
    if year is None:
        import datetime
        year = datetime.date.today().year - 1
    digest = hashlib.sha256(data).hexdigest()
    code = f"upload-{digest[:10]}"
    dest_dir = DATA_DIR / "ashare" / "reports" / code
    dest = dest_dir / str(year) / "annual.pdf"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".pdf.part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        (dest_dir / "meta.json").write_text(
            json.dumps({"name": name, "uploaded": True,
                        "filename": Path(filename or "").name,
                        "sha256": digest, "pages": len(pages)},
                       ensure_ascii=False), encoding="utf-8")
    page_count = len(pages)
    del pages, data  # 上传的 PDF 字节/全文及时释放
    gc.collect()
    return {"code": code, "name": name, "year": year, "uploaded": True,
            "pages": page_count}



def _build_index(code: str, year: int):
    from .ashare_index import AShareIndex
    from .storage import report_key

    pdf = DATA_DIR / "ashare" / "reports" / report_key(code, year, "annual")
    if not pdf.exists():
        raise FileNotFoundError(
            f"本地没有 {code} {year} 年报，先下载: "
            f"python scripts/ashare.py download --codes {code} --year {year}")
    return AShareIndex.from_pdf(f"{code}_{year}_annual", pdf)


def _get_index(code: str, year: int):
    """索引 LRU 缓存：最多驻留 MAX_INDEX_CACHE 份，淘汰最旧并回收。"""
    key = f"{code}_{year}"
    with _lock:
        cached = _index_cache.get(key)
        if cached is not None:
            _index_cache.move_to_end(key)
            return cached
    index = _build_index(code, year)  # 建索引不持锁，避免堵事件轮询
    with _lock:
        _index_cache[key] = index
        _index_cache.move_to_end(key)
        while len(_index_cache) > MAX_INDEX_CACHE:
            _index_cache.popitem(last=False)
    gc.collect()
    return index


def _emit(task: dict, event: dict) -> None:
    with _lock:
        task["next_seq"] = task.get("next_seq", 0) + 1
        event = {"seq": task["next_seq"], "ts": time.time(), **event}
        task["events"].append(event)
        # 事件上限：token delta 是大头，超限丢最旧 token 事件
        # （stage_done 带完整产出，丢 token 不丢结果；seq 不回退）
        if len(task["events"]) > MAX_EVENTS_PER_TASK:
            kept, dropped = [], 0
            excess = len(task["events"]) - MAX_EVENTS_PER_TASK
            for e in task["events"]:
                if dropped < excess and e.get("type") == "token":
                    dropped += 1
                    continue
                kept.append(e)
            task["events"] = kept


def _compact_task(task: dict) -> None:
    """任务结束：丢掉全部 token 事件（结果在 task_done/partial 里），
    只留阶段事件，长期驻留体积降到 KB 级。"""
    with _lock:
        task["events"] = [e for e in task["events"]
                          if e.get("type") != "token"]


def _evict_finished_tasks() -> None:
    with _lock:
        finished = [tid for tid, tk in _tasks.items()
                    if tk.get("status") in ("done", "error")]
        for tid in finished[:-MAX_FINISHED_TASKS] if len(finished) > MAX_FINISHED_TASKS else []:
            del _tasks[tid]


def _company_name(code: str) -> str:
    return next((c["name"] for c in list_companies()
                 if c["code"] == code), code)


def _task_meta(task_id: str, body: dict) -> dict:
    """任务元信息（建任务时即存）：当前任务查询/409 接回靠它，
    不等 task_start 事件。只存展示字段，绝不存 api_key 等配置。"""
    code = str(body.get("code", "")).strip()
    try:
        year = int(body.get("year", 2025))
    except (TypeError, ValueError):
        year = body.get("year")
    return {
        "task_id": task_id,
        "code": code,
        "company": _company_name(code) if code else "",
        "year": year,
        "question": str(body.get("question", "")).strip() or DEFAULT_QUESTION,
        "started_at": time.time(),
        "status": "running",
    }


def _current_task_info() -> dict | None:
    """当前 running 任务的元信息副本；无任务返回 None。"""
    with _lock:
        task_id = _running_task_id
        task = _tasks.get(task_id) if task_id else None
        if not task_id or not task or task.get("status") != "running":
            return None
        meta = dict(task.get("meta") or {})
    meta.setdefault("task_id", task_id)
    meta["status"] = "running"
    return meta


def _finish_task(task_id: str) -> None:
    """任务收尾：释放串行锁、压缩事件、淘汰旧任务、回收内存。"""
    global _running_task_id
    task = _tasks.get(task_id)
    if task is not None:
        _compact_task(task)
    with _lock:
        if _running_task_id == task_id:
            _running_task_id = None
    _evict_finished_tasks()
    gc.collect()


def _run_task(task_id: str, body: dict) -> None:
    task = _tasks[task_id]
    try:
        from .llm import OpenAICompatibleModel
        from .pipeline import FinanceStoryPipeline
        from .runner import DirectRunner
        from .schemas import UserProfile

        code = str(body.get("code", "")).strip()
        year = int(body.get("year", 2025))
        question = str(body.get("question", "")).strip() or DEFAULT_QUESTION
        if not code:
            raise ValueError("请先选择公司年报")
        # endpoint 兼容两种填法：https://api.deepseek.com 或 .../v1
        endpoint = str(body.get("endpoint") or "https://api.deepseek.com").rstrip("/")
        if not endpoint.endswith("/v1"):
            endpoint += "/v1"
        model = OpenAICompatibleModel(
            api_key=str(body.get("api_key", "")),
            base_url=endpoint,
            model=str(body.get("model") or "deepseek-chat"),
            timeout=300.0,
        )
        _emit(task, {"type": "task_start", "code": code, "year": year,
                     "question": question,
                     "company": next(
                         (c["name"] for c in list_companies()
                          if c["code"] == code), code)})
        index = _get_index(code, year)
        profile = UserProfile(
            known=[s for s in str(body.get("known", "")).split(",") if s.strip()],
            unknown=[s for s in str(body.get("unknown", "会计术语,财报结构")).split(",")
                     if s.strip()],
        )
        from .websearch import TavilySearcher

        pipeline = FinanceStoryPipeline(
            index, DirectRunner(model), profile,
            searcher=TavilySearcher.from_env())
        result = pipeline.run(question, on_event=lambda e: _emit(task, e))
        task["status"] = "done"
        _emit(task, {"type": "task_done",
                     "result": result.model_dump(mode="json")})
    except Exception as exc:  # noqa: BLE001 - 错误回给前端展示
        _fail_task(task, exc)
    finally:
        body.pop("api_key", None)  # key 用完即清，不随任务驻留
        _finish_task(task_id)


def _fail_task(task: dict, exc: Exception) -> None:
    """任务失败：task_error 带 partial（已完成轮次/阶段）与
    partial_events（失败前的非 token 事件），前端可保存展示进度；
    status 响应也带 partial。旧字段 error/status 不变，向后兼容。"""
    partial = getattr(exc, "partial", None) or {}
    with _lock:
        partial_events = [e for e in task["events"]
                          if e.get("type") != "token"]
    task["status"] = "error"
    task["partial"] = partial
    _emit(task, {"type": "task_error",
                 "error": f"{type(exc).__name__}: {exc}",
                 "partial": partial,
                 "partial_events": partial_events})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 不打日志，避免任何敏感信息落盘
        pass

    def _send(self, code: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authed(self) -> bool:
        return not TOKEN or self.headers.get("Authorization") == f"Bearer {TOKEN}"

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/health":
            return self._send(200, {"ok": True, "companies": len(list_companies()),
                                        "rss_mb": _rss_mb()})
        if not self._authed():
            return self._send(401, {"error": "unauthorized"})
        if url.path == "/companies":
            return self._send(200, {"companies": list_companies()})
        if url.path == "/tasks/current":
            return self._send(200, {"current_task": _current_task_info()})
        if url.path.startswith("/tasks/") and url.path.endswith("/events"):
            task_id = url.path.split("/")[2]
            task = _tasks.get(task_id)
            if not task:
                return self._send(404, {"error": "task not found"})
            after = int(parse_qs(url.query).get("after", ["0"])[0])
            with _lock:
                events = [e for e in task["events"] if e["seq"] > after]
            return self._send(200, {"status": task["status"],
                                    "events": events,
                                    "partial": task.get("partial")})
        return self._send(404, {"error": "not found"})

    def _send_busy(self) -> None:
        """409 带上正在跑的任务，前端可直接接回轮询，不必干等。"""
        current = _current_task_info()
        info = current or {}
        return self._send(409, {
            "error": "已有分析任务在跑，等它完成后再开始"
                     "（同时只跑一个，避免把服务器内存撑爆）",
            "current_task": current,
            "task_id": info.get("task_id"),
            "code": info.get("code"),
            "company": info.get("company"),
            "year": info.get("year"),
        })

    def do_POST(self):
        url = urlparse(self.path)
        if not self._authed():
            return self._send(401, {"error": "unauthorized"})
        if url.path not in ("/tasks", "/uploads"):
            return self._send(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", 0))
        # base64 膨胀约 4/3，给上传留足但防超大请求体
        if length > MAX_UPLOAD_BYTES * 2:
            return self._send(413, {"error": "PDF 太大了，上限 30MB"})
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "invalid json"})
        if url.path == "/uploads":
            try:
                data = base64.b64decode(
                    str(body.get("pdf_base64", "")), validate=True)
            except Exception:
                return self._send(400, {"error": "文件数据损坏，请重新上传"})
            try:
                info = save_upload(str(body.get("filename", "")), data)
            except ValueError as exc:
                return self._send(400, {"error": str(exc)})
            return self._send(201, info)
        global _running_task_id
        task_id = uuid.uuid4().hex[:16]
        meta = _task_meta(task_id, body)  # 扫公司目录，不持锁
        with _lock:
            if _running_task_id is not None:
                task_id = None
            else:
                _running_task_id = task_id
                _tasks[task_id] = {"status": "running", "events": [],
                                   "next_seq": 0, "meta": meta}
        if task_id is None:
            return self._send_busy()
        threading.Thread(target=_run_task, args=(task_id, body),
                         daemon=True).start()
        return self._send(202, {"task_id": task_id})


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"finance-agent server on :{PORT}, data={DATA_DIR}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
