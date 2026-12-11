"""多 Agent 流水线的结构化中间产物。

每一步的输出都落成 pydantic 模型并可序列化为 JSON：
调试时能看清是哪一步出了问题，评估时能对中间产物单独计分，
而不是只看最终故事对不对。
"""
from __future__ import annotations

import json
import re
from enum import Enum

from pydantic import BaseModel, Field


class Citation(BaseModel):
    doc_name: str
    page_num: int

    def format(self) -> str:
        return f"[{self.doc_name} p.{self.page_num}]"


class KeyPoint(BaseModel):
    """专业 Agent 的一条要点：结论 + 数字 + 出处，三者缺一不可。"""

    category: str = Field(description="key_number / yoy_change / management / risk")
    claim: str
    value: str = ""  # 关键数字原文，如 "$23.6 billion" / "12.5%"
    citation: Citation


class ProfessionalBrief(BaseModel):
    summary: str
    points: list[KeyPoint]


class QuestionCategory(str, Enum):
    TERM = "term"  # 术语不懂
    NUMBER_RELATION = "number_relation"  # 数字之间关系不懂
    SO_WHAT = "so_what"  # 对我意味着什么


class LayQuestion(BaseModel):
    category: QuestionCategory
    question: str
    related_claim: str = ""  # 针对哪条要点提问


class AnsweredQuestion(BaseModel):
    question: LayQuestion
    answer: str
    citations: list[Citation] = []


class DialogueRound(BaseModel):
    """一轮非专业↔专业对话：理解+提问 → 异议/判定+回答。"""

    round: int
    understanding: str = ""  # 非专业用自己的话复述的理解
    questions: list[LayQuestion] = []
    verdict: str = ""  # correct | partially_correct | wrong（专业对理解的判定）
    objections: list[str] = []  # 专业提出的异议/纠正
    answers: list[AnsweredQuestion] = []
    core_points_covered: bool = False  # 专业判定核心要点已搞清
    missing_core_points: list[str] = []


class LaySummary(BaseModel):
    """非专业对话结束后的口述总结，故事 Agent 的主要素材。"""

    summary: str
    understood_points: list[str] = []
    still_unclear: list[str] = []


# 最终回复硬约束（az 定）：一条核心主线挖深讲透，约 800-1000 字。
# 下限防写手又写得太短内容不够，上限防啰嗦。
STORY_MIN_CHARS = 800
STORY_MAX_CHARS = 1000
STORY_MAX_NUMBERS = 10


class Story(BaseModel):
    markdown: str

    def missing_sections(self) -> list[str]:
        # 旧分层结构已废弃，保留方法兼容既有调用方。
        return []


class VerificationResult(BaseModel):
    passed: bool
    mismatches: list[str] = []  # 故事中找不到证据支撑的数字
    checked_numbers: list[str] = []


class UserProfile(BaseModel):
    """用户知识画像：注入非专业 Agent 的 prompt，让提问贴合真实用户。"""

    persona: str = (
        "刚接受完九年义务教育、成绩不太好的高一学生，"
        "很多概念不熟，脑子一根筋，智力背景差、智力也一般"
    )
    known: list[str] = []
    unknown: list[str] = ["会计术语", "财报结构", "百分比背后的基数", "利润和现金的区别"]


class ThreadNumber(BaseModel):
    """支撑主线的一个数字：标签 + 人性化数值 + 出处（写手只能用这些）。"""

    label: str = ""
    value: str
    citation: Citation | None = None


class CandidateThread(BaseModel):
    """一条候选主线：不只一句话结论，要挖深到完整因果链。

    line 是主线本身；cause 是为什么会这样（因果链）；numbers 是
    证据链（最多 10 个互相支撑的数字/事实）；implication 是对公司
    意味着什么；watch_signal 是接下来看什么信号。旧数据只有
    line/numbers/why 也能读（新字段默认空）。
    """

    line: str
    numbers: list[ThreadNumber] = []
    why: str = ""
    cause: str = ""  # 为什么会这样：完整因果链，不是表面现象
    implication: str = ""  # 对公司意味着什么
    watch_signal: str = ""  # 接下来看什么信号


class ThreadRound(BaseModel):
    """找线↔挑战者一轮：候选主线 → 逐条攻击 → 是否认可只剩一条。"""

    round: int
    candidates: list[CandidateThread] = []
    finder_response: str = ""  # 找线对上一轮攻击的回应/修正说明
    attacks: list[str] = []
    accepted: bool = False
    verdict: str = ""


class WriterRound(BaseModel):
    """爆款写手↔小白一轮：稿子 → 小白反应 → 写手判断懂了几成。"""

    round: int
    draft: str
    lay_reaction: str = ""
    writer_judgement: str = ""
    understood_ratio: float = 0.0  # 写手估计小白懂了几成（0~1）


class PipelineResult(BaseModel):
    question: str
    # 新管线产物
    final_thread: CandidateThread | None = None
    thread_rounds: list[ThreadRound] = []
    thread_stop_reason: str = ""  # accepted | max_rounds
    writer_rounds: list[WriterRound] = []
    writer_stop_reason: str = ""  # understood | max_rounds
    story: Story
    usage: dict = {}  # 每阶段 token + total，见 pipeline
    # 旧六阶段兼容字段（新管线不再产出，历史数据可读）
    brief: ProfessionalBrief | None = None
    qa_rounds: list[list[AnsweredQuestion]] = []
    dialogue: list[DialogueRound] = []
    lay_summary: LaySummary | None = None
    dialogue_stop_reason: str = ""
    verification: VerificationResult | None = None
    rewrite_count: int = 0


def _balanced_object(text: str, start: int) -> str | None:
    """从 start 处的 { 起扫描配平的完整对象（跳过字符串内的括号）。"""
    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None  # 没配平（截断/引号没闭合），交给修复逻辑处理整段


def _json_candidates(text: str) -> list[str]:
    """按可信度列出候选 JSON 串。

    - 代码块优先（最后一个代码块最可信：推理独白后常把最终 JSON
      放进代码块）。
    - 文本以 { 开头：首个配平对象优先（保持既有语义）。
    - 散文/推理独白开头：最后一个配平对象优先，其次最大的配平
      对象，再其余配平对象（倒序）、截断的尾段。旧版只看前 5 个
      {，长推理里引用/示例的大括号会把真正的最终 JSON 挤出候选
      （2026-12-11 茅台找线失败形态之一）。
    扫描上限：{ 位置最多取首尾各 250 个，防超长文本平方级扫描。
    """
    out: list[str] = []
    fences = []
    for fence in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, re.S):
        body = fence.group(1).strip()
        if "{" in body:
            fences.append(body[body.find("{"):])
    out += list(reversed(fences))
    starts = [m.start() for m in re.finditer(r"\{", text)]
    if len(starts) > 500:
        starts = starts[:250] + starts[-250:]
    if starts:
        balanced = [(s, b) for s in starts
                    if (b := _balanced_object(text, s))]
        prose_first = not text.lstrip().startswith("{")
        if not prose_first:
            first_balanced = _balanced_object(text, starts[0])
            later_balanced = [b for _, b in balanced[1:]] \
                if first_balanced else [b for _, b in balanced]
            if first_balanced:
                out += [first_balanced, *later_balanced, text[starts[0]:]]
            else:
                out += [text[starts[0]:], *later_balanced]
        else:
            if balanced:
                # 只留顶层对象（不被其他配平对象包含的）：最终 JSON
                # 的内层候选对象起点更晚，不能误捞内层丢外层结构
                spans = [(s, s + len(b), b) for s, b in balanced]
                top = [b for s, e, b in spans
                       if not any(s2 <= s and e <= e2 and (s2, e2) != (s, e)
                                  for s2, e2, _ in spans)]
                largest = max(top, key=len)
                out += [top[-1], largest, *reversed(top)]
            # 尾部截断对象（最后一个 { 没配平）也给修复机会
            if not balanced or balanced[-1][0] != starts[-1]:
                out.append(text[starts[-1]:])
            out.append(text[starts[0]:])
    # 去重保序
    seen: set[str] = set()
    return [c for c in out if not (c in seen or seen.add(c))]


# 结构位置的中文/全角标点 → ASCII（字符串内容里的不碰）
_STRUCT_PUNCT = {"：": ":", "，": ",", "；": ",", "｛": "{", "｝": "}",
                 "［": "[", "］": "]", "、": ","}
_PY_LITERALS = {"True": "true", "False": "false", "None": "null"}


def _repair_json(s: str) -> str:
    """常见坏 JSON 的确定性修复一遍：中文结构标点、单/中文引号、
    尾逗号、裸键名、Python 字面量。只动结构位置，字符串内容原样保留。"""
    out: list[str] = []
    i, n = 0, len(s)
    prev_sig = ""  # 上一个结构位置的非空白字符
    while i < n:
        ch = s[i]
        if ch == '"':  # 双引号字符串：原样拷贝（含转义）
            j = i + 1
            while j < n:
                if s[j] == "\\":
                    j += 2
                    continue
                if s[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(s[i:j])
            prev_sig = '"'
            i = j
            continue
        if ch in "'“":  # 单引号/中文引号字符串 → 双引号
            closer = "'" if ch == "'" else "”"
            j = i + 1
            buf: list[str] = []
            while j < n and s[j] != closer:
                if s[j] == "\\" and j + 1 < n:
                    buf.append(s[j + 1])
                    j += 2
                else:
                    buf.append(s[j])
                    j += 1
            out.append(json.dumps("".join(buf), ensure_ascii=False))
            prev_sig = '"'
            i = j + 1
            continue
        if ch in _STRUCT_PUNCT:
            mapped = _STRUCT_PUNCT[ch]
            if mapped == ",":
                j = i + 1
                while j < n and s[j] in " \t\r\n":
                    j += 1
                if prev_sig in "{[," or (j < n and s[j] in "}]｝］"):
                    i += 1  # 多余逗号/中文尾逗号直接丢
                    continue
            out.append(mapped)
            prev_sig = mapped
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and s[j] in " \t\r\n":
                j += 1
            if j < n and s[j] in "}]":
                i += 1  # 尾逗号丢弃
                continue
            out.append(ch)
            prev_sig = ch
            i += 1
            continue
        if ch.isalpha() or ch == "_":  # 裸词：键名 / Python 字面量
            j = i
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            word = s[i:j]
            k = j
            while k < n and s[k] in " \t":
                k += 1
            if word in _PY_LITERALS and not (k < n and s[k] == ":"):
                out.append(_PY_LITERALS[word])
            elif prev_sig in "{," and k < n and s[k] in ":：":
                out.append(json.dumps(word))
            else:
                out.append(word)
            prev_sig = "x"
            i = j
            continue
        out.append(ch)
        if ch not in " \t\r\n":
            prev_sig = ch
        i += 1
    return "".join(out)


def _close_truncated(s: str) -> str:
    """补齐截断的 JSON：未闭合字符串补引号，未配平括号按栈补齐。"""
    stack: list[str] = []
    in_str = False
    escaped = False
    for ch in s:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    if in_str:
        s += '"'
    # 补括号前若以逗号/冒号结尾，先去掉悬空符号
    s = s.rstrip()
    while s and s[-1] in ",:":
        s = s[:-1].rstrip()
    return s + "".join(reversed(stack))


def _loads_with_fixes(s: str) -> dict:
    """json.loads，失败时按错误位置迭代修复（未转义引号/缺逗号/
    控制字符/非法转义/尾部多余数据/裸值），上限 25 次。"""
    for _ in range(25):
        try:
            data = json.loads(s)
        except json.JSONDecodeError as exc:
            pos, msg = exc.pos, exc.msg
            fixed = None
            if msg.startswith("Extra data"):
                fixed = s[:pos]  # 只取首个完整对象
            elif msg.startswith("Invalid control character"):
                esc = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}.get(s[pos], " ")
                fixed = s[:pos] + esc + s[pos + 1:]
            elif msg.startswith("Invalid \\escape"):
                fixed = s[:pos] + "\\" + s[pos:]  # \x → \\x 保留原文
            elif msg.startswith("Unterminated string"):
                fixed = _close_truncated(s)
            elif msg.startswith(("Expecting ',' delimiter",
                                 "Expecting ':' delimiter")):
                delim = "," if "','" in msg else ":"
                here = s[pos] if pos < len(s) else ""
                back = pos - 1
                while back >= 0 and s[back] in " \t\r\n":
                    back -= 1
                if here and here not in '"{}[]0123456789-tfn' \
                        and back >= 0 and s[back] == '"':
                    # 字符串内未转义引号让字符串提前结束：转义它，
                    # 下一轮再处理配对的那个
                    fixed = s[:back] + '\\"' + s[back + 1:]
                elif here:
                    fixed = s[:pos] + delim + s[pos:]  # 缺分隔符，补上
            elif msg.startswith("Expecting value"):
                # 裸值（如 {"a": 是}）：把到 ,/}/] 为止的词包成字符串
                end = pos
                while end < len(s) and s[end] not in ",}]":
                    end += 1
                token = s[pos:end].strip()
                if token and not token[0].isdigit():
                    fixed = (s[:pos] + json.dumps(token, ensure_ascii=False)
                             + s[end:])
            elif msg.startswith("Expecting property name"):
                # {"a": 1, } 尾逗号漏网或单引号键：再修一遍/删逗号
                back = pos - 1
                while back >= 0 and s[back] in " \t\r\n":
                    back -= 1
                if back >= 0 and s[back] == ",":
                    fixed = s[:back] + s[back + 1:]
            if fixed is None or fixed == s:
                raise
            s = fixed
            continue
        if not isinstance(data, dict):
            raise ValueError(f"模型输出不是 JSON 对象: {type(data).__name__}")
        return data
    raise ValueError("JSON 修复次数超限仍无法解析")


def extract_json(text: str) -> dict:
    """从模型输出里抽首个完整 JSON 对象，尽力容错后仍须 loads 成功。

    容忍：```json 代码块、前后散文、尾逗号、结构位置的中文标点
    （：，；）、单引号/中文引号、裸键名、True/False/None、字符串内
    未转义引号/裸换行/非法转义、缺逗号、截断未配平。修不好抛
    ValueError（调用方据此把错误回喂模型重试该步）。
    """
    text = (text or "").strip()
    if len(text) > 200_000:  # 修复算法对超长文本是平方级拷贝，防爆内存；32000 token 输出约≤13万字符，200k 留余量
        raise ValueError(f"模型输出异常过长（{len(text)} 字符），拒绝解析")
    if not text:
        raise ValueError("模型输出为空（0 字符），没有给出 JSON")
    candidates = _json_candidates(text)
    if not candidates:
        raise ValueError(f"模型输出中找不到 JSON: {text[:200]}")
    last_error: Exception | None = None
    for candidate in candidates:
        repaired = _repair_json(candidate)
        # 原样能解析最可信；其次确定性修复版（中文引号等先修对，
        # 免得迭代修复把裸值连引号一起包进字符串）；最后原文迭代修复
        attempts = [repaired, candidate, _close_truncated(repaired)]
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except ValueError as exc:
            last_error = exc
        for attempt in attempts:
            try:
                return _loads_with_fixes(attempt)
            except ValueError as exc:  # JSONDecodeError 也是 ValueError
                last_error = exc
    raise ValueError(
        f"模型输出 JSON 解析失败: {last_error}；原文节选: {text[:200]}"
    ) from last_error
