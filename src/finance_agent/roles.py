"""四个角色的定义与单步执行。

设计动机是费曼学习法：专业 Agent 讲一遍，非专业 Agent 听不懂
就提问，提问暴露真正的理解难点，讲故事 Agent 按提问的详略
编织最终内容，核查保证数字不被故事带偏。
"""
from __future__ import annotations

import json

from .evaluate import format_citation
from .index import RetrievedChunk
from .runner import Role, RoleRunner
from .schemas import (
    AnsweredQuestion,
    Citation,
    LayQuestion,
    ProfessionalBrief,
    Story,
    UserProfile,
    extract_json,
)

PROFESSIONAL = Role(
    name="专业财报分析师",
    goal="从财报证据中提炼带出处引用的结构化要点，并用大白话回答外行提问",
    backstory="十年投研经验，数字必带出处，不确定的绝不编造",
    system_prompt=(
        "你是一名专业财报分析师。只能依据提供的证据片段发言，"
        "每个数字必须带 [DOC_NAME p.PAGE] 格式引用，DOC_NAME 和 PAGE "
        "照抄证据片段的标题。证据里没有的不要编造。"
    ),
)

STORYTELLER = Role(
    name="讲故事的编辑",
    goal="把财报要点和问答编织成非专业读者能读下去的故事",
    backstory="财经专栏作者，擅长把复杂财报讲成人话，但从不改数字",
    system_prompt=(
        "你是一名财经专栏作者。把材料写成中文故事，引用原样保留，"
        "绝不新增数字。金额数字必须人性化：>=1亿元写成 X.XX亿元，"
        ">=1万元写成 X.XX万元（四舍五入保留两位小数），不要写全精度"
        "原始金额如 379,371,427.41元；百分比和比率原样保留。"
        "被提问到的点展开讲，没被问到的一笔带过。"
    ),
)


def lay_role(profile: UserProfile) -> Role:
    known = "、".join(profile.known) or "无特别背景"
    unknown = "、".join(profile.unknown) or "无"
    return Role(
        name="非专业读者",
        goal="读专业要点，指出自己看不懂的地方并提问",
        backstory=f"你是{profile.persona}。你懂：{known}。你不懂：{unknown}。",
        system_prompt=(
            f"你是{profile.persona}。你懂：{known}。你不懂：{unknown}。"
            "读下面的财报要点，只问三类问题："
            "term（术语不懂）、number_relation（数字之间关系不懂）、"
            "so_what（这对我意味着什么不懂）。"
            "不要问教科书式问题，只问你读这份材料时真正卡住的地方。"
            "如果都看懂了，返回空问题列表。"
        ),
    )


def _excerpts(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"{format_citation(c.doc_name, c.page_num)}\n{c.text}" for c in chunks
    )


def professional_brief(
    runner: RoleRunner, question: str, chunks: list[RetrievedChunk], on_token=None
) -> ProfessionalBrief:
    task = f"""证据片段：
{_excerpts(chunks)}

用户问题：{question}

提炼结构化要点，只输出 JSON：
{{"summary": "一句话概括",
  "points": [{{"category": "key_number|yoy_change|management|risk",
               "claim": "要点结论",
               "value": "关键数字原文，如 $23.6 billion",
               "citation": {{"doc_name": "证据标题里的 DOC_NAME", "page_num": 页码}}}}]}}
要求：覆盖关键数字、同比变化、管理层说法、风险；每条要点必须有 citation。"""
    return ProfessionalBrief.model_validate(extract_json(runner.run(PROFESSIONAL, task, on_token)))


def lay_questions(
    runner: RoleRunner,
    profile: UserProfile,
    brief: ProfessionalBrief,
    previous_qa: list[AnsweredQuestion],
    on_token=None,
) -> list[LayQuestion]:
    history = ""
    if previous_qa:
        history = "\n\n你之前问过并已得到回答：\n" + "\n".join(
            f"- 问：{qa.question.question}\n  答：{qa.answer}" for qa in previous_qa
        )
    task = f"""专业要点：
{brief.model_dump_json(indent=2)}{history}

输出你仍不懂的问题，只输出 JSON：
{{"questions": [{{"category": "term|number_relation|so_what",
                  "question": "你的问题",
                  "related_claim": "针对哪条要点"}}]}}
最多 5 个问题；都看懂了就输出 {{"questions": []}}。"""
    data = extract_json(runner.run(lay_role(profile), task, on_token))
    return [LayQuestion.model_validate(q) for q in data.get("questions", [])]


def professional_answers(
    runner: RoleRunner,
    questions: list[LayQuestion],
    brief: ProfessionalBrief,
    chunks: list[RetrievedChunk],
    on_token=None,
) -> list[AnsweredQuestion]:
    task = f"""证据片段：
{_excerpts(chunks)}

专业要点：
{brief.model_dump_json(indent=2)}

非专业读者的问题：
{json.dumps([q.model_dump() for q in questions], ensure_ascii=False, indent=2)}

逐个用大白话回答，数字必须带 [DOC_NAME p.PAGE] 引用。只输出 JSON：
{{"answers": [{{"answer": "回答", "citations": [{{"doc_name": "...", "page_num": 页码}}]}}]}}
answers 顺序与问题一一对应，共 {len(questions)} 条。"""
    data = extract_json(runner.run(PROFESSIONAL, task, on_token))
    answers = data.get("answers", [])
    result = []
    for i, question in enumerate(questions):
        item = answers[i] if i < len(answers) else {}
        result.append(
            AnsweredQuestion(
                question=question,
                answer=item.get("answer", ""),
                citations=[Citation.model_validate(c) for c in item.get("citations", [])],
            )
        )
    return result


def tell_story(
    runner: RoleRunner,
    question: str,
    brief: ProfessionalBrief,
    qa: list[AnsweredQuestion],
    feedback: str = "",
    on_token=None,
) -> Story:
    qa_text = "\n".join(
        f"- [{qa.question.category.value}] 问：{qa.question.question}\n  答：{qa.answer}"
        for qa in qa
    ) or "（无提问）"
    feedback_text = f"\n\n上一稿核查未通过，必须修正：{feedback}" if feedback else ""
    task = f"""用户问题：{question}

专业要点：
{brief.model_dump_json(indent=2)}

非专业读者的提问与回答（被问到的点展开讲，没问到的一笔带过）：
{qa_text}{feedback_text}

写最终故事，中文 Markdown，固定结构（标题原样保留）：
## 一句话结论
## 发生了什么
## 为什么重要
## 风险
## 下季度关注点
引用原样保留，不得新增数字；金额按系统要求换算成亿元/万元（两位小数）。"""
    return Story(markdown=runner.run(STORYTELLER, task, on_token).strip())
