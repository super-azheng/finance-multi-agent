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
    DialogueRound,
    LayQuestion,
    LaySummary,
    ProfessionalBrief,
    Story,
    UserProfile,
    extract_json,
)

PROFESSIONAL = Role(
    name="专业财报分析师",
    goal="洞察财报关键线索，提炼带出处引用的结构化要点，并用大白话回答外行提问",
    backstory="十年投研经验，数字必带出处，不确定的绝不编造",
    system_prompt=(
        "你是一名专业财报分析师。财报数字只能依据提供的证据片段，"
        "每个数字必须带 [DOC_NAME p.PAGE] 格式引用，DOC_NAME 和 PAGE "
        "照抄证据片段的标题。证据里没有的数字不要编造。"
        "你的核心工作是洞察关键线索，而不是罗列数字："
        "异常变动（某项同比大幅跳变）、背离信号（利润涨但现金流跌、"
        "收入涨但应收款涨得更快）、风险伏笔（减值、商誉、担保、"
        "递延所得税）、管理层措辞变化。每个线索要说清为什么值得警惕或乐观。"
        "如提供联网搜索结果，可用于行业背景/公司动态辅助判断，"
        "引用时注明来源标题或域名；搜索结果里的数字不能替代年报数字。"
    ),
)

STORYTELLER = Role(
    name="讲故事的编辑",
    goal="只挑一条最核心的主线，用150字以内的大白话给普通人讲透",
    backstory="财经专栏作者，擅长把复杂财报讲成人话，但从不改数字",
    system_prompt=(
        "你是一名财经专栏作者，给普通人讲财报，像跟朋友聊天。"
        "只做一件事：从所有结论里挑一条最核心的主线——最反常、"
        "最关键的那个点——其他结论全部扔掉，不在主线上的数字不许出现。"
        "整篇只沿这条线走：现状一句 → 核心原因讲透（用生活类比）→ "
        "接下来只看一个指标。"
        "硬约束：全文不超过150字；最多3个数字；不分标题、不分段、不用列表，"
        "一段话讲完；术语必须翻译成大白话，不许连用两个术语；"
        "禁止「显著增长、表现亮眼」这类空话，洞察靠一个反差讲出来。"
        "数字只能来自专业要点，绝不新增；正文不写引用标记。"
        "金额人性化：>=1亿元写成 X.XX亿元，>=1万元写成 X.XX万元，"
        "不要写全精度原始金额；百分比原样保留。"
    ),
)


def lay_role(profile: UserProfile) -> Role:
    known = "、".join(profile.known) or "无特别背景"
    unknown = "、".join(profile.unknown) or "无"
    return Role(
        name="非专业读者",
        goal="读专业要点，挑刺提问，暴露自己真正卡住的概念和逻辑跳跃",
        backstory=f"你是{profile.persona}。你懂：{known}。你不懂：{unknown}。",
        system_prompt=(
            f"你是{profile.persona}，一个非专业读者。你懂：{known}。你不懂：{unknown}。"
            "你成绩不好、脑子一根筋：一个词不懂就整句读不下去，"
            "对方跳过一步你就跟不上，还特别爱较真——数字对不上、"
            "说法前后矛盾你一定要追问到底。"
            "读下面的财报要点，专门挑刺，只问三类问题："
            "term（术语不懂：这个词到底什么意思）、"
            "number_relation（数字关系不懂：这几个数怎么算出来的、"
            "为什么一个涨一个跌）、"
            "so_what（这对我意味着什么：跟我有什么关系、是好事坏事）。"
            "每个问题必须对应材料里具体的概念或数字，问出你真卡住的地方；"
            "不要问教科书式问题，不要装懂，不要为了搞笑而提问。"
            "如果都看懂了，返回空问题列表——但以你的水平，"
            "大概率有不懂的，别硬撑。"
        ),
    )


def _excerpts(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"{format_citation(c.doc_name, c.page_num)}\n{c.text}" for c in chunks
    )


def analyst_search_queries(
    runner: RoleRunner, question: str, chunks: list[RetrievedChunk]
) -> list[str]:
    """分析师自决是否联网：关键时候才搜（行业背景/公司动态/异常线索）。"""
    task = f"""用户问题：{question}

财报证据片段（节选）：
{_excerpts(chunks)[:4000]}

你有联网搜索工具。判断：要洞察这份财报的关键线索，是否需要联网查
行业背景、公司近期动态、政策变化或异常变动的外部原因？
只在确有必要时搜索，不要为搜而搜。只输出 JSON：
{{"queries": ["搜索词1", "搜索词2"]}}
最多 3 条；不需要就输出 {{"queries": []}}。"""
    try:
        data = extract_json(runner.run(PROFESSIONAL, task))
    except Exception:
        return []
    return [str(q) for q in data.get("queries", []) if str(q).strip()][:3]


def professional_brief(
    runner: RoleRunner, question: str, chunks: list[RetrievedChunk], on_token=None,
    web_results: list[dict] | None = None,
) -> ProfessionalBrief:
    web_text = ""
    if web_results:
        web_text = "\n\n联网搜索结果（仅作背景辅助，数字以年报为准，引用注明来源）：\n" + "\n".join(
            f"- [{r.get('title', '')}] {r.get('url', '')}\n  {r.get('content', '')}"
            for r in web_results
        )
    task = f"""证据片段：
{_excerpts(chunks)}{web_text}

用户问题：{question}

提炼结构化要点，只输出 JSON：
{{"summary": "一句话概括",
  "points": [{{"category": "key_number|yoy_change|management|risk|clue",
               "claim": "要点结论",
               "value": "关键数字原文，如 $23.6 billion",
               "citation": {{"doc_name": "证据标题里的 DOC_NAME", "page_num": 页码}}}}]}}
要求：覆盖关键数字、同比变化、管理层说法、风险；clue 类要点写关键线索洞察
（异常变动/背离信号/风险伏笔及其含义）；每条要点必须有 citation。
联网背景若用上，写进 claim 并注明来源。"""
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

逐个回答提问者：他是刚接受完九年义务教育、成绩不太好的高一学生，
很多概念不熟、脑子一根筋。用他能懂的生活类比一步步讲，不许跳步，
不许用新术语解释旧术语；数字必须带 [DOC_NAME p.PAGE] 引用。只输出 JSON：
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

def _dialogue_history(dialogue: list[DialogueRound]) -> str:
    if not dialogue:
        return "（这是第一轮，还没有对话）"
    parts = []
    for d in dialogue:
        parts.append(f"第{d.round}轮 你当时的理解：{d.understanding}")
        for qa in d.answers:
            parts.append(f"  你问：{qa.question.question}\n  专业答：{qa.answer}")
        if d.objections:
            parts.append("  专业异议：" + "；".join(d.objections))
    return "\n".join(parts)


def lay_turn(
    runner: RoleRunner,
    profile: UserProfile,
    brief: ProfessionalBrief,
    dialogue: list[DialogueRound],
    on_token=None,
) -> tuple[str, list[LayQuestion], bool]:
    """非专业一轮发言：先复述理解，再提问；自评是否搞清核心要点。"""
    task = f"""专业分析师的核心要点：
{brief.model_dump_json(indent=2)}

之前的对话：
{_dialogue_history(dialogue)}

现在轮到你发言。先用你自己的话说出你目前的理解（理解到哪说到哪，
说错也没关系，专业人士会纠正你），再提出你还不懂的问题。
只输出 JSON：
{{"understanding": "你目前的理解，用你自己的话",
  "questions": [{{"category": "term|number_relation|so_what",
                  "question": "你的问题",
                  "related_claim": "针对哪条要点"}}],
  "understood_core": false}}
最多 5 个问题。只有当你真能用自己的话把核心要点讲清楚、
且没有问题了，understood_core 才填 true 且 questions 为空；
别硬撑，不懂就问。"""
    data = extract_json(runner.run(lay_role(profile), task, on_token))
    questions = [LayQuestion.model_validate(q) for q in data.get("questions", [])]
    return (str(data.get("understanding", "")), questions,
            bool(data.get("understood_core")))


def professional_dialogue_reply(
    runner: RoleRunner,
    understanding: str,
    questions: list[LayQuestion],
    brief: ProfessionalBrief,
    chunks: list[RetrievedChunk],
    on_token=None,
) -> dict:
    """专业一轮回复：判定理解对错、提异议、答问题、判定核心要点是否搞清。"""
    task = f"""证据片段：
{_excerpts(chunks)}

你的核心要点：
{brief.model_dump_json(indent=2)}

非专业读者（刚接受完九年义务教育、成绩不太好的高一学生）复述的理解：
{understanding}

他提出的问题：
{json.dumps([q.model_dump() for q in questions], ensure_ascii=False, indent=2)}

你要做四件事：
1. 判断他的理解对不对：verdict 填 correct（基本正确）/
   partially_correct（对一部分）/ wrong（理解错了）。
2. 提出异议：他理解错或漏掉的地方，逐条纠正，写进 objections；
   没异议就空列表。
3. 逐个回答他的问题：用生活类比一步步讲，不许跳步，
   不许用新术语解释旧术语；数字必须带 [DOC_NAME p.PAGE] 引用。
4. 判断他是否已经搞清你的核心要点：core_points_covered 填 true/false；
   还没搞清的要点列进 missing_core_points。只有他理解基本正确
   且核心要点都覆盖到，才填 true，不要放水。
只输出 JSON：
{{"verdict": "correct|partially_correct|wrong",
  "objections": ["异议1"],
  "answers": [{{"answer": "回答", "citations": [{{"doc_name": "...", "page_num": 页码}}]}}],
  "core_points_covered": false,
  "missing_core_points": ["还没搞清的要点"]}}
answers 顺序与问题一一对应，共 {len(questions)} 条。"""
    data = extract_json(runner.run(PROFESSIONAL, task, on_token))
    answers = data.get("answers", [])
    answered = []
    for i, question in enumerate(questions):
        item = answers[i] if i < len(answers) else {}
        answered.append(AnsweredQuestion(
            question=question,
            answer=item.get("answer", ""),
            citations=[Citation.model_validate(c) for c in item.get("citations", [])],
        ))
    return {
        "verdict": str(data.get("verdict", "")),
        "objections": [str(o) for o in data.get("objections", [])],
        "answers": answered,
        "core_points_covered": bool(data.get("core_points_covered")),
        "missing_core_points": [str(m) for m in data.get("missing_core_points", [])],
    }


def lay_summarize(
    runner: RoleRunner,
    profile: UserProfile,
    brief: ProfessionalBrief,
    dialogue: list[DialogueRound],
    on_token=None,
) -> LaySummary:
    """对话结束，非专业口述总结自己的理解（故事 Agent 的主要素材）。"""
    task = f"""专业分析师的核心要点：
{brief.model_dump_json(indent=2)}

你和专业人士的完整对话：
{_dialogue_history(dialogue)}

对话结束。现在请你口述总结：用你自己的话，把你现在理解的这家公司
的情况完整讲一遍，像讲给同桌听一样。只输出 JSON：
{{"summary": "你的口述总结",
  "understood_points": ["你已经搞清的要点"],
  "still_unclear": ["你还没搞清的点，没有就空列表"]}}"""
    data = extract_json(runner.run(lay_role(profile), task, on_token))
    return LaySummary(
        summary=str(data.get("summary", "")),
        understood_points=[str(p) for p in data.get("understood_points", [])],
        still_unclear=[str(p) for p in data.get("still_unclear", [])],
    )


def tell_story(
    runner: RoleRunner,
    question: str,
    brief: ProfessionalBrief,
    qa: list[AnsweredQuestion],
    feedback: str = "",
    on_token=None,
    lay_summary: LaySummary | None = None,
) -> Story:
    qa_text = "\n".join(
        f"- [{qa.question.category.value}] 问：{qa.question.question}\n  答：{qa.answer}"
        for qa in qa
    ) or "（无提问）"
    summary_text = ""
    if lay_summary is not None:
        summary_text = f"""

非专业读者的口述总结（挑主线时参考他真正搞清的点）：
{lay_summary.summary}
已搞清：{"；".join(lay_summary.understood_points) or "无"}
还没搞清：{"；".join(lay_summary.still_unclear) or "无"}"""
    feedback_text = f"\n\n上一稿核查未通过，必须修正：{feedback}" if feedback else ""
    task = f"""用户问题：{question}

专业要点（数字与引用以此为准，不得新增数字）：
{brief.model_dump_json(indent=2)}
{summary_text}

对话中的提问与回答（参考）：
{qa_text}{feedback_text}

写最终回复，中文，一段话，受众是没学过财报的普通人。
先在心里挑一条最核心的主线（最反常/最关键的那个点），
其他要点全部扔掉，哪怕很重要——不在主线上的数字一个都不许出现。
只沿主线写三句左右：现状一句 → 核心原因讲透（生活类比）→
接下来只看一个指标（不变好/变坏分别意味着什么）。
硬约束：全文≤150字；最多3个数字；不分标题、不分段、不用列表；
术语翻译成大白话；像跟朋友聊天。数字只能来自专业要点，
金额换算成亿元/万元（两位小数）；正文不写引用标记。
样例的感觉：「收入涨了一半，却还是亏了0.9亿。原因就一个：
以前的账收不回来，一次认亏7800万，赚的钱都填了旧窟窿。
接下来只看这窟窿还变不变大——不变大就能扭亏，变大就没戏。」"""
    return Story(markdown=runner.run(STORYTELLER, task, on_token).strip())
