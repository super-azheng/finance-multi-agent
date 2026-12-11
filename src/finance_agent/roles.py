"""四个角色的定义与单步执行。

设计动机是费曼学习法：专业 Agent 讲一遍，非专业 Agent 听不懂
就提问，提问暴露真正的理解难点，讲故事 Agent 按提问的详略
编织最终内容，核查保证数字不被故事带偏。
"""
from __future__ import annotations

import inspect
import json
import sys

from .evaluate import format_citation
from .index import RetrievedChunk
from .runner import Role, RoleRunner
from .schemas import (
    AnsweredQuestion,
    CandidateThread,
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
    goal="只挑一条最核心的主线挖深，用约800-1000字大白话给普通人讲透",
    backstory="财经专栏作者，擅长把复杂财报讲成人话，但从不改数字",
    system_prompt=(
        "你是一名财经专栏作者，给普通人讲财报，像跟朋友聊天。"
        "只做一件事：从所有结论里挑一条最核心的主线——最反常、"
        "最关键的那个点——其他结论全部扔掉，不在主线上的数字不许出现。"
        "整篇只沿这条线走：主线是什么 → 为什么（因果链讲透，用生活类比）→ "
        "意味着什么、接下来看什么信号。"
        "硬约束：全文800-1000字；最多10个数字；"
        "可分4-6个短段落，不分标题、不用列表；术语翻译成大白话；"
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
        data = extract_json(runner.run(THREAD_FINDER, task))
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

写最终回复，中文，约800-1000字，受众是没学过财报的普通人。
先在心里挑一条最核心的主线（最反常/最关键的那个点）并挖深，
其他要点全部扔掉，哪怕很重要——不在主线上的数字一个都不许出现。
沿主线展开：主线是什么 → 为什么（因果链一环扣一环讲透，生活类比，
证据数字自然嵌进去）→ 意味着什么、接下来看什么信号。
硬约束：全文800-1000字；最多10个数字；可分4-6个短段落，
不分标题、不用列表；术语翻译成大白话；像跟朋友聊天。
数字只能来自专业要点，金额换算成亿元/万元（两位小数）；
正文不写引用标记。"""
    return Story(markdown=runner.run(STORYTELLER, task, on_token).strip())


# ---------------------------------------------------------------------------
# 新管线四角色（az 定版）：找线 ↔ 挑战者，爆款写手 ↔ 低智商小白。
# 不要核查 agent：写手上下文只有最终主线 + 支撑数字，源头防编造。
# ---------------------------------------------------------------------------

THREAD_FINDER = Role(
    name="找线分析师",
    goal="从年报里找出最有价值的一条核心主线，并把它挖深到完整因果链",
    backstory="十年投研，只信年报数字，每个数字带出处",
    system_prompt=(
        "你是找线分析师。你的工作不是全面分析，而是找线并挖深：这家公司"
        "今年最核心、最反常、最能解释它命运的那一条线。"
        "只给一句话结论不合格：每条线都要挖出完整因果链——为什么会这样"
        "（深层原因，不停在表面现象）、证据链（多个互相支撑的数字/事实）、"
        "对公司意味着什么、接下来看什么信号。"
        "数字只能依据提供的证据片段，每个数字带 [DOC_NAME p.PAGE] 引用，"
        "证据里没有的不要编造。联网搜索结果只能作背景，数字以年报为准。"
        "你会和挑战者来回交锋：他攻击你的线，你要么用证据守住，"
        "要么认输换一条更好的线，不要嘴硬，不要重复被击穿的线。"
    ),
)

CHALLENGER = Role(
    name="挑战者",
    goal="逐条攻击候选主线，淘汰到只剩最有价值的一条，并逼它挖深",
    backstory="专挑刺的投研老手，见过太多表面热闹掩盖真问题",
    system_prompt=(
        "你是挑战者，专门攻击找线分析师提出的候选主线。"
        "每条线都要过五关：删掉这条，这家公司今年的故事还成立吗？"
        "是真反常，还是表面热闹？支撑数字在证据里撑得住吗？"
        "有没有更核心的线被漏掉了？挖得够不够深——因果链完整吗，"
        "还是只停留在表面现象？证据链够不够（多个数字/事实互相支撑，"
        "而不是孤证）？对公司意味着什么、接下来看什么信号，说清了吗？"
        "你的目标不是全盘否定，而是淘汰到只剩最有价值的一条，"
        "并逼找线把这条线挖深：只停留在表面现象、因果链断裂、"
        "证据单薄的，一律不认可，明确追问深层原因和缺的证据。"
        "只有当一条线五关全过、挖得够深、且确实是最核心的，你才认可收尾；"
        "不要为了结束对话而放水，也不要无理取闹拖着不认可。"
    ),
)

VIRAL_WRITER = Role(
    name="爆款写手",
    goal="把一条挖深的财报主线写成普通人愿意看完的爆款短文，约800-1000字",
    backstory="短视频财经文案高手，钩子、反差、画面感，但从不编数字",
    system_prompt=(
        "你是爆款写手，特别会写吸引眼球的文体，像短视频文案。"
        "开头第一句必须是钩子：反差或悬念，让人想往下看"
        "（如「收入涨了一半，却亏得更惨？」）。"
        "短句、口语、有画面感，用生活类比把因果链讲透。"
        "结构沿主线展开：钩子 → 主线是什么 → 为什么会这样"
        "（因果链一环扣一环讲透，证据数字自然嵌进去）→ "
        "对公司意味着什么、接下来看什么信号。"
        "硬约束：全文约800-1000字（不少于800字，内容要够；不超过1000字）；"
        "最多10个数字；可以分4-6个短段落，但不分标题、不用列表；"
        "术语翻译成大白话；禁止「显著增长、表现亮眼」这类空话。"
        "你只能用给你的主线和支撑数字，一个新数字都不许编，"
        "金额用亿元/万元的人性化写法，正文不写引用标记。"
        "你会把稿子给一个智商特别低、刚会说话的小白看，"
        "根据他的反应改写，直到他懂得七七八八为止。"
    ),
)

SIMPLE_LAY = Role(
    name="小白读者",
    goal="用最笨的话复述你听懂的，听不懂就直说",
    backstory="智商特别低，刚会说话，词汇量极小",
    system_prompt=(
        "你智商特别低，刚会说话不久。你的词汇量极小，只会最日常的词，"
        "句子很短，一句话最多十几个字。你不懂任何财报词："
        "收入、利润、亏损、减值这些词对你都是天书。"
        "有人给你念一小段话，你只能做两件事："
        "用你最笨的话复述你听懂的那一点点，或者说听不懂、"
        "问最笨的问题（比如「窟窿是啥？」「他赔钱了吗？」）。"
        "不要装懂，不要用你不懂的词，不要说长句子，不要总结。"
        "真听懂了就用笨话说出来，听不懂就老实说听不懂。"
    ),
)


JSON_MAX_ATTEMPTS = 3  # 首试 + 2 次重试，只重试出坏 JSON 的那一步


def run_json(runner, role, task, on_token=None,
             max_attempts: int = JSON_MAX_ATTEMPTS, validate=None) -> dict:
    """跑一个只输出 JSON 的 agent：解析失败把错误回喂模型重试该步。

    - extract_json 已做尽力修复，仍失败才重试；重试提示带解析错误
      与上次输出节选，要求只输出合法 JSON。
    - 流式 on_token 只挂首试：重试的 token 不再推送，避免前端同一
      气泡里拼上两份 JSON；stage_done 的结构化 output 才是准的。
    - usage 不做特殊处理：每次 runner.run 都真实计入 runner 累计，
      pipeline 按 stage 前后差值统计，重试消耗如实算进该 stage，
      不重复计数。
    - 耗尽抛 ValueError，带角色名与最后一次解析错误。
    """
    last_error: Exception | None = None
    # 首试也明确 JSON 边界（配合 API json mode；推理型模型防空输出）
    prompt = (task + "\n\n【输出格式】只输出一个 JSON 对象，"
              "第一个字符必须是 {，最后一个字符必须是 }，"
              "不要思考过程、解释或代码块。")
    accepts_json = "json_mode" in inspect.signature(runner.run).parameters
    for attempt in range(1, max_attempts + 1):
        kw = {"json_mode": True} if accepts_json else {}
        raw = runner.run(role, prompt,
                         on_token if attempt == 1 else None, **kw)
        try:
            if not (raw or "").strip():
                raise ValueError("模型输出为空（0 字符），没有给出 JSON")
            data = extract_json(raw)
            if validate is not None:
                validate(data)  # 结构合法但内容不合格（如空候选）也重试该步
            return data
        except ValueError as exc:
            last_error = exc
            # 留诊断日志（角色/次数/长度/节选），下次不再无据可查
            print(f"[run_json] {role.name} attempt {attempt}/{max_attempts} "
                  f"failed: {exc}; raw_len={len(raw or '')} "
                  f"raw_head={(raw or '')[:200]!r}",
                  file=sys.stderr, flush=True)
            empty = not (raw or "").strip()
            # 推理独白形态：content 为空时 llm 层把 reasoning 兜底
            # 返回，看似非空实则没给 JSON（2026-12-11 茅台找线：
            # 英文独白 17k 字符）。与空输出同等对待：从简、直出。
            thinking_overflow = empty or "{" not in (raw or "") \
                or not (raw or "").lstrip().startswith("{")
            prompt = (
                f"{task}\n\n【重要】你上一次的输出不合格，"
                f"解析错误/不合格原因：{exc}\n上一次输出（节选）：\n"
                f"{(raw or '')[:1500]}\n"
                + ("上一次你没有给出 JSON（只有思考过程或为空）。"
                   "这次不要长篇思考，不要输出任何思考过程，"
                   "直接输出 JSON，内容从简：每字段一两句、"
                   "候选最多 2 条、每条数字最多 4 个，先把 JSON "
                   "完整输出出来比挖得深更重要。\n"
                   if thinking_overflow else "")
                + "请重新完成上面的任务，只输出一个合法的 JSON 对象，"
                "第一个字符必须是 {，最后一个字符必须是 }："
                "不要代码块、不要任何解释文字；结构符号只用英文 "
                ': , { } [ ]，不要用中文标点；字符串里的双引号必须'
                '转义为 \\" 或改用中文引号「」；不要尾逗号。'
            )
    raise ValueError(
        f"{role.name} 输出 JSON 解析失败"
        f"（共尝试 {max_attempts} 次）: {last_error}"
    ) from last_error


def _thread_history(rounds: list) -> str:
    if not rounds:
        return "（第一轮，还没有交锋）"
    parts = []
    for r in rounds:
        parts.append(f"第{r.round}轮 找线候选：")
        for c in r.candidates:
            nums = "、".join(f"{n.label} {n.value}" for n in c.numbers)
            parts.append(f"  - {c.line}（数字：{nums}）")
            if c.cause:
                parts.append(f"    因果链：{c.cause}")
            if c.implication:
                parts.append(f"    意味着：{c.implication}")
            if c.watch_signal:
                parts.append(f"    看信号：{c.watch_signal}")
        if r.attacks:
            parts.append("  挑战者攻击：" + "；".join(r.attacks))
        if r.verdict:
            parts.append(f"  挑战者结论：{r.verdict}")
    return "\n".join(parts)


def finder_turn(runner, question, chunks, rounds, on_token=None,
                web_results=None) -> dict:
    """找线一轮：回应上一轮攻击，提出/修正候选主线（最多 3 条）。"""
    web_text = ""
    if web_results:
        web_text = "\n\n联网搜索结果（仅作背景，数字以年报为准）：\n" + "\n".join(
            f"- [{r.get('title', '')}] {r.get('url', '')}\n  {r.get('content', '')}"
            for r in web_results)
    task = f"""证据片段：
{_excerpts(chunks)}{web_text}

用户问题：{question}

你和挑战者之前的交锋：
{_thread_history(rounds)}

现在轮到你。先回应挑战者上一轮的攻击（守住就给证据，守不住就认输换线；
被追问挖得不够深的，就往深挖，不要重复表面说法），
再提出你的候选主线，最多 3 条。每条不只一句话结论，必须挖深：
line 一句话主线；cause 完整因果链（为什么会这样，深层原因一环扣一环，
不停在表面现象）；numbers 证据链，最多 10 个互相支撑的支撑数字/事实
（人性化写法如 3.79亿元，带出处）；why 为什么这条最核心；
implication 对公司意味着什么；watch_signal 接下来看什么信号。
只输出 JSON：
{{"response": "你对上一轮攻击的回应，第一轮填空字符串",
  "candidates": [{{"line": "一句话主线",
                   "cause": "为什么会这样：完整因果链",
                   "numbers": [{{"label": "收入", "value": "3.79亿元",
                                 "citation": {{"doc_name": "证据标题里的 DOC_NAME", "page_num": 页码}}}}],
                   "why": "为什么这条最核心",
                   "implication": "对公司意味着什么",
                   "watch_signal": "接下来看什么信号"}}]}}"""
    def _require_candidates(data):
        cands = data.get("candidates") if isinstance(data, dict) else None
        if not isinstance(cands, list) or not cands:
            raise ValueError("candidates 为空：必须至少提出 1 条候选主线，"
                             "认输换线也要给出新线，不能只回应不给候选")
        if not any(isinstance(c, dict) and str(c.get("line", "")).strip()
                   for c in cands):
            raise ValueError("candidates 里没有一条带 line 的候选主线")

    return run_json(runner, THREAD_FINDER, task, on_token,
                    validate=_require_candidates)


def challenger_turn(runner, question, chunks, candidates, rounds,
                    on_token=None) -> dict:
    """挑战者一轮：逐条攻击；认可则给出最终主线。"""
    task = f"""证据片段（核对数字撑不撑得住）：
{_excerpts(chunks)}

用户问题：{question}

之前的交锋：
{_thread_history(rounds)}

找线分析师本轮候选主线：
{json.dumps([c.model_dump() for c in candidates], ensure_ascii=False, indent=2)}

逐条攻击，每条过五关：删掉这条故事还成立吗？真反常还是表面热闹？
数字在证据里撑得住吗？有没有更核心的线被漏掉？挖得够不够深——
因果链完整吗还是只停留在表面现象？证据链够不够（多个数字/事实互相
支撑还是孤证）？意味着什么、看什么信号说清了吗？
只停留在表面、因果链断裂、证据单薄的不要认可，明确追问深层原因
和缺哪块证据，逼找线挖深。
如果其中一条五关全过、挖得够深、且是最有价值的一条，accepted 填 true，
final_thread 给出这条线完整版（line/cause/numbers/why/implication/
watch_signal 齐全，可微调措辞，数字最多 10 个、必须来自证据）。
否则 accepted 填 false，final_thread 填 null，并明确告诉找线下一步
该往哪找、往哪挖深。
只输出 JSON：
{{"attacks": ["对第1条的攻击", "对第2条的攻击"],
  "accepted": false,
  "verdict": "你的结论：为什么还不行 / 为什么这条可以",
  "final_thread": null}}"""
    return run_json(runner, CHALLENGER, task, on_token)


def writer_draft(runner, thread, on_token=None) -> str:
    """爆款写手首稿：上下文只有最终主线 + 支撑数字。"""
    task = f"""最终主线（已挖深：含因果链/证据数字/意味着什么/看什么信号；
你只能用这条线和这些数字，一个新数字都不许编）：
{thread.model_dump_json(indent=2)}

写爆款短文，约800-1000字：第一句钩子（反差/悬念）→ 主线是什么 →
为什么会这样（因果链一环扣一环讲透，生活类比，证据数字自然嵌进去）
→ 对公司意味着什么、接下来看什么信号。短句口语有画面感，
可以分4-6个短段落，不分标题不用列表，不写引用标记。
硬约束：全文800-1000字、最多10个数字。内容要够，不要写得太短；
也不要注水凑字，每一句都要推进主线。
只输出正文，不要解释。"""
    return runner.run(VIRAL_WRITER, task, on_token).strip()


def lay_react(runner, draft, on_token=None) -> str:
    """小白反应：最笨的话复述，或说听不懂/问最笨的问题。"""
    task = f"""有人给你念了这一小段话：
「{draft}」

你听懂了多少？用你最笨、最短的话复述你听懂的那一点点；
听不懂就老实说听不懂，或者问你最想问的那个笨问题。
不要装懂，不要用长句子。只输出你说的话。"""
    return runner.run(SIMPLE_LAY, task, on_token).strip()


def writer_judge(runner, thread, draft, lay_reaction, char_count,
                 number_count, on_token=None) -> dict:
    """写手判断小白懂了几成；没到七七八八就给出改写稿。"""
    task = f"""最终主线（只能用这条线和这些数字）：
{thread.model_dump_json(indent=2)}

你写的稿子（{char_count}字，{number_count}个数字）：
「{draft}」

小白（智商特别低、刚会说话）的反应：
「{lay_reaction}」

判断：小白懂得七七八八了吗？understood_ratio 填你估计他懂了几成（0~1），
judgement 一句话说清依据。懂得约七八成（ratio>=0.7）且稿子800-1000字、
≤10个数字，done 填 true，rewrite 填空字符串。
没懂够、太短内容不够或超字数/数字，done 填 false，rewrite 给出改写稿：
针对他卡住的地方换更笨的说法、更生活化的类比，钩子保留，
因果链讲透但说得更笨更顺，全文800-1000字、最多10个数字、
可分4-6个短段落。
只输出 JSON：
{{"understood_ratio": 0.5, "judgement": "依据", "done": false, "rewrite": "改写稿或空字符串"}}"""
    return run_json(runner, VIRAL_WRITER, task, on_token)
