# finance-multi-agent

CrewAI + LlamaIndex 财报分析多 Agent。解决的问题不是「写得专业」，而是**非专业读者能不能看懂财报、抓住重点**：专业 Agent 讲一遍，非专业 Agent 听不懂就提问，讲故事 Agent 按提问的详略编织最终内容，核查保证数字不被故事带偏。每个数字都带证据页码引用。

## 设计动机：费曼学习法

财报信息复杂，非专业读者抓不住重点。单 Agent 直接生成一篇「专业分析」，读者看不懂的地方不会被发现。本项目把理解过程显式化：

- **专业 Agent** 负责理解和转述：读财报证据，输出结构化要点（关键数字、同比变化、管理层说法、风险），每条带 `[doc p.页码]` 引用。
- **非专业 Agent** 负责暴露理解难点：人设为懂一点股票、没学过会计的散户，只问三类问题——术语不懂、数字关系不懂、对我意味着什么。支持用户知识画像（已知/未知领域）注入，让提问贴合真实用户，而不是教科书问题。
- **讲故事 Agent** 负责最终表达：把要点和问答编织成固定五段结构的故事（一句话结论→发生了什么→为什么重要→风险→下季度关注点），被提问的点展开讲，没问到的一笔带过。提问决定详略，这是与普通「分析师+写手」分工的核心区别。
- **核查** 负责数字可信：工具校验优先于再找一个 Agent 复核——抽取故事中全部数字与证据比对（容差 1%、百分比双写法），找不到出处的数字打回讲故事 Agent 重写，最多 2 轮。数字比对是确定性的，模型复核反而可能把对的改错。

## 五步流程

```
用户问题 ──► LlamaIndex BM25 检索证据页（带 doc_name + 页码）
                │
  1. 专业 Agent 提炼结构化要点（JSON，每条带引用）
                │
  2. 非专业 Agent 按用户画像提问 ──┐ 最多 2 轮
  3. 专业 Agent 大白话逐个回答 ◄───┘（数字必带引用）
                │
  4. 讲故事 Agent 编织五段故事（提问决定详略）
                │
  5. 工具核查数字 vs 证据 ── 不通过 ──► 带反馈打回重写（最多 2 轮）
                │ 通过
                ▼
           最终故事 markdown + 中间产物 JSON
```

编排分工：角色执行走 CrewAI（Agent 人设/目标/任务，模型经自定义 BaseLLM 接 OpenAI 兼容接口）；循环控制（问答轮次、核查打回）在 `pipeline.py` 里确定性实现，因为 CrewAI sequential process 不支持条件回边，而「校验不过重跑」不该交给模型决定。中间产物（要点/问题/回答/核查结果）全部是 pydantic 结构化模型并落盘 JSON，便于调试与单独评估。

## 当前进度

- [x] 第一块：数据接入 + 单 Agent RAG 基线 + FinanceBench 评估（基线对照组）
- [x] 第二块：五步多 Agent 流水线（专业 / 非专业 / 讲故事 / 工具核查）+ 理解度评估骨架 + 故事 CLI
- [x] 第三块：A股数据层（红利低波50成分股 + 巨潮定期报告爬虫 + AKShare 三表 + 中文 BM25 索引）
- [ ] 第四块补充：混合检索 + rerank、全量 50 家定期报告爬取
- [ ] 第四块：基线 vs 多 Agent 对照评估与误差分析（真实模型跑分）

**已知限制**：FinanceBench 语料是 150 题的证据页集合，检索难度低于完整财报 PDF；A股侧已接真实年报全文。真实模型效果待配 key 后跑分验证，指标口径会在 README 同步更新。

## A股数据层（第三块）

覆盖南方红利低波50ETF（515450，跟踪标普中国A股大盘红利低波50指数）成分股，数据双源：

- **巨潮资讯（cninfo）**：证监会指定披露平台，定期报告 PDF 原文（年报/半年报/一季报/三季报，只下全文，排除摘要/H股公告）。爬虫带 cookie 会话、礼貌限速（>=1s/请求）、失败重试、清单去重跳过。
- **AKShare（东方财富）**：ETF 持仓定成分股名单（半年报/年报全量披露期，占净值比例>0 过滤打新微量持仓）；三表关键字段（营收/净利润/总资产/经营现金流等）供核查比对。
- **存储抽象**：`ReportStorage` 接口（存/取/列清单），当前本地磁盘实现 `data/ashare/reports/<代码>/<年份>/<类型>.pdf` + SQLite 清单（页数/大小/sha256/披露日期/巨潮URL）；OSS 实现只留接口与环境变量配置占位，扩到 500 家时切换不改调用方。50 家年报约 400MB/年，本地磁盘足够；500 家约 7.5GB/年建议 OSS 同地域存储。
- **中文索引**：自带 CJK 字符 bigram 分词的 BM25（LlamaIndex BM25Retriever 默认分词对中文全零分，见 run-llama/llama_index#24812），切块保留页码，`retrieve` 接口与 PageIndex 一致，五步流水线直接复用。

```bash
python scripts/ashare.py constituents                 # 生成成分股名单 data/ashare/constituents.json（入库，注明来源时点）
python scripts/ashare.py download --codes 601398,600519,601088 --year 2025
python scripts/ashare.py download --all-constituents --year 2025 --type annual  # 全量50家年报，约400MB
python scripts/ashare.py statements --codes 601398    # AKShare 三表关键字段
python scripts/ashare.py list                         # 本地清单
python scripts/story.py --ashare 601398 --year 2025 --question "2025年利润为什么增长，对散户意味着什么？"
```

PDF 原文、三表数据、清单库不入库（gitignore），成分股名单是公开信息入库。

## 双层评估

- **第一层 · 找数准确率**：FinanceBench 公开样本 150 题，数值容差计分 + 引用页码命中率（`scripts/evaluate.py`，计分口径见 `src/finance_agent/evaluate.py`）。测专业 Agent 找数对不对。
- **第二层 · 理解度**：题目由专业要点确定性生成，非专业 Agent 只能看最终故事答题，答对率即故事讲没讲懂（`src/finance_agent/comprehension.py`）。测最终内容对非专业读者是否有效——这一层是本项目的差异化指标。

## 数据来源与许可

- [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench)（Patronus AI）：完整集 10,231 题，公开样本 150 题，源自 40 家美国上市公司 2015–2023 年 SEC 财报（10-K / 10-Q / 8-K 等），每题带标准答案、证据段落与页码；约 66% 需要数值推理。
- 许可：**CC BY-NC 4.0**，仅限非商业学习用途。本仓库不提交数据集本身，`data/` 只放下载说明，运行脚本自行下载。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 下载公开样本（150 题）到 data/
python scripts/download_data.py

# 配置模型（OpenAI 兼容接口，key 只走环境变量，不进仓库）
export LLM_API_KEY=...
export LLM_BASE_URL=https://api.deepseek.com   # 示例，可换任意 OpenAI 兼容端点
export LLM_MODEL=deepseek-chat                 # 示例

# 财报故事：输入问题，输出五段故事（中间产物落盘 results/story/）
python scripts/story.py --company AMD --question "2022 年营收为什么增长，对散户意味着什么？"

# 跑基线评估（先抽样 5 题）
python scripts/evaluate.py --limit 5

# 单元测试（mock 模型，不依赖网络与 key）
python -m pytest tests/ -q
```

## 目录结构

```
src/finance_agent/
  data.py           # FinanceBench 样本解析
  index.py          # LlamaIndex 索引与 BM25 检索
  baseline.py       # 单 Agent RAG 基线（对照组）
  schemas.py        # 结构化中间产物（要点/问题/回答/故事/核查）
  roles.py          # 四个角色定义与单步执行
  runner.py         # 角色执行器：Direct / CrewAI 两种跑法
  pipeline.py       # 五步流水线编排（问答循环 + 核查打回）
  verify.py         # 工具核查：故事数字 vs 证据
  comprehension.py  # 理解度评估（故事答题计分）
  evaluate.py       # FinanceBench 计分逻辑
  llm.py            # OpenAI 兼容模型客户端（环境变量配置）
  constituents.py   # 红利低波50成分股（AKShare ETF 持仓）
  cninfo.py         # 巨潮资讯定期报告爬虫
  storage.py        # 存储抽象（本地实现 + OSS 接口预留）+ SQLite 清单
  statements.py     # AKShare 三表关键字段
  ashare_index.py   # A股 PDF 按页提取 + CJK bigram BM25 索引
scripts/
  download_data.py
  evaluate.py       # 基线评估
  story.py          # 财报故事 CLI（--ashare 走 A股年报）
  ashare.py         # A股数据层 CLI（成分股/下载/三表/清单）
tests/              # 离线单元测试（mock 模型）
data/               # 仅下载说明，数据集不入库
```
