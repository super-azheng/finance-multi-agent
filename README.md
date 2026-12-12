# finance-multi-agent

财报分析多 Agent。目标只有一个：**最终回复一条核心主线挖深讲透，普通人能懂，约300-400字、最多6个数字**。每个 agent 的工作是「淘汰」，不是「补充」。

## 设计：两组对话循环

- **找线 agent ↔ 挑战者 agent**：找线读年报证据提出候选主线并挖深（主线+完整因果链+证据链数字+意味着什么+看什么信号），挑战者逐条攻击（删掉这条故事还成立吗？真反常还是表面热闹？数字撑得住吗？有没有更核心的线被漏掉？挖得够不够深、证据链够不够？），只停留在表面现象不认可，逼找线挖深。循环到挑战者认可只剩最有价值且挖得够深的一条为止，最多 2 轮。
- **爆款写手 agent ↔ 小白 agent**：写手只拿到挖深后的最终主线+证据数字（上下文无其他数字，源头防编造），写约300-400字爆款文体（钩子开头→主线→因果链讲透→意味着什么/看什么信号，短句口语、有画面感、像短视频文案）。小白智商特别低、刚会说话，只能用最笨的话复述或说听不懂。写手根据反应改写，直到写手判断小白懂得七七八八（约七八成）为止，最多 2 轮。
- **没有核查 agent**：数字准确性靠写手上下文只有主线数字，外加确定性形式检查（字数/数字个数）不让写手提前收尾。

```
用户问题 ──► BM25 检索年报证据页
                │
  找线提出候选主线 ──► 挑战者逐条攻击 ──┐ 最多5轮
                ▲──── 回应/修正/换线 ◄──┘ 认可只剩一条
                │
  爆款写手成稿 ──► 小白复述/听不懂 ──┐ 最多5轮
                ▲──── 改写 ◄──────────┘ 写手判定懂了七七八八
                ▼
           最终稿（约300-400字）+ 两组对话全过程 JSON
```

编排分工：角色执行可走 CrewAI 或直连模型；循环控制（轮次上限、终止判定）在 `pipeline.py` 里确定性实现。中间产物（候选主线/攻击/稿子/小白反应/写手判断）全部是 pydantic 结构化模型并落盘 JSON。前端 Space 实时展示两组对话逐轮气泡、流式输出与每 agent token 用量。

## 当前进度

- [x] 第一块：数据接入 + 单 Agent RAG 基线 + FinanceBench 评估（基线对照组）
- [x] 第二块：多 Agent 流水线（现为找线↔挑战者、爆款写手↔小白两组对话循环）+ 理解度评估骨架 + 故事 CLI
- [x] 第三块：A股数据层（红利低波50成分股 + 巨潮定期报告爬虫 + AKShare 三表 + 中文 BM25 索引）
- [ ] 第四块补充：混合检索 + rerank、全量 50 家定期报告爬取
- [ ] 第四块：基线 vs 多 Agent 对照评估与误差分析（真实模型跑分）

**已知限制**：FinanceBench 语料是 150 题的证据页集合，检索难度低于完整财报 PDF；A股侧已接真实年报全文。真实模型效果待配 key 后跑分验证，指标口径会在 README 同步更新。

## A股数据层（第三块）

覆盖南方红利低波50ETF（515450，跟踪标普中国A股大盘红利低波50指数）成分股，数据双源：

- **巨潮资讯（cninfo）**：证监会指定披露平台，定期报告 PDF 原文（年报/半年报/一季报/三季报，只下全文，排除摘要/H股公告）。爬虫带 cookie 会话、礼貌限速（>=1s/请求）、失败重试、清单去重跳过。
- **AKShare（东方财富）**：ETF 持仓定成分股名单（半年报/年报全量披露期，占净值比例>0 过滤打新微量持仓）；三表关键字段（营收/净利润/总资产/经营现金流等）供核查比对。
- **存储抽象**：`ReportStorage` 接口（存/取/列清单），当前本地磁盘实现 `data/ashare/reports/<代码>/<年份>/<类型>.pdf` + SQLite 清单（页数/大小/sha256/披露日期/巨潮URL）；OSS 实现只留接口与环境变量配置占位，扩到 500 家时切换不改调用方。50 家年报约 400MB/年，本地磁盘足够；500 家约 7.5GB/年建议 OSS 同地域存储。
- **中文索引**：自带 CJK 字符 bigram 分词的 BM25（LlamaIndex BM25Retriever 默认分词对中文全零分，见 run-llama/llama_index#24812），切块保留页码，`retrieve` 接口与 PageIndex 一致，流水线直接复用。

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

# 财报故事：输入问题，输出一条主线的短回复（中间产物落盘 results/story/）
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
  schemas.py        # 结构化中间产物（主线/攻击/稿子/小白反应）
  roles.py          # 四个角色定义与单步执行
  runner.py         # 角色执行器：Direct / CrewAI 两种跑法
  pipeline.py       # 两组对话循环编排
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
