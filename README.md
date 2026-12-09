# finance-multi-agent

CrewAI + LlamaIndex 财报分析多 Agent：问一个财报问题，系统自己找数、计算，并给出**带证据页码引用**的答案。

## 项目目标

投研场景里最常见的失败不是模型不会算，而是数字找错了页、算错了口径、答案没出处。本项目把流程拆成可校验的角色分工，并用公开基准量化每一步的增益，而不是只做一个能聊天的 demo。

## 架构（目标形态）

```
用户问题
   │
   ▼
┌─────────────┐   LlamaIndex 混合检索（BM25 + 向量 + rerank）
│ 数据定位员   │ ─────────────────────────────► 财报段落/表格（带 doc_name + 页码）
└─────────────┘
   │ 证据片段
   ▼
┌─────────────┐   数值运算走工具（Python 计算），不靠模型心算
│  计算员     │
└─────────────┘
   │ 计算过程 + 结果
   ▼
┌─────────────┐   独立复算 + 核对每个数字的证据页码，对不上就打回
│  验证员     │
└─────────────┘
   │
   ▼
┌─────────────┐
│  报告员     │ ──► 答案 + 引用（公司 / 财报名 / 页码）
└─────────────┘
```

CrewAI 负责角色编排与任务流，LlamaIndex 负责文档接入、索引与检索。

## 当前进度：第一块（数据接入 + 单 Agent 基线）

按最小可控原则分块推进。第一块只做地基，先拿到可对比的基线数字，再叠多 Agent：

- [x] FinanceBench 公开样本下载脚本与数据解析（`scripts/download_data.py`、`src/finance_agent/data.py`）
- [x] LlamaIndex 索引构建：证据页为语料块，元数据带 `doc_name` / `page_num`（`src/finance_agent/index.py`）
- [x] 单 Agent RAG 基线：BM25 检索 → 模型回答 → 附引用页码（`src/finance_agent/baseline.py`）
- [x] 评估脚本：答对率计分，支持抽样 N 题控制成本（`scripts/evaluate.py`）
- [ ] 第二块：CrewAI 四角色编排（定位 / 计算 / 验证 / 报告）
- [ ] 第三块：全量财报 PDF 接入（替代证据页语料）、混合检索 + rerank
- [ ] 第四块：基线 vs 多 Agent 对照评估与误差分析

**已知限制**：第一块的语料是 150 题的证据页集合（约 190 页），检索难度低于在完整财报 PDF 里找页。这个取舍是为了先验证「检索→回答→引用→计分」整条链路；第三块换成全量 PDF 后，指标才代表真实场景难度，README 会同步更新口径。

## 评估方法

- 数据集：FinanceBench 公开样本 150 题（见下）
- 指标：答对率。计分规则见 `src/finance_agent/evaluate.py`：数值型答案抽取数字后按相对容差比对，非数值答案做归一化文本比对；同时统计引用页码命中率（答案引用的页码是否包含金标证据页）
- 成本控制：`scripts/evaluate.py --limit N` 抽样跑，先小样本验证链路再全量
- 对照：同一评估脚本跑单 Agent 基线与多 Agent 版本，差值即多 Agent 增益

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

# 跑基线评估（先抽样 5 题）
python scripts/evaluate.py --limit 5

# 单元测试（不依赖模型与网络）
python -m pytest tests/ -q
```

## 目录结构

```
src/finance_agent/
  data.py       # FinanceBench 样本解析
  index.py      # LlamaIndex 索引与 BM25 检索
  baseline.py   # 单 Agent RAG 基线（检索→回答→引用）
  evaluate.py   # 计分逻辑（数值容差 / 文本归一化 / 页码命中）
  llm.py        # OpenAI 兼容模型客户端（环境变量配置）
scripts/
  download_data.py
  evaluate.py
tests/          # 离线单元测试
data/           # 仅下载说明，数据集不入库
```
