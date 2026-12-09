# 数据说明

本目录不存放数据集本身。运行：

```bash
python scripts/download_data.py
```

会从 Hugging Face 下载 FinanceBench 公开样本到 `data/financebench_merged.jsonl`（150 题）。

- 来源：https://huggingface.co/datasets/PatronusAI/financebench
- 许可：CC BY-NC 4.0，仅限非商业学习用途
- 字段：`financebench_id`、`company`、`doc_name`、`question`、`answer`、`evidence`
  （含 `evidence_text`、`evidence_page_num`、`evidence_text_full_page`）、
  `question_type`、`question_reasoning` 等
