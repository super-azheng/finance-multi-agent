import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.data import corpus_pages, load_questions, parse_row

ROW = {
    "financebench_id": "financebench_id_00001",
    "company": "3M",
    "doc_name": "3M_2018_10K",
    "question": "What is the FY2018 capital expenditure amount?",
    "answer": "$1577.00",
    "question_type": "metrics-generated",
    "question_reasoning": "Information extraction",
    "evidence": [
        {
            "evidence_text": "Purchases of PP&E (1,577)",
            "evidence_page_num": 59,
            "evidence_text_full_page": "full page text",
            "doc_name": "3M_2018_10K",
        }
    ],
}


def test_parse_row():
    q = parse_row(ROW)
    assert q.company == "3M"
    assert q.answer == "$1577.00"
    assert q.gold_pages == {("3M_2018_10K", 59)}


def test_load_questions(tmp_path):
    path = tmp_path / "sample.jsonl"
    path.write_text(json.dumps(ROW) + "\n\n" + json.dumps(ROW) + "\n", encoding="utf-8")
    questions = load_questions(path)
    assert len(questions) == 2


def test_corpus_pages_dedup():
    q = parse_row(ROW)
    pages = corpus_pages([q, q])
    assert len(pages) == 1
    assert pages[0].page_num == 59
