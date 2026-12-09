import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_agent.evaluate import (
    ScoreSummary,
    answer_correct,
    citation_hit,
    extract_numbers,
    format_citation,
    parse_citations,
)


def test_extract_numbers():
    assert extract_numbers("$1,577.00 million") == [1577.0]
    assert extract_numbers("no numbers here") == []


def test_numeric_match_with_tolerance():
    assert answer_correct("Capital expenditure was $1,577 million.", "$1577.00")
    assert answer_correct("约 1580", "$1577.00")  # 相对误差 <1%
    assert not answer_correct("Capital expenditure was $2,000 million.", "$1577.00")


def test_percent_match_both_forms():
    assert answer_correct("毛利率 12.5%", "12.5%")
    assert answer_correct("毛利率 0.125", "12.5%")


def test_text_match():
    assert answer_correct("The segment is Industrial.", "Industrial")
    assert not answer_correct("The segment is Consumer.", "Industrial")


def test_citation_format_and_parse():
    text = f"收入增长 {format_citation('3M_2018_10K', 59)}，利润 {format_citation('AMD_2022_10K', 12)}"
    assert parse_citations(text) == [("3M_2018_10K", 59), ("AMD_2022_10K", 12)]


def test_citation_hit():
    gold = {("3M_2018_10K", 59)}
    assert citation_hit([("3M_2018_10K", 59)], gold)
    assert not citation_hit([("3M_2018_10K", 60)], gold)


def test_score_summary():
    s = ScoreSummary(total=4, correct=3, citation_hits=2)
    assert s.accuracy == 0.75
    assert s.citation_rate == 0.5
