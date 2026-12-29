from pathlib import Path 

import pytest

from insightrag.evaluation import contains_all, extract_numbers, load_questions, number_matches, score, text_matches
from insightrag.service import Answer

QUESTIONS = Path(__file__).parent.parent / "eval" / "retail_questions.yaml"


def test_number_parsing():
    assert extract_numbers("$26.3M and 1,234 units, 295K, 2.5 billion") == [26.3e6, 1234, 295e3, 2.5e9]
    assert number_matches("Revenue was about $26.28 million", 26_275_585.95, 0.02)
    assert not number_matches("Revenue was $20M", 26_275_585.95, 0.02)


def test_text_and_contains_checks():
    assert text_matches("The best month was November.", "2025-11")
    assert contains_all("The 10% cut answered ValueNest", ["10%|10 percent", "valuenest"]) == []
    assert contains_all("No reason given", ["storm"]) == ["storm"]


@pytest.mark.parametrize("q", load_questions(QUESTIONS), ids=lambda q: q["id"])
def test_every_eval_question_has_a_valid_answer_key(analyst_factory, q):
    kb = analyst_factory().kb
    for key in ("number_sql", "text_sql"):
        if key in q:
            assert kb.run_select(q[key]).iloc[0, 0] is not None
    assert "number_sql" in q or "text_sql" in q or "contains" in q


def test_scoring_marks_a_correct_answer(analyst_factory):
    a = analyst_factory()
    q = next(x for x in load_questions(QUESTIONS) if x["id"] == "q2_to_q3_drop")
    ans = Answer(question=q["question"], answer="The West region fell the most, due to the Reno DC outage.",
                 sources=[{"source": "02_incident_report_reno_dc_outage.md", "chunk_id": "x"}])
    row = score(a, q, ans)
    assert row["correct"] is True and row["source_hit"] is True
