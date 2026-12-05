from rag_eval.cli import build_report
from rag_eval.metrics import score_question


def test_hit_rank_and_missing_source():
    question = {"id": "q", "expected_sources": ["right"]}
    result = {"answer": "", "retrieved": [
        {"source": "wrong", "text": ""}, {"source": "right", "text": ""}]}
    scores = score_question(question, result)
    assert (scores["hit@1"], scores["hit@3"], scores["hit@5"], scores["mrr"]) == (
        0, 1, 1, 0.5)
    result["retrieved"] = [{"source": "wrong", "text": ""}]
    assert score_question(question, result)["mrr"] == 0
    assert score_question(question, result)["hit@5"] == 0


def test_citations_and_facts():
    question = {"expected_sources": ["a", "b"], "expected_facts": ["30 DAYS", "receipt"]}
    result = {"answer": "Return within 30 days.", "retrieved": [
        {"source": "a", "text": ""}], "cited": ["a", "not-retrieved"]}
    scores = score_question(question, result)
    assert scores["citation_precision"] == 0.5
    assert scores["citation_recall"] == 0.5
    assert scores["facts"] == 0.5
    del result["cited"]
    assert "citation_precision" not in score_question(question, result)
    assert "citation_recall" not in score_question(question, result)


def test_missing_result_is_zero_and_listed():
    questions = [{"id": "q", "question": "Q", "expected_sources": ["a"]}]
    report = build_report(questions, {}, None)
    assert report["missing"] == ["q"]
    assert report["averages"]["hit@1"] == 0
    assert report["questions"][0]["missing"] is True

