from rag_eval.metrics import averages, score_question


def test_question_without_facts_has_no_facts_score():
    scores = score_question({"id": "a", "expected_sources": ["x.md"]},
                            {"answer": "", "retrieved": [{"source": "x.md", "text": ""}]})
    assert "facts" not in scores
    assert scores["hit@1"] == 1.0


def test_question_without_expected_sources_has_no_retrieval_scores():
    scores = score_question({"id": "a", "expected_facts": ["30 days"]},
                            {"answer": "30 days", "retrieved": []})
    assert set(scores) == {"facts"}


def test_averages_skip_questions_where_metric_does_not_apply():
    rows = [{"scores": {"facts": 1.0}}, {"scores": {"hit@1": 0.0}}]
    assert averages(rows) == {"facts": 1.0, "hit@1": 0.0}


def test_missing_result_is_zero_only_where_it_applies():
    assert score_question({"id": "a", "expected_facts": ["x"]}, None) == {
        "citation_precision": 0.0, "facts": 0.0}
