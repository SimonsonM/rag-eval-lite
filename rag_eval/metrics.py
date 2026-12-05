METRICS = ("hit@1", "hit@3", "hit@5", "mrr", "citation_precision", "citation_recall", "facts", "groundedness")


def _applicable(question, result):
    """Metrics that make sense for this question. A question with no expected
    sources has no hit@k, one with no expected facts has no facts score."""
    keys = []
    if question.get("expected_sources"):
        keys += ["hit@1", "hit@3", "hit@5", "mrr"]
    if result is None or "cited" in result:
        keys.append("citation_precision")
        if question.get("expected_sources"):
            keys.append("citation_recall")
    if question.get("expected_facts"):
        keys.append("facts")
    return keys


def score_question(question, result):
    if result is None:
        # Missing results count as zero on everything that would have applied.
        return {key: 0.0 for key in _applicable(question, None)}
    keys = _applicable(question, result)
    expected = set(question.get("expected_sources", []))
    sources = [doc["source"] for doc in result["retrieved"]]
    scores = {}
    if "mrr" in keys:
        rank = next((i for i, source in enumerate(sources, 1) if source in expected), None)
        scores.update({f"hit@{k}": float(rank is not None and rank <= k) for k in (1, 3, 5)})
        scores["mrr"] = 1 / rank if rank else 0.0
    if "citation_precision" in keys:
        cited = set(result["cited"])
        if cited:
            scores["citation_precision"] = len(cited & set(sources)) / len(cited)
        if "citation_recall" in keys:
            scores["citation_recall"] = len(cited & expected) / len(expected)
    if "facts" in keys:
        facts = question["expected_facts"]
        answer = result["answer"].casefold()
        scores["facts"] = sum(fact.casefold() in answer for fact in facts) / len(facts)
    return scores


def averages(rows):
    """Average each metric over the questions where it applies."""
    out = {}
    for key in METRICS:
        values = [row["scores"][key] for row in rows if key in row["scores"]]
        if values:
            out[key] = sum(values) / len(values)
    return out
