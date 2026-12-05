import json

import httpx
import pytest

from rag_eval import judge

RESULT = {"answer": "First claim. Second claim!", "retrieved": [
    {"source": "a", "text": "First claim."}]}


def response(supported=True):
    return json.dumps({"sentences": [
        {"text": "First claim.", "supported": supported, "source": "a" if supported else None},
        {"text": "Second claim!", "supported": False, "source": None},
    ]})


def test_sentence_splitting():
    assert judge.split_sentences("First. Second? Third!") == ["First.", "Second?", "Third!"]


@pytest.mark.parametrize("replies,expected_calls,expected_score", [
    ([response()], 1, 0.5),
    (["bad", response()], 2, 0.5),
    (["bad", "also bad"], 2, None),
])
def test_judge_retry(monkeypatch, replies, expected_calls, expected_score):
    calls = []

    def fake(*args):
        calls.append(args)
        return replies[len(calls) - 1]

    monkeypatch.setattr(judge, "request_judgment", fake)
    result = judge.judge_answer(RESULT, context_chars=5)
    assert len(calls) == expected_calls
    assert "groundedness" not in result if expected_score is None else (
        result["groundedness"] == expected_score)
    assert "[a] F" in calls[0][3]


@pytest.mark.parametrize("provider,url,body", [
    ("ollama", "/api/chat", "message"),
    ("anthropic", "/v1/messages", "content"),
    ("openai", "/v1/chat/completions", "choices"),
])
def test_provider_http(monkeypatch, provider, url, body):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = []

    def fake_post(path, **kwargs):
        calls.append((path, kwargs))
        data = {"message": {"content": response()}, "content": [{"text": response()}],
                "choices": [{"message": {"content": response()}}]}
        return httpx.Response(200, json=data, request=httpx.Request("POST", path))

    monkeypatch.setattr(httpx, "post", fake_post)
    assert judge.request_judgment(provider, "test-model", "prompt", "context", "answer") == response()
    assert url in calls[0][0]
    assert calls[0][1]["json"]["temperature"] == 0 if provider != "ollama" else (
        calls[0][1]["json"]["options"]["temperature"] == 0)

