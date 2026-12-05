import json
import os
import re
from importlib.resources import files

import httpx


def split_sentences(answer):
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", answer.strip()) if part.strip()]


def request_judgment(provider, model, prompt, context, answer):
    content = f"{prompt}\n\nRetrieved text:\n{context}\n\nAnswer:\n{answer}"
    if provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        response = httpx.post(
            f"{host}/api/chat",
            json={"model": model, "messages": [{"role": "user", "content": content}],
                  "stream": False, "format": "json", "options": {"temperature": 0}},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
    if provider == "anthropic":
        token = os.environ.get("ANTHROPIC_API_KEY")
        if not token:
            raise ValueError("ANTHROPIC_API_KEY is required for the Anthropic judge.")
        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": token, "anthropic-version": "2023-06-01"},
            json={"model": model, "max_tokens": 2048, "temperature": 0,
                  "messages": [{"role": "user", "content": content}]},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["content"][0]["text"]
    token = os.environ.get("OPENAI_API_KEY")
    if not token:
        raise ValueError("OPENAI_API_KEY is required for the OpenAI judge.")
    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={"model": model, "temperature": 0, "response_format": {"type": "json_object"},
              "messages": [{"role": "user", "content": content}]},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def judge_answer(result, provider="ollama", model=None, context_chars=12000):
    models = {"ollama": "qwen2.5:14b", "anthropic": None, "openai": "gpt-4o-mini"}
    model = model or models[provider]
    if not model:
        raise ValueError("--judge-model is required for the Anthropic judge.")
    sentences = split_sentences(result["answer"])
    if not sentences:
        return {"groundedness": 0.0, "sentences": []}
    context = "\n".join(f"[{doc['source']}] {doc['text']}" for doc in result["retrieved"])
    context = context[:context_chars]
    prompt = files("rag_eval").joinpath("prompts/judge.txt").read_text(encoding="utf-8")
    sources = {doc["source"] for doc in result["retrieved"]}
    for _ in range(2):
        try:
            data = json.loads(request_judgment(provider, model, prompt, context, result["answer"]))
            items = data["sentences"]
            if not isinstance(items, list) or len(items) != len(sentences):
                raise ValueError("Judge returned the wrong number of sentences.")
            for expected, item in zip(sentences, items):
                if (
                    not isinstance(item, dict)
                    or item.get("text", "").strip() != expected
                    or type(item.get("supported")) is not bool
                    or (item.get("source") is not None and item["source"] not in sources)
                    or (item["supported"] and item.get("source") not in sources)
                ):
                    raise ValueError("Judge returned an invalid sentence.")
            return {"groundedness": sum(item["supported"] for item in items) / len(items),
                    "sentences": items}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return {"judge_error": "Judge returned invalid JSON."}

