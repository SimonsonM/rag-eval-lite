import json
from pathlib import Path

import yaml


def load_questions(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise TypeError("Questions file needs a questions list.")
    seen = set()
    for item in data["questions"]:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(key), str) and item[key] for key in ("id", "question")
        ):
            raise ValueError("Each question needs a nonempty id and question.")
        if item["id"] in seen:
            raise ValueError(f"Duplicate question id: {item['id']}")
        seen.add(item["id"])
        for key in ("expected_sources", "expected_facts"):
            value = item.get(key, [])
            if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
                raise ValueError(f"{item['id']}: {key} must be a list of strings.")
    return data["questions"]


def validate_result(item):
    if not isinstance(item, dict) or not all(
        isinstance(item.get(key), str) for key in ("id", "answer")
    ):
        raise ValueError("Each result needs a string id and answer.")
    retrieved = item.get("retrieved")
    if not isinstance(retrieved, list) or any(
        not isinstance(doc, dict)
        or not isinstance(doc.get("source"), str)
        or not isinstance(doc.get("text"), str)
        for doc in retrieved
    ):
        raise ValueError(f"{item['id']}: retrieved must contain source and text strings.")
    if "cited" in item and (
        not isinstance(item["cited"], list)
        or any(not isinstance(x, str) for x in item["cited"])
    ):
        raise ValueError(f"{item['id']}: cited must be a list of strings.")
    return item


def load_results(path):
    results = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = validate_result(json.loads(line))
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Result line {number}: {exc}") from exc
        if item["id"] in results:
            raise ValueError(f"Duplicate result id: {item['id']}")
        results[item["id"]] = item
    return results

