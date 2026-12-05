import json
import sys
from pathlib import Path


def main():
    question = json.loads(sys.stdin.readline())
    words = set(question["question"].lower().split())
    docs = []
    for path in (Path(__file__).parent / "docs").glob("*.md"):
        text = path.read_text(encoding="utf-8")
        score = sum(word.strip("?.") in text.lower() for word in words)
        docs.append((score, path.name, text))
    docs.sort(reverse=True)
    source = docs[0][1]
    answer = docs[0][2].split(".")[0] + "."
    print(json.dumps({"id": question["id"], "answer": answer,
                      "retrieved": [{"source": name, "text": text} for _, name, text in docs],
                      "cited": [source]}))


if __name__ == "__main__":
    main()

