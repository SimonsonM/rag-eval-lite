"""Retrieval-only adapter for Synapse (github.com/SimonsonM/synapse).

Reads one question as JSON on stdin and prints one result line. Synapse
retrieves but doesn't write answers, so this scores retrieval only: run
rag-eval with --no-judge, and leave expected_facts out of your questions.

Needs Synapse installed, an indexed vault, and Ollama running. Uses the same
SYNAPSE_VAULT and SYNAPSE_STATE settings as Synapse itself.
"""

import json
import os
import sys
from pathlib import Path


def main():
    try:
        from synapse.embeddings import OllamaEmbedder
        from synapse.graph import load_graph
        from synapse.retrievers.hybrid import hybrid_search
        from synapse.vector_store import VectorStore
    except ImportError as exc:
        raise SystemExit("Synapse isn't installed. pip install it from github.com/SimonsonM/synapse") from exc

    vault = Path(os.getenv("SYNAPSE_VAULT", "~/vault")).expanduser()
    state = Path(os.getenv("SYNAPSE_STATE", "~/.synapse")).expanduser()
    graph = load_graph(state / "graph.pkl")
    if graph is None:
        raise SystemExit("No Synapse graph found. Run `synapse index` first.")

    item = json.loads(sys.stdin.readline())
    store = VectorStore(path=os.getenv("SYNAPSE_CHROMA_PATH") or str(state / "chroma"))
    results = hybrid_search(item["question"], OllamaEmbedder(), store, graph, k=5)

    retrieved = []
    for r in results:
        note = vault / r.path
        text = note.read_text(encoding="utf-8", errors="replace") if note.is_file() else r.snippet
        retrieved.append({"source": r.path, "text": text})
    print(json.dumps({"id": item["id"], "answer": "", "retrieved": retrieved}))


if __name__ == "__main__":
    main()
