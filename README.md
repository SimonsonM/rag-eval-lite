# rag-eval-lite

Score retrieval, citations, expected facts, and answer support for a set of RAG questions. Python 3.11 or newer is required.

## Install and try it

```sh
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/rag-eval run examples/questions.yaml --cmd '.venv/bin/python examples/simple_rag.py' --no-judge
```

The example retriever ranks three small policy documents by word overlap. It doesn't call a model, and it's naive on purpose so the report has something to catch.

## Inputs

Put questions in a YAML file:

```yaml
questions:
  - id: refund-window
    question: How long do customers have to return shoes?
    expected_sources: [policies/returns.md]
    expected_facts: ["30 days"]
```

`expected_sources` and `expected_facts` may be omitted. Any expected source in the retrieved list counts as a hit. Facts are matched as case-insensitive substrings of the answer.

Saved results use JSON Lines, with one object per question:

```json
{"id":"refund-window","answer":"Returns are accepted for 30 days.","retrieved":[{"source":"policies/returns.md","text":"Shoes can be returned within 30 days."}],"cited":["policies/returns.md"]}
```

`retrieved` is ranked from first to last. `cited` is optional. If it is absent, citation scores are omitted for that question. Missing result IDs appear in the report and score zero.

Score a saved file or run a command for each question:

```sh
rag-eval score questions.yaml results.jsonl --no-judge
rag-eval run questions.yaml --cmd 'python my_rag.py' -o results.jsonl --no-judge
```

For `run`, the command receives `{"id":"...","question":"..."}` on standard input and must print one result object on standard output. It starts once per question. Use `--timeout SECONDS` to change the 60-second limit.

## Scores

| Metric | Meaning |
| --- | --- |
| `hit@1`, `hit@3`, `hit@5` | At least one expected source appears in the first 1, 3, or 5 retrieved documents. |
| `mrr` | Reciprocal rank of the first expected source; zero when none is found. |
| `citation_precision` | Share of cited sources that appear in the retrieved documents. |
| `citation_recall` | Share of expected sources that are cited. |
| `facts` | Share of expected fact strings found in the answer, ignoring case. |
| `groundedness` | Share of answer sentences that the judge marks as stated by retrieved text. |

All scores run from zero to one. A metric only applies where it can: a question with no `expected_sources` gets no hit@k or MRR, one with no `expected_facts` gets no facts score, and a result with no `cited` list gets no citation scores. Averages cover only the questions where a metric applies. A missing result scores zero on everything that would have applied.

This is a real run of the example, with the default local judge:

```text
id           hit@1  hit@3  hit@5  mrr   citation_precision  citation_recall  facts  groundedness
returns      0.00   1.00   1.00   0.50  1.00                0.00             0.00   1.00
shipping     1.00   1.00   1.00   1.00  1.00                1.00             1.00   1.00
broken-sole  1.00   1.00   1.00   1.00  1.00                1.00             1.00   1.00
late-return  1.00   1.00   1.00   1.00  1.00                1.00             1.00   1.00
average      0.75   1.00   1.00   0.88  1.00                0.75             0.75   1.00
```

The `returns` row is the interesting one. The warranty doc also mentions shoes, so it ranked first and the answer came from it. Groundedness is still 1.00 because the answer matches what was retrieved. It's grounded and wrong. That's why groundedness alone isn't enough, and why hit@1 and facts are in the same table.

## Judge and output

Groundedness uses Ollama by default, with `qwen2.5:14b` and `OLLAMA_HOST` if set. Use `--judge anthropic --judge-model MODEL` with `ANTHROPIC_API_KEY`, or `--judge openai --judge-model MODEL` with `OPENAI_API_KEY`. OpenAI defaults to `gpt-4o-mini`. Each answer makes one judge request; invalid JSON gets one retry. Ollama can run locally. Anthropic and OpenAI use paid APIs and may charge for each request, including retries. `--no-judge` runs only the free, deterministic scores. A judge can be wrong, so spot-check its sentence decisions.

The judge sees at most 12,000 characters of retrieved text per question. Set `--context-chars N` to change that limit. Invalid judge output is listed as a judge error in the report.

Use `--format markdown` for a Markdown table. Save JSON scores and compare two runs with:

```sh
rag-eval score questions.yaml results.jsonl --no-judge --format json > scores.json
rag-eval compare before.json scores.json
```

`compare` shows each average from both files and the change from the first to the second. For CI, add one or more thresholds. Exit status is 1 when an average is below a threshold and 2 for bad input:

```sh
rag-eval score questions.yaml results.jsonl --no-judge --fail-under hit@3=0.8 --fail-under facts=0.7
```

`examples/synapse_adapter.py` runs retrieval against a [Synapse](https://github.com/SimonsonM/synapse) vault. Synapse retrieves but doesn't write answers, so score it with `--no-judge` and leave `expected_facts` out of the questions. It uses the same `SYNAPSE_VAULT` and `SYNAPSE_STATE` settings as Synapse.

## Development

```sh
.venv/bin/ruff check .
.venv/bin/pytest
```
