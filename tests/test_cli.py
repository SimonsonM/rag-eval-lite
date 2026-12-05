import json
import sys
from pathlib import Path

from rag_eval.cli import main
from rag_eval.runner import run_questions

ROOT = Path(__file__).resolve().parents[1]


def test_example_run(capsys):
    code = main(["run", str(ROOT / "examples/questions.yaml"), "--cmd",
                 f"{sys.executable} {ROOT / 'examples/simple_rag.py'}", "--no-judge"])
    output = capsys.readouterr().out
    assert code == 0
    assert "average" in output
    assert "1.00" in output


def test_timeout():
    results, errors = run_questions([{"id": "q", "question": "Q"}],
                                    f"{sys.executable} -c 'import time; time.sleep(1)'", 0.01)
    assert not results
    assert "Timed out" in errors["q"]


def test_compare_and_threshold(tmp_path, capsys):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"averages": {"hit@1": 0.5}}))
    b.write_text(json.dumps({"averages": {"hit@1": 1.0}}))
    assert main(["compare", str(a), str(b)]) == 0
    assert "+0.50" in capsys.readouterr().out
    results = tmp_path / "results.jsonl"
    results.write_text("")
    assert main(["score", str(ROOT / "examples/questions.yaml"), str(results),
                 "--no-judge", "--fail-under", "hit@1=0.5"]) == 1
    assert main(["score", str(ROOT / "examples/questions.yaml"), str(results),
                 "--no-judge", "--fail-under", "bad=0.5"]) == 2

