import argparse
import json
import sys
from pathlib import Path

import yaml

from rag_eval.judge import judge_answer
from rag_eval.loader import load_questions, load_results
from rag_eval.metrics import METRICS, averages, score_question
from rag_eval.report import compare, render
from rag_eval.runner import run_questions


def build_report(questions, results, judge=None, model=None, context_chars=12000):
    rows = []
    missing = []
    judge_errors = []
    for question in questions:
        identifier = question["id"]
        result = results.get(identifier)
        scores = score_question(question, result)
        row = {"id": identifier, "scores": scores}
        if result is None:
            row["missing"] = True
            missing.append(identifier)
            if judge:
                scores["groundedness"] = 0.0
        elif judge:
            judgment = judge_answer(result, judge, model, context_chars)
            if "judge_error" in judgment:
                row["judge_error"] = judgment["judge_error"]
                judge_errors.append(identifier)
            else:
                scores["groundedness"] = judgment["groundedness"]
                row["sentences"] = judgment["sentences"]
        rows.append(row)
    return {"questions": rows, "averages": averages(rows), "missing": missing,
            "judge_errors": judge_errors}


def add_score_options(parser):
    parser.add_argument("--no-judge", action="store_true", help="Skip groundedness scoring.")
    parser.add_argument("--judge", choices=("ollama", "anthropic", "openai"), default="ollama")
    parser.add_argument("--judge-model", help="Model name for the judge.")
    parser.add_argument("--context-chars", type=int, default=12000,
                        help="Maximum retrieved-text characters per question.")
    parser.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    parser.add_argument("--fail-under", action="append", default=[], metavar="METRIC=VALUE",
                        help="Exit with status 1 when an average is below this value.")


def thresholds(values):
    checks = []
    for value in values:
        try:
            key, raw = value.split("=", 1)
            number = float(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid threshold: {value}. Use METRIC=VALUE.") from exc
        if key not in METRICS or not 0 <= number <= 1:
            raise ValueError(f"Invalid threshold: {value}. Use a metric and a value from 0 to 1.")
        checks.append((key, number))
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rag-eval", description="Score RAG answers and retrieval.")
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="Score saved results.")
    score.add_argument("questions")
    score.add_argument("results")
    add_score_options(score)
    run = commands.add_parser("run", help="Run a command for each question, then score its results.")
    run.add_argument("questions")
    run.add_argument("--cmd", required=True, help="Command that reads one question and prints one result.")
    run.add_argument("-o", "--output", help="Save result lines to this file.")
    run.add_argument("--timeout", type=float, default=60, help="Seconds allowed per question.")
    add_score_options(run)
    comparison = commands.add_parser("compare", help="Compare two saved JSON score reports.")
    comparison.add_argument("a")
    comparison.add_argument("b")
    comparison.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            a = json.loads(Path(args.a).read_text(encoding="utf-8"))
            b = json.loads(Path(args.b).read_text(encoding="utf-8"))
            if not all(isinstance(x, dict) and isinstance(x.get("averages"), dict)
                       for x in (a, b)):
                raise ValueError("Both score files need an averages object.")
            print(compare(a, b, args.format))
            return 0
        if args.context_chars < 0:
            raise ValueError("--context-chars must be zero or greater.")
        checks = thresholds(args.fail_under)
        questions = load_questions(args.questions)
        if args.command == "score":
            results = load_results(args.results)
            errors = {}
        else:
            if args.timeout <= 0:
                raise ValueError("--timeout must be greater than zero.")
            results, errors = run_questions(questions, args.cmd, args.timeout)
            if args.output:
                Path(args.output).write_text(
                    "".join(json.dumps(item) + "\n" for item in results.values()), encoding="utf-8"
                )
        report = build_report(questions, results, None if args.no_judge else args.judge,
                              args.judge_model, args.context_chars)
        if errors:
            report["run_errors"] = errors
        print(render(report, args.format))
        return int(any(report["averages"].get(key, 0) < limit for key, limit in checks))
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError, json.JSONDecodeError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

