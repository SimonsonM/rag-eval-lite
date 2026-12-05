import json

from rag_eval.metrics import METRICS


def cell(value):
    return "—" if value is None else f"{value:.2f}"


def render(report, fmt="text"):
    if fmt == "json":
        return json.dumps(report, indent=2, ensure_ascii=False)
    keys = [key for key in METRICS if key in report["averages"]]
    headers = ["id", *keys]
    records = [
        [row["id"] + (" (missing)" if row.get("missing") else ""),
         *(cell(row["scores"].get(key)) for key in keys)]
        for row in report["questions"]
    ]
    records.append(["average", *(cell(report["averages"][key]) for key in keys)])
    if fmt == "markdown":
        lines = ["| " + " | ".join(headers) + " |",
                 "| " + " | ".join("---" for _ in headers) + " |"]
        lines += ["| " + " | ".join(record) + " |" for record in records]
    else:
        widths = [max(len(record[i]) for record in [headers, *records]) for i in range(len(headers))]
        lines = ["  ".join(value.ljust(widths[i]) for i, value in enumerate(headers))]
        lines += ["  ".join(value.ljust(widths[i]) for i, value in enumerate(record))
                  for record in records]
    if report.get("missing"):
        lines.append("Missing results: " + ", ".join(report["missing"]))
    if report.get("judge_errors"):
        lines.append("Judge errors: " + ", ".join(report["judge_errors"]))
    if report.get("run_errors"):
        lines += [f"{key}: {value}" for key, value in report["run_errors"].items()]
    return "\n".join(lines)


def compare(a, b, fmt="text"):
    keys = [key for key in METRICS if key in a["averages"] or key in b["averages"]]
    rows = [{"metric": key, "a": a["averages"].get(key), "b": b["averages"].get(key),
             "delta": (b["averages"].get(key) - a["averages"].get(key))
             if key in a["averages"] and key in b["averages"] else None} for key in keys]
    if fmt == "json":
        return json.dumps({"comparisons": rows}, indent=2)
    values = [[row["metric"], cell(row["a"]), cell(row["b"]),
               f"{row['delta']:+.2f}" if row["delta"] is not None else "—"] for row in rows]
    if fmt == "markdown":
        return "\n".join(["| metric | a | b | delta |", "| --- | --- | --- | --- |",
                          *("| " + " | ".join(row) + " |" for row in values)])
    return "\n".join(["metric  a  b  delta", *("  ".join(row) for row in values)])

