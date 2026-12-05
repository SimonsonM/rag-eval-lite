import json
import shlex
import subprocess

from rag_eval.loader import validate_result


def run_questions(questions, command, timeout=60):
    args = shlex.split(command)
    if not args:
        raise ValueError("--cmd needs a command.")
    results = {}
    errors = {}
    for question in questions:
        identifier = question["id"]
        try:
            process = subprocess.run(
                args, input=json.dumps({"id": identifier, "question": question["question"]}) + "\n",
                text=True, capture_output=True, timeout=timeout, check=False,
            )
            if process.returncode:
                raise ValueError(f"Command exited with status {process.returncode}.")
            lines = process.stdout.splitlines()
            if len(lines) != 1:
                raise ValueError("Command must print one JSON result line.")
            result = validate_result(json.loads(lines[0]))
            if result["id"] != identifier:
                raise ValueError("Result id does not match the question id.")
            results[identifier] = result
        except subprocess.TimeoutExpired:
            errors[identifier] = f"Timed out after {timeout} seconds."
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors[identifier] = str(exc)
    return results, errors

