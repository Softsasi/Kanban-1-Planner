"""Smoke & schema evaluation script for Kanban-1-Planner."""

import json
import sys
from inference import predict

SAMPLE_PROMPT = 'Create a 3-column sprint board (Backlog, In Progress, Done) for launching a payment gateway.'
JSON_MODE = True


def main():
    output = predict(SAMPLE_PROMPT).strip()
    print("Output:", output)
    assert len(output) > 0, "Empty model output"
    assert "<think>" not in output, "Unexpected <think> tag in output"
    if JSON_MODE:
        parsed = json.loads(output)
        print("Valid JSON parsed:", type(parsed).__name__)
    print("PASS: Kanban-1-Planner evaluation succeeded.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
