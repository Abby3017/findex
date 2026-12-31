"""Gathers all answers into answers.jsonl. It reads no label.

Usage from the repository root:
    uv run python -m experiments.multihiertt.agent_pilot.reorder.collect \
        --state_dir=/path/to/scratch/state

Passages are places in the order of a hash of the passage text, not ids.
"""

import argparse
import json
import pathlib

_OUTPUT = pathlib.Path(__file__).parent / "answers.jsonl"


def main() -> None:
    """Writes answers.jsonl next to this file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state_dir", type=pathlib.Path, required=True)
    state_dir = parser.parse_args().state_dir
    path = state_dir / "private" / "candidates.json"
    candidates = json.loads(path.read_text("utf-8"))
    answers = []
    for log_path in sorted((state_dir / "answers").glob("*.log")):
        log = [json.loads(line) for line in log_path.open(encoding="utf-8")]
        if log[-1]["action"] != "answer":
            continue
        known = candidates[log_path.stem]
        answer = log[-1]["answer"]
        answers.append(
            {
                "handle": log_path.stem,
                "position": known["position"],
                "seconds": round(log[-1]["time"] - log[0]["time"]),
                "pages_shown": len(log) - 1,
                "output_characters": sum(
                    e.get("output_length", 0) for e in log
                ),
                **answer,
                "passages": [known["codes"][c] for c in answer["ranking"]],
            }
        )
    text = "".join(json.dumps(answer) + "\n" for answer in answers)
    _OUTPUT.write_text(text, "utf-8")
    print(f"{len(answers)} of {len(candidates)} questions answered")


if __name__ == "__main__":
    main()
