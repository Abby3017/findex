"""Gathers the logs and answers of all questions into two files.

Usage from the repository root:
    uv run python -m experiments.multihiertt.agent_pilot.collect \
        --state_dir=/path/to/scratch/state [--output_dir=/path/to/folder]

It reads no label. `passage` and `shown` are places in the order of a hash
of the passage text, not ids.
"""

import argparse
import json
import pathlib

_OUTPUT_DIR = pathlib.Path(__file__).parent


def main() -> None:
    """Writes answers.jsonl and log.jsonl, by default next to this file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state_dir", type=pathlib.Path, required=True)
    parser.add_argument("--output_dir", type=pathlib.Path, default=_OUTPUT_DIR)
    args = parser.parse_args()
    folder = args.state_dir / "sessions"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    answers, log = [], []
    for path in sorted(folder.glob("*.log")):
        entries = [json.loads(line) for line in path.open(encoding="utf-8")]
        log += [e for e in entries if e["action"] != "answer"]
        state = json.loads(path.with_suffix(".json").read_text("utf-8"))
        for entry in entries:
            if entry["action"] == "answer":
                answers.append(
                    {
                        "handle": path.stem,
                        "seconds": round(entry["time"] - entries[0]["time"]),
                        "searches": state["searches"],
                        "reads": len(state["read"]),
                        "output_characters": sum(
                            e.get("output_length", 0) for e in entries
                        ),
                        "shown": sorted(state["codes"].values()),
                        **entry["answer"],
                    }
                )
    for name, records in (("answers", answers), ("log", log)):
        text = "".join(json.dumps(r) + "\n" for r in records)
        (args.output_dir / f"{name}.jsonl").write_text(text, "utf-8")
    print(f"{len(answers)} answers, {len(log)} requests")


if __name__ == "__main__":
    main()
