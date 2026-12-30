"""Checks that agents used only the tool, and counts their tokens.

Usage from the repository root:
    uv run python -m experiments.multihiertt.agent_pilot.audit \
        --tool=/path/to/ask transcript.jsonl [transcript.jsonl ...]

A transcript is the file the agent program writes, one message per line. It
is read by this script only and is not part of the repository.
"""

import argparse
import collections
import json
import pathlib
import re

# Shell parts that only join tool calls or cut what is printed.
_HARMLESS = re.compile(
    r"^(?:head|tail|grep|cut|sed -n|echo|sleep|true|done|do|fi|wait)\b|^$"
)


def find_other_commands(command: str, tool: str) -> list[str]:
    """Returns the parts of a shell command that do not call the tool."""
    without_answers = re.sub(
        r"<<\s*'?(\w+)'?.*?\n\1\b", "", command, flags=re.DOTALL
    )
    without_quotes = re.sub(r'"[^"]*"|\'[^\']*\'', "TEXT", without_answers)
    parts = re.split(r"\|\||&&|[;|&\n]", without_quotes)
    return [
        part.strip()
        for part in parts
        if not part.strip().startswith(tool)
        and not _HARMLESS.match(part.strip())
    ]


def main() -> None:
    """Prints suspicious commands and token counts of every transcript."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("transcripts", nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    for path in args.transcripts:
        usage_by_message: dict[str, dict] = {}
        handles, others = collections.Counter(), []
        for line in path.open(encoding="utf-8"):
            message = json.loads(line).get("message") or {}
            if message.get("role") != "assistant":
                continue
            usage_by_message[message.get("id")] = message.get("usage") or {}
            for block in message.get("content") or []:
                if not isinstance(block, dict) or block["type"] != "tool_use":
                    continue
                command = block["input"].get("command")
                if block["name"] != "Bash" or command is None:
                    others.append(f"{block['name']} {block['input']}")
                    continue
                handles.update(re.findall(r"\bQ\d\d\b", command))
                others += find_other_commands(command, args.tool)
        totals = collections.Counter()
        for usage in usage_by_message.values():
            for key, value in usage.items():
                if key.endswith("_tokens") and isinstance(value, int):
                    totals[key] += value
        print(f"{path.name}: {sorted(handles)}")
        print(f"  turns: {len(usage_by_message)}, tokens: {dict(totals)}")
        print(f"  not the tool: {others or 'nothing'}")


if __name__ == "__main__":
    main()
