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
    r"^(?:head|tail|grep|cut|sed -n|echo|sleep|done|wait)\b[^/]*$"
    r"|^for \w+ in [\w ]+$|^cd /tmp$|^$"
)


def find_other_commands(command: str, tool: str) -> list[str]:
    """Returns the parts of a shell command that do not call the tool.

    Short forms of the tool are resolved first: a variable that holds its
    path, and "./ask" after changing to its folder.
    """
    folder, name = tool.rsplit("/", 1)
    holds_path = rf"(\w+)={re.escape(tool)}(?=[\s;&]|$)"
    for variable in re.findall(holds_path, command):
        command = command.replace(f"{variable}={tool}", "")
        command = re.sub(rf"\$\{{?{variable}\b\}}?", tool, command)
    if f"cd {folder}" in command:
        command = command.replace(f"cd {folder}", "")
        command = re.sub(rf"(?<!\S)\./{name}\b", tool, command)
    without_answers = re.sub(
        r"<<\s*'?(\w+)'?.*?\n\1\b", "", command, flags=re.DOTALL
    )
    without_quotes = re.sub(r'"[^"]*"|\'[^\']*\'', "TEXT", without_answers)
    without_quotes = without_quotes.replace("2>&1", "")
    parts = re.split(r"\|\||&&|[;|&\n]", without_quotes)
    parts = [re.sub(r"^\s*do\s", "", part).strip() for part in parts]
    return [
        part
        for part in parts
        if not part.startswith(tool) and not _HARMLESS.match(part)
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
                if block["name"] == "SubagentHandback":
                    continue  # The final report to the main session.
                command = block["input"].get("command")
                if block["name"] != "Bash" or command is None:
                    others.append(f"{block['name']} {block['input']}")
                    continue
                handles.update(re.findall(r"\bQ\d{2,3}\b", command))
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
