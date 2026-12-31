"""Checks what the readers ran and saw, and counts their tokens.

Usage from the repository root:
    uv run python -m experiments.multihiertt.agent_pilot.reorder.audit \
        --tool=/path/to/ask transcript.jsonl [transcript.jsonl ...]

A transcript is the file the agent program writes, one message per line. It
is not part of the repository.
"""

import argparse
import collections
import json
import pathlib
import re

from experiments.multihiertt.agent_pilot import audit as pilot_audit

# Dollars per million tokens, as in the note of the pilot.
_PRICES = {
    "input_tokens": 4.0,
    "cache_creation_input_tokens": 5.0,
    "cache_read_input_tokens": 0.2,
    "output_tokens": 20.0,
}
_PAGE_END = re.compile(r"===== END OF PAGE (\d+) OF (\d+) OF (Q\d{3}) =====")
_PAGE_START = re.compile(r"QUESTION (Q\d{3}): ")


def price(tokens: dict[str, int]) -> float:
    """Returns the estimated price in dollars."""
    return sum(tokens[k] * dollars for k, dollars in _PRICES.items()) / 1e6


def find_whole_pages(text: str) -> set[tuple[str, int, int]]:
    """Returns (question, page, page count) of all pages shown uncut."""
    starts = _PAGE_START.findall(text)
    ends = _PAGE_END.findall(text)
    if len(starts) != len(ends) or "truncated" in text:
        return set()
    return {(handle, int(page), int(count)) for page, count, handle in ends}


def _text_of(content: object) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        block.get("text", "")
        for block in content or []
        if isinstance(block, dict)
    )


def main() -> None:
    """Prints other commands, incomplete questions and tokens."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("transcripts", nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    totals: collections.Counter = collections.Counter()
    models, whole = set(), set()
    for path in args.transcripts:
        usage_by_message: dict[str, dict] = {}
        others = []
        for line in path.open(encoding="utf-8"):
            message = json.loads(line).get("message") or {}
            blocks = message.get("content") or []
            if message.get("role") == "assistant":
                usage_by_message[message["id"]] = message.get("usage") or {}
                models.add(message.get("model"))
            for block in blocks if isinstance(blocks, list) else []:
                if block.get("type") == "tool_result":
                    whole |= find_whole_pages(_text_of(block["content"]))
                if block.get("type") != "tool_use":
                    continue
                command = block["input"].get("command")
                if block["name"] == "SubagentHandback":
                    continue  # The final report to the main session.
                if block["name"] != "Bash" or command is None:
                    others.append(f"{block['name']} {block['input']}")
                    continue
                others += pilot_audit.find_other_commands(command, args.tool)
        for usage in usage_by_message.values():
            totals.update({key: usage.get(key) or 0 for key in _PRICES})
        if others:
            print(f"{path.name}: not the tool: {others}")
    pages = collections.defaultdict(set)
    for handle, page, count in whole:
        pages[handle, count].add(page)
    complete = {h for (h, count), seen in pages.items() if len(seen) == count}
    print(f"{len(args.transcripts)} transcripts, {len(models)} model(s)")
    print(f"{len(complete)} questions with every page shown uncut")
    print(f"tokens: {dict(totals)}, {price(totals):.2f} dollars")
    for key, value in totals.items():
        print(f"  {key} per question: {value / max(len(complete), 1):,.0f}")


if __name__ == "__main__":
    main()
