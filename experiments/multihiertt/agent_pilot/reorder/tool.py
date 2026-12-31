"""The command line tool of the reader.

    ask show Q021 1      page 1 of the question and its passages
    ask submit Q021 -    the ranking as JSON on standard input, once
"""

import argparse
import json
import pathlib
import sys
import time

# The shell of the readers cuts output at 30,000 characters.
MAX_PAGE = 24_000


class RefusedError(Exception):
    """The request breaks a rule. The message is shown to the reader."""


def make_pages(passages: dict[str, str]) -> list[str]:
    """Splits the passages over pages and never cuts a passage."""
    pages = [""]
    for code, text in passages.items():
        block = f"===== PASSAGE {code} =====\n{text}\n\n"
        if pages[-1] and len(pages[-1]) + len(block) > MAX_PAGE:
            pages.append("")
        pages[-1] += block
    return pages


def check_answer(argument: str, codes: list[str]) -> dict:
    """Returns the answer if it has the right form.

    Raises:
        RefusedError: If a field is missing or a code is missing or repeated.
    """
    try:
        answer = json.loads(argument)
        ranking = [str(code) for code in answer["ranking"]]
        reason = str(answer["first_reason"])
        outside = str(answer["outside_knowledge"])
    except (ValueError, KeyError, TypeError) as error:
        raise RefusedError(f"Wrong form: {error!r}.") from error
    if sorted(ranking) != sorted(codes):
        missing = sorted(set(codes) - set(ranking))
        unknown = sorted(set(ranking) - set(codes))
        raise RefusedError(
            f"Give each of the {len(codes)} codes once. "
            f"Missing: {missing}. Unknown: {unknown}. Given: {len(ranking)}."
        )
    return {
        "ranking": ranking,
        "first_reason": reason,
        "outside_knowledge": outside,
    }


def _read_log(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def run(
    state_dir: pathlib.Path, action: str, handle: str, argument: str
) -> str:
    """Carries out one request, logs it and returns the text to print.

    Raises:
        RefusedError: If the request is not allowed.
    """
    path = state_dir / "reader" / f"{handle}.json"
    if not path.exists():
        raise RefusedError(f"Unknown question {handle!r}.")
    shown = json.loads(path.read_text("utf-8"))
    log_path = state_dir / "answers" / f"{handle}.log"
    log = _read_log(log_path)
    if any(e["action"] == "answer" for e in log):
        raise RefusedError(f"{handle} was already answered.")
    previous = shown["previous"]
    if previous and not any(
        e["action"] == "answer"
        for e in _read_log(state_dir / "answers" / f"{previous}.log")
    ):
        raise RefusedError(f"Answer {previous} first.")
    pages = make_pages(shown["passages"])
    entry = {"time": round(time.time(), 1), "handle": handle, "action": action}
    if action == "show":
        if argument not in {str(n + 1) for n in range(len(pages))}:
            raise RefusedError(f"{handle} has pages 1 to {len(pages)}.")
        output = (
            f"QUESTION {handle}: {shown['question']}\n\n"
            f"{pages[int(argument) - 1]}"
            f"===== END OF PAGE {argument} OF {len(pages)} OF {handle} ====="
        )
        entry |= {"page": int(argument), "output_length": len(output)}
    else:
        seen = {e["page"] for e in log if e["action"] == "show"}
        if len(seen) < len(pages):
            raise RefusedError(f"Read all {len(pages)} pages first.")
        answer = check_answer(argument, list(shown["passages"]))
        output = f"{handle} is saved."
        entry |= {"action": "answer", "answer": answer}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")
    return output


def main() -> None:
    """Runs one request from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--state_dir",
        type=pathlib.Path,
        required=True,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("action", choices=("show", "submit"))
    parser.add_argument("question", help="such as Q021")
    parser.add_argument("argument", help="a page number, or - for submit")
    args = parser.parse_args()
    if args.argument == "-":
        args.argument = sys.stdin.read()
    try:
        print(run(args.state_dir, args.action, args.question, args.argument))
    except RefusedError as error:
        sys.exit(f"REFUSED: {error}")


if __name__ == "__main__":
    main()
