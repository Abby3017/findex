"""The command line tool of the agent. It enforces and logs the limits.

    ask start Q01                 the question and five passages
    ask search Q01 "free text"    ten passages (counts as a search)
    ask related Q01 ABC           ten likely neighbours (counts as a search)
    ask read Q01 ABC              a whole passage (counts as a read)
    ask submit Q01 -              the final answer as JSON on standard input
"""

import argparse
import json
import pathlib
import random
import sys

import numpy as np

from experiments.multihiertt.agent_pilot import cards
from experiments.multihiertt.agent_pilot import prepare
from experiments.multihiertt.agent_pilot import session as session_lib

_RESULTS = 10


def _show(
    pilot: prepare.PilotData,
    session: session_lib.Session,
    passages: list[int],
    query: str,
) -> str:
    blocks = []
    for passage in passages:
        text = pilot.texts[passage]
        card = cards.describe(
            text, pilot.passages[passage], pilot.names[passage]
        )
        snippet = cards.find_snippet(text, query)
        code = session.code_for(passage)
        blocks.append(f"[{code}]\n  snippet: {snippet}\n{card}")
    return "\n\n".join(blocks)


def _status(session: session_lib.Session) -> str:
    searches = session_lib.MAX_SEARCHES - session.searches
    reads = session_lib.MAX_READS - len(session.read)
    return f"({searches} search/related calls and {reads} reads left)"


def _parse_answer(session: session_lib.Session, argument: str) -> dict:
    """Checks a final answer and returns it."""
    try:
        answer = json.loads(argument)
        entries = answer["passages"]
        found = [(e["code"], e["role"], e["reason"]) for e in entries]
        answer["none_fits"] = bool(answer["none_fits"])
    except (ValueError, KeyError, TypeError) as error:
        raise session_lib.RefusedError(
            f"The answer has the wrong form: {error!r}."
        ) from error
    codes = [code for code, _, _ in found]
    if len(codes) != len(set(codes)) or len(codes) > session_lib.MAX_ANSWERS:
        raise session_lib.RefusedError(
            f"Give every code once, at most {session_lib.MAX_ANSWERS}."
        )
    for code in codes:
        session.passage_for(code)
    return answer


def run(
    pilot: prepare.PilotData,
    session: session_lib.Session,
    action: str,
    argument: str,
) -> str:
    """Carries out one request and returns the text for the agent.

    Raises:
        RefusedError: If a limit is reached or the request is not valid.
    """
    question = pilot.questions[session.handle]
    if action == "start":
        passages = list(pilot.starts[session.handle])
        random.Random(session.handle).shuffle(passages)
        shown = _show(pilot, session, passages, question)
        return (
            f"QUESTION {session.handle}: {question}\n\nFive passages, in "
            f"random order:\n\n{shown}\n\n{_status(session)}"
        )
    if action == "search":
        session.count_search()
        passages = pilot.search.search(argument, _RESULTS)
        shown = _show(pilot, session, passages, argument)
        return f"{shown}\n\n{_status(session)}"
    if action == "related":
        passage = session.passage_for(argument)
        session.count_search()
        strength = pilot.index.relate(passage)
        best = np.argsort(-strength, kind="stable")[:_RESULTS]
        passages = [int(i) for i in best if strength[i] > 0]
        shown = _show(pilot, session, passages, question)
        return f"{shown}\n\n{_status(session)}"
    if action == "read":
        passage = session.passage_for(argument)
        session.count_read(argument)
        return f"[{argument}]\n{pilot.texts[passage]}\n\n{_status(session)}"
    session.passage_for(next(iter(session.codes), ""))
    session_answer = _parse_answer(session, argument)
    for entry in session_answer["passages"]:
        entry["passage"] = session.codes[entry["code"]]
    session.log("answer", answer=session_answer)
    session.is_done = True
    return f"{session.handle} is saved."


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
    parser.add_argument(
        "action", choices=("start", "search", "related", "read", "submit")
    )
    parser.add_argument("question", help="such as Q01")
    parser.add_argument("argument", nargs="?", default="")
    args = parser.parse_args()
    pilot = prepare.load(args.state_dir)
    if args.question not in pilot.questions:
        sys.exit(f"Unknown question {args.question!r}.")
    if args.argument == "-":
        args.argument = sys.stdin.read()
    session = session_lib.Session.open(args.question, args.state_dir)
    try:
        output = run(pilot, session, args.action, args.argument)
    except session_lib.RefusedError as error:
        session.log("refused", request=args.action, argument=args.argument)
        sys.exit(f"REFUSED: {error}")
    session.log(args.action, argument=args.argument, output_length=len(output))
    session.save()
    print(output)


if __name__ == "__main__":
    main()
