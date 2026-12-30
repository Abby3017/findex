"""Keeps the limits, letter codes and log of one question."""

import dataclasses
import json
import pathlib
import random
import string
import time

MAX_SEARCHES = 5
MAX_READS = 15
MAX_ANSWERS = 15
_CODE_LENGTH = 3


class RefusedError(Exception):
    """The request breaks a rule. The message is shown to the agent."""


@dataclasses.dataclass
class Session:
    """The state of one question.

    Attributes:
        handle: The name of the question, such as "Q01".
        path: The file that holds the state.
        codes: The passage behind every letter code given out so far.
        searches: Calls of `search` and `related` so far.
        read: Codes of the passages read so far.
        is_done: Whether an answer was handed in.
    """

    handle: str
    path: pathlib.Path
    codes: dict[str, int] = dataclasses.field(default_factory=dict)
    searches: int = 0
    read: list[str] = dataclasses.field(default_factory=list)
    is_done: bool = False

    @classmethod
    def open(cls, handle: str, state_dir: pathlib.Path) -> "Session":
        """Loads the session of `handle`, or starts a new one."""
        path = state_dir / "sessions" / f"{handle}.json"
        session = cls(handle, path)
        if path.exists():
            session.__dict__.update(json.loads(path.read_text("utf-8")))
        return session

    def save(self) -> None:
        """Writes the state to its file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            key: value
            for key, value in self.__dict__.items()
            if key not in ("handle", "path")
        }
        self.path.write_text(json.dumps(state), "utf-8")

    def log(self, action: str, **details: object) -> None:
        """Adds one line with a time stamp to the log of the question."""
        entry = {"time": round(time.time(), 1), "handle": self.handle}
        entry |= {"action": action} | details
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".log").open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")

    def code_for(self, passage: int) -> str:
        """Returns the letter code of a passage, and makes one if needed.

        Codes are random, so they say nothing about the passage or its rank.
        """
        for code, known in self.codes.items():
            if known == passage:
                return code
        generator = random.Random(f"{self.handle} {len(self.codes)}")
        while True:
            letters = generator.choices(string.ascii_uppercase, k=_CODE_LENGTH)
            code = "".join(letters)
            if code not in self.codes:
                self.codes[code] = passage
                return code

    def passage_for(self, code: str) -> int:
        """Returns the passage behind a code that was given out before."""
        self._require_open()
        if code not in self.codes:
            raise RefusedError(f"Unknown code {code!r} for {self.handle}.")
        return self.codes[code]

    def count_search(self) -> None:
        """Uses up one call of `search` or `related`."""
        self._require_open()
        if self.searches >= MAX_SEARCHES:
            raise RefusedError(
                f"All {MAX_SEARCHES} search and related calls are used."
            )
        self.searches += 1

    def count_read(self, code: str) -> None:
        """Uses up one read, unless the passage was read before."""
        if code in self.read:
            return
        if len(self.read) >= MAX_READS:
            raise RefusedError(f"All {MAX_READS} reads are used.")
        self.read.append(code)

    def _require_open(self) -> None:
        if self.is_done:
            raise RefusedError(f"{self.handle} was already answered.")
