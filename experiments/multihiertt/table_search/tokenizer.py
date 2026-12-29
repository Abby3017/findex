"""Splits text into lower-case words for keyword search."""

import re

_WORD_PATTERN = re.compile(r"[a-z0-9]+")

# Standard English function words. Nothing here comes from the questions.
STOP_WORDS = frozenset(
    "a an the of in on at for to from by with and or is are was were be been "
    "do does did what which when where how who that this those these it its "
    "as if than there will would can s much many".split()
)


def tokenize(text: str) -> list[str]:
    """Returns the lower-case words of `text` without function words."""
    words = _WORD_PATTERN.findall(text.lower())
    return [word for word in words if word not in STOP_WORDS]
