"""Small offline tokenizer based only on regular expressions."""

import re
from typing import List

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def tokenize(text: str) -> List[str]:
    """Normalize a message and return its word-like tokens."""
    return _TOKEN_PATTERN.findall(text.lower())
