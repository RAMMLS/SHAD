"""Vocabulary construction and token-to-index conversion."""

from collections import Counter
from typing import Dict, Iterable, List

from config import PAD_TOKEN, UNK_TOKEN


class Vocabulary:
    """A deterministic vocabulary with reserved padding and unknown tokens."""

    def __init__(self) -> None:
        self.token_to_id: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def size(self) -> int:
        return len(self.token_to_id)

    def build(self, token_sequences: Iterable[List[str]]) -> None:
        counts = Counter(token for sequence in token_sequences for token in sequence)
        for token in sorted(counts):
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

    def encode(self, tokens: List[str]) -> List[int]:
        unknown_id = self.token_to_id[UNK_TOKEN]
        return [self.token_to_id.get(token, unknown_id) for token in tokens]
