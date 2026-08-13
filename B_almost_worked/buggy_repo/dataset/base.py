"""Dataset primitives for labeled intent messages."""

from typing import List, Sequence, Tuple

from torch import Tensor
from torch.utils.data import Dataset


class IntentDataset(Dataset[Tuple[List[int], int]]):
    """Stores already encoded variable-length messages and integer labels."""

    def __init__(self, examples: Sequence[Tuple[List[int], int]]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Tuple[List[int], int]:
        return self.examples[index]
