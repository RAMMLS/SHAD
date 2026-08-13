"""CSV loading, deterministic splitting, and dynamic batch padding."""

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from config import BATCH_SIZE, SEED, VALIDATION_FRACTION
from dataset.base import IntentDataset
from dataset.tokenizer import tokenize
from dataset.vocab import Vocabulary


def collate_batch(batch: Sequence[Tuple[List[int], int]], pad_id: int):
    """Pad a batch only to its longest sequence and return lengths too."""
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    max_length = int(lengths.max().item())
    input_ids = torch.full((len(sequences), max_length), pad_id, dtype=torch.long)
    for row, sequence in enumerate(sequences):
        input_ids[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
    return input_ids, lengths, torch.tensor(labels, dtype=torch.long)


def _read_rows(csv_path: Path) -> List[Tuple[List[str], int]]:
    with csv_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return [(tokenize(row["text"]), int(row["label"])) for row in reader]


def _stratified_split(rows, validation_fraction: float, seed: int):
    by_label: Dict[int, List[Tuple[List[str], int]]] = defaultdict(list)
    for row in rows:
        by_label[row[1]].append(row)
    rng = random.Random(seed)
    train_rows, validation_rows = [], []
    for label_rows in by_label.values():
        rng.shuffle(label_rows)
        split_at = int(len(label_rows) * (1.0 - validation_fraction))
        train_rows.extend(label_rows[:split_at])
        validation_rows.extend(label_rows[split_at:])
    rng.shuffle(train_rows)
    rng.shuffle(validation_rows)
    return train_rows, validation_rows


def get_dataloaders(csv_path: Path, batch_size: int = BATCH_SIZE):
    """Create train/validation loaders and a vocabulary from the CSV dataset."""
    rows = _read_rows(csv_path)
    train_rows, validation_rows = _stratified_split(rows, VALIDATION_FRACTION, SEED)
    vocabulary = Vocabulary()
    vocabulary.build(tokens for tokens, _ in train_rows)

    def encode(rows_to_encode):
        return [(vocabulary.encode(tokens), label) for tokens, label in rows_to_encode]

    train_dataset = IntentDataset(encode(train_rows))
    validation_dataset = IntentDataset(encode(validation_rows))
    collate = lambda batch: collate_batch(batch, vocabulary.pad_id)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    return train_loader, validation_loader, vocabulary
