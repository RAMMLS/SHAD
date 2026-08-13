"""Bidirectional GRU intent classifier."""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

from models.base import IntentClassifier
from models.layers import initialize_recurrent_layers


class BiGRUClassifier(IntentClassifier):
    """Embedding(64) -> one-layer BiGRU(64 per direction) -> Linear(128, 3)."""

    def __init__(self, vocab_size: int, pad_id: int, num_classes: int = 3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=pad_id)
        self.gru = nn.GRU(64, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(128, num_classes)
        initialize_recurrent_layers(self)

    def forward(self, input_ids: Tensor, lengths: Tensor) -> Tensor:
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(representation)
