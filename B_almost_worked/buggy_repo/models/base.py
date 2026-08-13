"""Shared interface for intent-classification models."""

from abc import ABC, abstractmethod

from torch import Tensor
from torch import nn


class IntentClassifier(nn.Module, ABC):
    """Abstract classifier accepting padded IDs and their true lengths."""

    @abstractmethod
    def forward(self, input_ids: Tensor, lengths: Tensor) -> Tensor:
        """Return unnormalized logits of shape ``(batch_size, num_classes)``."""
