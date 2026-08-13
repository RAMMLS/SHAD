"""Validation loop and metric aggregation."""

import torch
from torch import nn

from utils.metrics import accuracy, macro_f1


def evaluate(model: nn.Module, loader, device):
    """Return average loss, accuracy, and macro F1 for one data loader."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    losses, all_predictions, all_targets = [], [], []
    with torch.no_grad():
        for input_ids, lengths, targets in loader:
            input_ids, lengths, targets = input_ids.to(device), lengths.to(device), targets.to(device)
            logits = model(input_ids, lengths)
            losses.append(criterion(logits, targets).item() * targets.size(0))
            all_predictions.append(logits.argmax(dim=1))
            all_targets.append(targets)
    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    return sum(losses) / targets.numel(), accuracy(predictions, targets), macro_f1(predictions, targets)
