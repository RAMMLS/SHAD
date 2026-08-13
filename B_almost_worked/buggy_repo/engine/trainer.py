"""Training loop for a PyTorch intent classifier."""

from torch import nn
from torch.nn.utils import clip_grad_norm_


def train_one_epoch(model: nn.Module, loader, optimizer, device) -> float:
    """Optimize the model for one pass over the training loader."""
    model.train()
    total_loss = 0.0
    total_examples = 0
    criterion = nn.CrossEntropyLoss()
    for input_ids, lengths, targets in loader:
        input_ids, lengths, targets = input_ids.to(device), lengths.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(input_ids, lengths)
        loss = criterion(logits, targets)
        loss.backward()

        # Не даём градиентам разрастись внутри GRU.
        clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        total_loss += loss.item() * targets.size(0)
        total_examples += targets.size(0)
    return total_loss / total_examples
