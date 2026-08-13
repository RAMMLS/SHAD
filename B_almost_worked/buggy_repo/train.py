"""Entrypoint for the offline intent-classification experiment."""

import random

import numpy as np
import torch

from config import DATA_PATH, EPOCHS, LR, NUM_CLASSES, SEED
from dataset.loader import get_dataloaders
from engine.evaluator import evaluate
from engine.trainer import train_one_epoch
from models.rnn import BiGRUClassifier
from utils.logging import log_epoch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    set_seed(SEED)
    device = torch.device("cpu")
    train_loader, validation_loader, vocabulary = get_dataloaders(DATA_PATH)
    model = BiGRUClassifier(vocabulary.size, vocabulary.pad_id, NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        _, validation_accuracy, validation_f1 = evaluate(model, validation_loader, device)
        log_epoch(epoch, train_loss, validation_accuracy, validation_f1)
    torch.save({"model_state": model.state_dict(), "vocab": vocabulary.token_to_id}, "model.pt")


if __name__ == "__main__":
    main()
