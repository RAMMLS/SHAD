from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from build_grouped_candidate import checked_labels
from search_backbone_finetune import (
    DogPictures,
    extract_features,
    fit_with_oof_cut,
    keep_batch_norm_fixed,
    put_head,
)


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
SEEDS = (20260720, 20260721, 20260722)
EPOCHS = 2


def one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    keep_batch_norm_fixed(model)
    total = 0.0
    for pictures, targets in loader:
        pictures = pictures.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(pictures), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(targets)
    return total / len(loader.dataset)


def initial_head(features, targets):
    head, cutoff = fit_with_oof_cut(features, targets)
    return head, cutoff


def train_seed(seed, table, initial_features, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    weights = ResNet18_Weights.DEFAULT
    look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.80, 1.0), ratio=(0.86, 1.16)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.12, 0.12, 0.08, 0.01)], p=0.35
            ),
            transforms.ToTensor(),
            transforms.Normalize(weights.transforms().mean, weights.transforms().std),
        ]
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        DogPictures(table, look),
        batch_size=64,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    head, cutoff = initial_head(initial_features, table["target"].to_numpy())
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    put_head(model, head, cutoff)
    model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4[1].parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4[1].parameters(), "lr": 5e-5},
            {"params": model.fc.parameters(), "lr": 5e-5},
        ],
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 1.5], device=device), label_smoothing=0.02
    )
    for epoch in range(1, EPOCHS + 1):
        loss = one_epoch(model, loader, optimizer, loss_fn, device)
        scheduler.step()
        print("seed", seed, "epoch", epoch, "loss", f"{loss:.6f}", flush=True)

    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    torch.save(state, RESEARCH / f"grouped_final_seed_{seed}.pt")
    return state


def average_states(states):
    result = {}
    for name in states[0]:
        if states[0][name].is_floating_point():
            result[name] = torch.stack([state[name] for state in states]).mean(0)
        else:
            result[name] = states[0][name].clone()
    return result


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    indexes, targets = checked_labels()
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    table = original.iloc[indexes].copy().reset_index(drop=True)
    table["target"] = targets
    raw = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]

    states = [train_seed(seed, table, raw[indexes], device) for seed in SEEDS]
    averaged = average_states(states)
    output = RESEARCH / "grouped_final_backbone.pt"
    torch.save(averaged, output)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(averaged, strict=True)
    model.to(device)
    loader = DataLoader(
        DogPictures(table, ResNet18_Weights.DEFAULT.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    features = extract_features(model, loader, device)
    np.save(RESEARCH / "grouped_final_features.npy", features)
    print("saved", output, "features", features.shape, flush=True)


if __name__ == "__main__":
    main()
