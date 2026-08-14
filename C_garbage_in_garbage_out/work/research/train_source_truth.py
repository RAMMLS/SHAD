from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from audit_saved_backbones import check_recipe, make_folds
from search_backbone_finetune import (
    DogPictures,
    extract_features,
    keep_batch_norm_fixed,
    put_head,
)


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720
EPOCHS = 4


def make_sampler(table: pd.DataFrame) -> WeightedRandomSampler:
    group_size = table.groupby(["target", "source_second"])["source_index"].transform("size")
    group_count = table.groupby("target")["source_second"].transform("nunique")
    weights = 1.0 / (group_size * group_count)
    return WeightedRandomSampler(
        torch.as_tensor(weights.to_numpy(), dtype=torch.double),
        num_samples=len(table),
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )


def train_epoch(model, loader, optimizer, loss_fn, device):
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


def fit_head(features, targets, groups):
    folds = make_folds(targets, groups)
    choices = []
    for c_value in (0.0003, 0.001, 0.003):
        for wild_weight in (0.75, 1.0, 1.25):
            mean, worst, cutoff = check_recipe(
                features, targets, folds, c_value, wild_weight
            )
            choices.append((mean + worst, mean, worst, cutoff, c_value, wild_weight))
    _, mean, worst, cutoff, c_value, wild_weight = max(choices)
    head = LinearSVC(
        C=c_value,
        class_weight={0: 1.0, 1: wild_weight},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)
    return head, cutoff, c_value, wild_weight, mean, worst


def check_state(state, table, feature_loader, device, epoch, loss):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(state, strict=True)
    model.to(device)
    features = extract_features(model, feature_loader, device)

    train_mask = table["split"].to_numpy() == "train"
    val_mask = ~train_mask
    targets = table["target"].to_numpy()
    groups = table["source_second"].to_numpy()
    head, cutoff, c_value, wild_weight, cv_mean, cv_worst = fit_head(
        features[train_mask], targets[train_mask], groups[train_mask]
    )
    val_scores = head.decision_function(features[val_mask])
    val_answers = val_scores > cutoff
    val_f1 = f1_score(targets[val_mask], val_answers, average="macro")
    matrix = confusion_matrix(targets[val_mask], val_answers).tolist()

    put_head(model, head, cutoff)
    ready = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    torch.save(ready, RESEARCH / f"source_truth_epoch_{epoch}.pt")
    np.save(RESEARCH / f"source_truth_epoch_{epoch}_features.npy", features)
    print(
        "epoch", epoch,
        "loss", loss,
        "cv", cv_mean,
        "worst", cv_worst,
        "val", val_f1,
        "matrix", matrix,
        "recipe", (c_value, wild_weight, cutoff),
        flush=True,
    )
    return {
        "epoch": epoch,
        "loss": loss,
        "cv_f1": cv_mean,
        "cv_worst": cv_worst,
        "val_f1": val_f1,
        "val_errors": int((targets[val_mask] != val_answers).sum()),
        "matrix": str(matrix),
        "c": c_value,
        "wild_weight": wild_weight,
        "cutoff": cutoff,
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    table = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv").reset_index(drop=True)
    train = table[table["split"] == "train"].copy().reset_index(drop=True)

    weights = ResNet18_Weights.DEFAULT
    train_look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.86, 1.16)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.10, 0.10, 0.06, 0.01)], p=0.30
            ),
            transforms.ToTensor(),
            transforms.Normalize(weights.transforms().mean, weights.transforms().std),
        ]
    )
    train_loader = DataLoader(
        DogPictures(train, train_look),
        batch_size=64,
        sampler=make_sampler(train),
        num_workers=0,
    )
    feature_loader = DataLoader(
        DogPictures(table, weights.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    initial = torch.load(
        RESEARCH / "recovered_final_soup_0.00.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(initial, strict=True)
    model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4[1].parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4[1].parameters(), "lr": 3e-5},
            {"params": model.fc.parameters(), "lr": 5e-5},
        ],
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.02)
    rows = []
    initial_state = {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }
    rows.append(check_state(initial_state, table, feature_loader, device, 0, None))

    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        scheduler.step()
        state = {
            name: value.detach().cpu().clone() for name, value in model.state_dict().items()
        }
        rows.append(check_state(state, table, feature_loader, device, epoch, loss))

    result = pd.DataFrame(rows).sort_values(
        ["val_f1", "cv_worst", "cv_f1"], ascending=False
    )
    result.to_csv(RESEARCH / "source_truth_training.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
