from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from audit_saved_backbones import best_cut
from search_backbone_finetune import (
    DogPictures,
    extract_features,
    keep_batch_norm_fixed,
)


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
START = RESEARCH / "search_last_lr5e5_epoch2.pt"
SEED = 20260720
EPOCHS = 4

# Последний блок уже умеет разделять классы. Здесь проверяем, не не хватает ли
# ему очень маленькой подстройки более ранних уровней.
CONFIGS = {
    "layer4": {"layer4": 8e-6},
    "deep": {"layer3": 2e-6, "layer4": 8e-6},
    "full": {"early": 7.5e-7, "layer3": 2e-6, "layer4": 8e-6},
}


def make_head():
    return LinearSVC(
        C=0.001,
        class_weight={0: 1.0, 1: 0.75},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    )


def train_cut(features, targets, groups):
    scores = np.zeros(len(targets), dtype=np.float64)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
        features, targets, groups
    )
    for fit_index, check_index in folds:
        head = make_head().fit(features[fit_index], targets[fit_index])
        scores[check_index] = head.decision_function(features[check_index])
    return best_cut(targets, scores)[1]


def evaluate(features, targets, train_mask, groups):
    train_features = features[train_mask]
    train_targets = targets[train_mask]
    cutoff = train_cut(train_features, train_targets, groups[train_mask])
    head = make_head().fit(train_features, train_targets)
    val_scores = head.decision_function(features[~train_mask])
    answers = val_scores > cutoff
    return {
        "cut": cutoff,
        "val_f1": f1_score(targets[~train_mask], answers, average="macro"),
        "val_errors": int((targets[~train_mask] != answers).sum()),
    }


def parameter_groups(model, config):
    for parameter in model.parameters():
        parameter.requires_grad = False

    groups = []
    if "early" in config:
        early = [model.conv1, model.bn1, model.layer1, model.layer2]
        parameters = [
            parameter
            for module in early
            for parameter in module.parameters()
        ]
        for parameter in parameters:
            parameter.requires_grad = True
        groups.append({"params": parameters, "lr": config["early"]})
    if "layer3" in config:
        for parameter in model.layer3.parameters():
            parameter.requires_grad = True
        groups.append({"params": model.layer3.parameters(), "lr": config["layer3"]})
    if "layer4" in config:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        groups.append({"params": model.layer4.parameters(), "lr": config["layer4"]})
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    groups.append({"params": model.fc.parameters(), "lr": 2e-5})
    return groups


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


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    train_mask = table["split"].to_numpy() == "train"
    targets = table["target"].to_numpy()
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    groups = bundle["logits"][table["source_index"].to_numpy()].argmax(1)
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
    train_loader = DataLoader(
        DogPictures(table[train_mask].reset_index(drop=True), look),
        batch_size=64,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
    feature_loader = DataLoader(
        DogPictures(table, weights.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    start = torch.load(START, map_location="cpu", weights_only=True)
    rows = []

    for name, config in CONFIGS.items():
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(start, strict=True)
        model.to(device)
        optimizer = torch.optim.AdamW(
            parameter_groups(model, config), weight_decay=3e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
        loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, 1.5], device=device), label_smoothing=0.02
        )

        features = extract_features(model, feature_loader, device)
        first = evaluate(features, targets, train_mask, groups)
        rows.append({"config": name, "epoch": 0, "loss": None, **first})
        print(name, "epoch 0", first, flush=True)
        for epoch in range(1, EPOCHS + 1):
            loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
            scheduler.step()
            features = extract_features(model, feature_loader, device)
            result = evaluate(features, targets, train_mask, groups)
            rows.append(
                {"config": name, "epoch": epoch, "loss": loss, **result}
            )
            state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(state, RESEARCH / f"discriminative_{name}_epoch_{epoch}.pt")
            np.save(RESEARCH / f"discriminative_{name}_epoch_{epoch}_features.npy", features)
            print(name, "epoch", epoch, "loss", f"{loss:.6f}", result, flush=True)

    output = pd.DataFrame(rows).sort_values(
        ["val_f1", "val_errors"], ascending=[False, True]
    )
    output.to_csv(RESEARCH / "discriminative_finetune.csv", index=False)
    print(output.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
