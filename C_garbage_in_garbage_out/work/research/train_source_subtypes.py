from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from audit_saved_backbones import best_cut
from search_backbone_finetune import DogPictures, extract_features, keep_batch_norm_fixed


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720
EPOCHS = 5


def subtype_numbers(table):
    keys = list(zip(table["source_second"], table["target"]))
    names = {key: number for number, key in enumerate(sorted(set(keys)))}
    return np.array([names[key] for key in keys], dtype=np.int64), len(names)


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


def fit_binary(features, targets):
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    choices = []
    for c_value in (0.0003, 0.001, 0.003, 0.01):
        for wild_weight in (0.75, 1.0, 1.25):
            scores = np.zeros(len(targets), dtype=np.float64)
            for fit_index, check_index in folds.split(features, targets):
                head = LinearSVC(
                    C=c_value,
                    class_weight={0: 1.0, 1: wild_weight},
                    dual="auto",
                    max_iter=20_000,
                    random_state=SEED,
                ).fit(features[fit_index], targets[fit_index])
                scores[check_index] = head.decision_function(features[check_index])
            score, cutoff = best_cut(targets, scores)
            choices.append((score, c_value, wild_weight, cutoff))

    cv_f1, c_value, wild_weight, cutoff = max(choices)
    head = LinearSVC(
        C=c_value,
        class_weight={0: 1.0, 1: wild_weight},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)
    return head, cutoff, cv_f1, c_value, wild_weight


def put_binary_head(state, head, cutoff):
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - cutoff).float()
    state["fc.weight"] = torch.stack([-direction / 2, direction / 2])
    state["fc.bias"] = torch.stack([-shift / 2, shift / 2])


def check_epoch(model, table, train_mask, feature_loader, subtype_loader, device, epoch, loss):
    model.eval()
    subtype_truth = []
    subtype_answer = []
    with torch.no_grad():
        for pictures, targets in subtype_loader:
            subtype_truth.extend(targets.tolist())
            subtype_answer.extend(model(pictures.to(device)).argmax(1).cpu().tolist())
    subtype_f1 = f1_score(subtype_truth, subtype_answer, average="macro")

    features = extract_features(model, feature_loader, device)
    targets = table["target"].to_numpy()
    head, cutoff, cv_f1, c_value, wild_weight = fit_binary(
        features[train_mask], targets[train_mask]
    )
    val_scores = head.decision_function(features[~train_mask])
    val_answers = val_scores > cutoff
    val_f1 = f1_score(targets[~train_mask], val_answers, average="macro")

    state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if not name.startswith("fc.")
    }
    put_binary_head(state, head, cutoff)
    torch.save(state, RESEARCH / f"source_subtypes_epoch_{epoch}.pt")
    np.save(RESEARCH / f"source_subtypes_epoch_{epoch}_features.npy", features)
    row = {
        "epoch": epoch,
        "loss": loss,
        "subtype_f1": subtype_f1,
        "binary_cv_f1": cv_f1,
        "binary_val_f1": val_f1,
        "binary_val_errors": int((targets[~train_mask] != val_answers).sum()),
        "c": c_value,
        "wild_weight": wild_weight,
        "cutoff": cutoff,
    }
    print(row, flush=True)
    return row


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    table = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv").reset_index(drop=True)
    table["subtype"], subtype_count = subtype_numbers(table)
    train_mask = table["split"].to_numpy() == "train"
    train = table[train_mask].copy().reset_index(drop=True)
    val = table[~train_mask].copy().reset_index(drop=True)

    weights = ResNet18_Weights.DEFAULT
    mean, std = weights.transforms().mean, weights.transforms().std
    train_look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.78, 1.0), ratio=(0.84, 1.19)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.12, 0.12, 0.08, 0.01)], p=0.35
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    counts = train["subtype"].value_counts().to_dict()
    sample_weights = train["subtype"].map(lambda value: 1.0 / counts[value]).to_numpy()
    sampler = WeightedRandomSampler(
        torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(train),
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    train_for_loader = train.copy()
    train_for_loader["target"] = train_for_loader["subtype"]
    val_for_loader = val.copy()
    val_for_loader["target"] = val_for_loader["subtype"]
    train_loader = DataLoader(
        DogPictures(train_for_loader, train_look),
        batch_size=64,
        sampler=sampler,
        num_workers=0,
    )
    subtype_loader = DataLoader(
        DogPictures(val_for_loader, weights.transforms()),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    feature_loader = DataLoader(
        DogPictures(table, weights.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    # Берём именно подтверждённую сервером модель, а не последнюю неудачную попытку.
    initial = torch.load(
        RESEARCH / "score_14_16_weights.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, subtype_count)
    backbone = {name: value for name, value in initial.items() if not name.startswith("fc.")}
    model.load_state_dict(backbone, strict=False)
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
            {"params": model.fc.parameters(), "lr": 3e-4},
        ],
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.03)
    rows = []
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        scheduler.step()
        rows.append(
            check_epoch(
                model, table, train_mask, feature_loader, subtype_loader, device, epoch, loss
            )
        )

    result = pd.DataFrame(rows).sort_values(
        ["binary_val_f1", "subtype_f1", "binary_cv_f1"], ascending=False
    )
    result.to_csv(RESEARCH / "source_subtypes_training.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
