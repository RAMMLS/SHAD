from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import (
    DogPictures,
    TASK_ROOT,
    evaluate_features,
    extract_features,
    fit_with_oof_cut,
    keep_batch_norm_fixed,
    put_head,
)


RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720
EPOCHS = 6


def encode(model, pictures):
    x = model.conv1(pictures)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    return torch.flatten(model.avgpool(x), 1)


def contrastive_loss(features, targets, temperature=0.12):
    features = F.normalize(features, dim=1)
    similarity = features @ features.T / temperature
    same_class = targets[:, None] == targets[None, :]
    diagonal = torch.eye(len(targets), dtype=torch.bool, device=targets.device)
    same_class = same_class & ~diagonal

    similarity = similarity - similarity.max(dim=1, keepdim=True).values.detach()
    exp_similarity = torch.exp(similarity) * ~diagonal
    log_probability = similarity - torch.log(
        exp_similarity.sum(dim=1, keepdim=True).clamp_min(1e-12)
    )
    positive_count = same_class.sum(dim=1).clamp_min(1)
    return -(log_probability * same_class).sum(dim=1).div(positive_count).mean()


def train_epoch(model, loader, optimizer, device):
    model.train()
    keep_batch_norm_fixed(model)
    total = 0.0
    class_weight = torch.tensor([1.0, 1.35], device=device)
    for pictures, targets in loader:
        pictures = pictures.to(device)
        targets = targets.to(device)
        features = encode(model, pictures)
        logits = model.fc(features)
        classification = F.cross_entropy(
            logits, targets, weight=class_weight, label_smoothing=0.02
        )
        metric = contrastive_loss(features, targets)
        loss = classification + 0.04 * metric

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(targets)
    return total / len(loader.dataset)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print("device", device, flush=True)

    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv").reset_index(drop=True)
    audit = pd.read_csv(RESEARCH / "curated_oof_audit.csv")
    hard_sources = set(audit.loc[audit["against"] >= 14, "source_index"])
    hard_rows = table[
        (table["split"] == "train") & table["source_index"].isin(hard_sources)
    ]
    hard_fit_index, hard_check_index = train_test_split(
        hard_rows.index,
        test_size=0.5,
        stratify=hard_rows["target"],
        random_state=SEED,
    )
    hard_fit_index = set(hard_fit_index)
    hard_check_index = set(hard_check_index)
    fit_mask = (table["split"] == "train") & (
        ~table["source_index"].isin(hard_sources) | table.index.isin(hard_fit_index)
    )
    val_mask = table["split"] == "val"
    hard_mask = pd.Series(table.index.isin(hard_check_index), index=table.index)
    targets = table["target"].to_numpy()

    train_table = table[fit_mask].copy()
    hard_train = table.loc[sorted(hard_fit_index)]
    train_table = pd.concat([train_table] + [hard_train] * 8, ignore_index=True)
    class_counts = train_table["target"].value_counts().to_dict()
    sample_weights = train_table["target"].map(
        {label: 1.0 / count for label, count in class_counts.items()}
    )
    sampler = WeightedRandomSampler(
        sample_weights.to_numpy(copy=True), num_samples=len(train_table), replacement=True
    )
    print(
        "rows",
        {"fit": int(fit_mask.sum()), "val": int(val_mask.sum()), "hard": int(hard_mask.sum())},
        flush=True,
    )

    weights = ResNet18_Weights.DEFAULT
    train_look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.76, 1.0), ratio=(0.84, 1.19)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.14, 0.14, 0.10, 0.01)], p=0.4
            ),
            transforms.ToTensor(),
            transforms.Normalize(weights.transforms().mean, weights.transforms().std),
        ]
    )
    train_loader = DataLoader(
        DogPictures(train_table, train_look),
        batch_size=72,
        sampler=sampler,
        num_workers=0,
    )
    feature_loader = DataLoader(
        DogPictures(table, weights.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    raw = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    features = raw[table["source_index"].to_numpy()]
    head, cutoff = fit_with_oof_cut(features[fit_mask], targets[fit_mask])
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    put_head(model, head, cutoff)
    model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 8e-6},
            {"params": model.fc.parameters(), "lr": 5e-5},
        ],
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)

    rows = []
    first = evaluate_features(
        features, targets, fit_mask.to_numpy(), val_mask.to_numpy(), hard_mask.to_numpy()
    )
    rows.append({"epoch": 0, "loss": None, **first})
    print("epoch 0", first, flush=True)
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        features = extract_features(model, feature_loader, device)
        result = evaluate_features(
            features, targets, fit_mask.to_numpy(), val_mask.to_numpy(), hard_mask.to_numpy()
        )
        rows.append({"epoch": epoch, "loss": loss, **result})
        torch.save(
            {name: value.detach().cpu() for name, value in model.state_dict().items()},
            RESEARCH / f"metric_epoch_{epoch}.pt",
        )
        print(f"epoch {epoch} loss={loss:.5f}", result, flush=True)

    pd.DataFrame(rows).to_csv(RESEARCH / "metric_finetune_metrics.csv", index=False)


if __name__ == "__main__":
    main()
