from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import (
    DogPictures,
    extract_features,
    fit_with_oof_cut,
    keep_batch_norm_fixed,
    put_head,
)
from search_recovered_finetune import evaluate


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720
EPOCHS = 2
POWERS = (0.0, 0.25)


def make_sampler(groups, power, seed):
    if power == 0:
        return None
    counts = pd.Series(groups).value_counts().to_dict()
    values = np.array([counts[int(group)] ** -power for group in groups])
    values /= values.mean()
    return WeightedRandomSampler(
        torch.from_numpy(values).double(),
        len(groups),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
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


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    table = pd.read_csv(RESEARCH / "recovered_manifest.csv")
    curated = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    curated_val = set(curated.loc[curated["split"] == "val", "source_index"])
    train_mask = table["split"].to_numpy() == "train"
    val_mask = table["source_index"].isin(curated_val).to_numpy()
    targets = table["target"].to_numpy()
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    source_indexes = table["source_index"].to_numpy()
    raw = bundle["raw_features"][source_indexes]
    groups = bundle["logits"][source_indexes].argmax(1)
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
    train_table = table[train_mask].reset_index(drop=True)
    train_groups = groups[train_mask]
    feature_loader = DataLoader(
        DogPictures(table, weights.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    rows = []

    for power in POWERS:
        run_seed = SEED + int(power * 100)
        random.seed(run_seed)
        np.random.seed(run_seed)
        torch.manual_seed(run_seed)
        sampler = make_sampler(train_groups, power, run_seed)
        loader = DataLoader(
            DogPictures(train_table, look),
            batch_size=64,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=0,
            generator=torch.Generator().manual_seed(run_seed),
        )
        head, cutoff = fit_with_oof_cut(raw[train_mask], targets[train_mask])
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

        first = evaluate(raw, targets, train_mask, val_mask, groups)
        rows.append({"power": power, "epoch": 0, "loss": None, **first})
        print("power", power, "epoch 0", first, flush=True)
        for epoch in range(1, EPOCHS + 1):
            loss = train_epoch(model, loader, optimizer, loss_fn, device)
            scheduler.step()
            features = extract_features(model, feature_loader, device)
            result = evaluate(features, targets, train_mask, val_mask, groups)
            rows.append({"power": power, "epoch": epoch, "loss": loss, **result})
            stem = f"recovered_scratch_{power:.2f}_epoch_{epoch}"
            torch.save(
                {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
                RESEARCH / f"{stem}.pt",
            )
            np.save(RESEARCH / f"{stem}_features.npy", features)
            print("power", power, "epoch", epoch, "loss", f"{loss:.6f}", result, flush=True)

    result = pd.DataFrame(rows).sort_values(
        ["val_f1", "val_errors"], ascending=[False, True]
    )
    result.to_csv(RESEARCH / "recovered_scratch.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
