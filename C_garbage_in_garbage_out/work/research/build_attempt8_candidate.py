from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import (
    DogPictures,
    TASK_ROOT,
    extract_features,
    fit_with_oof_cut,
    put_head,
    train_epoch,
)


RESEARCH = TASK_ROOT / "work" / "research"
OUTPUT = RESEARCH / "attempt8_weights.pt"
SEED = 20260720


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
    hard_table = table[table["source_index"].isin(hard_sources)]
    train_table = pd.concat([table] + [hard_table] * 12, ignore_index=True)
    print(
        "training rows",
        len(table),
        "+",
        len(hard_table) * 12,
        "hard repeats",
        flush=True,
    )

    weights = ResNet18_Weights.DEFAULT
    train_look = transforms.Compose(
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
        DogPictures(train_table, train_look),
        batch_size=64,
        shuffle=True,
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
    targets = table["target"].to_numpy()
    head, cutoff = fit_with_oof_cut(features, targets)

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

    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 1.5], device=device), label_smoothing=0.02
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4[1].parameters(), "lr": 1e-4},
            {"params": model.fc.parameters(), "lr": 2e-4},
        ],
        weight_decay=3e-4,
    )
    loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
    print("fine-tune loss", f"{loss:.6f}", flush=True)

    tuned_features = extract_features(model, feature_loader, device)
    final_head, final_cutoff = fit_with_oof_cut(tuned_features, targets)
    put_head(model, final_head, final_cutoff)
    scores = final_head.decision_function(tuned_features)
    answers = scores > final_cutoff
    print("full curated F1", f1_score(targets, answers, average="macro"), flush=True)
    print("matrix", confusion_matrix(targets, answers).tolist(), flush=True)

    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(state, OUTPUT)
    print("saved", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
