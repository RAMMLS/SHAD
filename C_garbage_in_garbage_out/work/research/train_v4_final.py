from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from train_v4_baseline import Pictures, run_epoch


TASK_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = TASK_ROOT / "work" / "reviewed_manifest_v4.csv"
OUTPUT = TASK_ROOT / "work" / "research" / "v4_final_full_weights.pt"
SEED = 20260720


def main() -> None:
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
    print("device", device)

    # Параметры уже выбраны на отдельном val, теперь возвращаем его в обучение.
    table = pd.read_csv(MANIFEST)
    weights = ResNet18_Weights.DEFAULT
    mean = weights.transforms().mean
    std = weights.transforms().std
    train_look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.70, 1.0), ratio=(0.80, 1.25)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.20, 0.20, 0.15, 0.03)], p=0.5
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    loader = DataLoader(
        Pictures(table, train_look),
        batch_size=64,
        shuffle=True,
        num_workers=0,
    )

    counts = table["target"].value_counts().to_dict()
    class_weight = torch.tensor(
        [1.0 / counts[0], 1.0 / counts[1]], dtype=torch.float32, device=device
    )
    class_weight /= class_weight.sum()
    loss_fn = nn.CrossEntropyLoss(weight=class_weight)

    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    # Сначала даём новой голове один спокойный проход по готовым признакам.
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    loss, train_f1, _ = run_epoch(model, loader, loss_fn, device, optimizer)
    print(f"head loss={loss:.4f} train={train_f1:.5f}")

    # Пять эпох взяты из честного прогона: максимум на val был на пятой.
    for parameter in model.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 6)
    for epoch in range(5):
        loss, train_f1, _ = run_epoch(model, loader, loss_fn, device, optimizer)
        scheduler.step()
        print(f"epoch {epoch + 1}: loss={loss:.4f} train={train_f1:.5f}")

    torch.save(model.state_dict(), OUTPUT)
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
