from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
MANIFEST = TASK_ROOT / "work" / "curated_manifest.csv"
OUTPUT = TASK_ROOT / "work" / "research" / "clean_baseline_weights.pt"
SEED = 20260720


class DogPictures(Dataset):
    def __init__(self, table, look):
        self.paths = [DATA_ROOT / name for name in table["file_name"]]
        self.targets = table["target"].astype(int).tolist()
        self.look = look

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as picture:
            picture = ImageOps.exif_transpose(picture).convert("RGB")
        return self.look(picture), self.targets[index]


def one_pass(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    truth, answers = [], []
    total_loss = 0.0

    for pictures, targets in loader:
        pictures = pictures.to(device)
        targets = targets.to(device)
        logits = model(pictures)
        loss = loss_fn(logits, targets)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * len(targets)
        truth.extend(targets.detach().cpu().tolist())
        answers.extend(logits.argmax(1).detach().cpu().tolist())

    return (
        total_loss / len(loader.dataset),
        f1_score(truth, answers, average="macro"),
        confusion_matrix(truth, answers),
    )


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

    table = pd.read_csv(MANIFEST)
    train = table[table["split"] == "train"].copy()
    val = table[table["split"] == "val"].copy()
    weights = ResNet18_Weights.DEFAULT
    mean, std = weights.transforms().mean, weights.transforms().std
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
    train_loader = DataLoader(
        DogPictures(train, train_look), batch_size=64, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        DogPictures(val, weights.transforms()), batch_size=64, shuffle=False, num_workers=0
    )

    counts = train["target"].value_counts().to_dict()
    class_weight = torch.tensor(
        [1.0 / counts[0], 1.0 / counts[1]], dtype=torch.float32, device=device
    )
    class_weight /= class_weight.sum()
    loss_fn = nn.CrossEntropyLoss(weight=class_weight)

    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    # Сначала спокойно настраиваем только новую голову.
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    train_loss, train_f1, _ = one_pass(model, train_loader, loss_fn, device, optimizer)
    val_loss, val_f1, matrix = one_pass(model, val_loader, loss_fn, device)
    print(
        f"head train_loss={train_loss:.4f} train_f1={train_f1:.5f} "
        f"val_loss={val_loss:.4f} val_f1={val_f1:.5f} matrix={matrix.tolist()}",
        flush=True,
    )

    # Дальше идёт исходный алгоритм бейзлайна: полный fine-tuning ResNet-18.
    for parameter in model.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6)
    best = (
        val_f1,
        {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
        0,
    )
    stale = 0
    for epoch in range(1, 7):
        train_loss, train_f1, _ = one_pass(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_f1, matrix = one_pass(model, val_loader, loss_fn, device)
        scheduler.step()
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} train_f1={train_f1:.5f} "
            f"val_loss={val_loss:.4f} val_f1={val_f1:.5f} matrix={matrix.tolist()}",
            flush=True,
        )
        if val_f1 > best[0] + 1e-6:
            best = (
                val_f1,
                {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                },
                epoch,
            )
            stale = 0
        else:
            stale += 1
            if stale >= 3:
                break

    torch.save(best[1], OUTPUT)
    print("saved", OUTPUT, "val_f1", best[0], "epoch", best[2], flush=True)


if __name__ == "__main__":
    main()
