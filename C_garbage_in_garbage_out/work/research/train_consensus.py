from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
MANIFEST = TASK_ROOT / "work" / "semantic_clean_manifest.csv"
OUTPUT = TASK_ROOT / "work" / "research" / "consensus_weights.pt"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def fix_seed() -> None:
    random.seed(20260720)
    np.random.seed(20260720)
    torch.manual_seed(20260720)


def train_look() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.62, 1.0), ratio=(0.78, 1.28)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.25, 0.25, 0.18, 0.03)], p=0.6
            ),
            transforms.RandomGrayscale(p=0.03),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def test_look() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


class Pictures(Dataset):
    def __init__(self, table: pd.DataFrame, look: transforms.Compose):
        self.paths = [DATA_ROOT / name for name in table["file_name"]]
        self.targets = table["target"].astype(int).tolist()
        self.look = look

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        return self.look(image), self.targets[index]


def balanced_sampler(table: pd.DataFrame) -> WeightedRandomSampler:
    counts = table["target"].value_counts().to_dict()
    weights = [1.0 / counts[target] for target in table["target"]]
    return WeightedRandomSampler(weights, len(weights), replacement=True)


@torch.no_grad()
def f1_on(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    truth = []
    answers = []
    for images, targets in loader:
        logits = model(images.to(device))
        truth.extend(targets.tolist())
        answers.extend(logits.argmax(1).cpu().tolist())

    scores = []
    for label in (0, 1):
        tp = sum(y == label and a == label for y, a in zip(truth, answers))
        fp = sum(y != label and a == label for y, a in zip(truth, answers))
        fn = sum(y == label and a != label for y, a in zip(truth, answers))
        scores.append(2 * tp / (2 * tp + fp + fn))
    return sum(scores) / 2


def train_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total = 0.0
    seen = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        loss = F.cross_entropy(model(images), targets, label_smoothing=0.02)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += loss.item() * len(targets)
        seen += len(targets)
    return total / seen


def main() -> None:
    fix_seed()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    table = pd.read_csv(MANIFEST)
    # Учитель и инвертированная старая метка должны совпасть.
    table = table[table["target"] == 1 - table["old_target"]].copy()
    train = table[table["split"] == "train"].copy()
    val = table[table["split"] == "val"].copy()

    train_loader = DataLoader(
        Pictures(train, train_look()),
        batch_size=64,
        sampler=balanced_sampler(train),
        num_workers=4,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        Pictures(val, test_look()),
        batch_size=64,
        shuffle=False,
        num_workers=4,
        persistent_workers=True,
    )

    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    # Сначала учим только новую голову.
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=8e-4, weight_decay=1e-4)
    loss = train_epoch(model, train_loader, optimizer, device)
    print(f"head: loss={loss:.4f}, F1={f1_on(model, val_loader, device):.4f}")

    # Затем аккуратно подстраиваем только самый верхний residual-блок.
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 4e-5},
            {"params": model.fc.parameters(), "lr": 1.5e-4},
        ],
        weight_decay=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 12)
    best_f1 = -1.0
    best_state = None
    for epoch in range(12):
        loss = train_epoch(model, train_loader, optimizer, device)
        score = f1_on(model, val_loader, device)
        scheduler.step()
        print(f"epoch {epoch + 1:02d}: loss={loss:.4f}, F1={score:.4f}")
        if score > best_f1:
            best_f1 = score
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    torch.save(best_state, OUTPUT)
    print(f"saved {OUTPUT}; best F1={best_f1:.4f}")


if __name__ == "__main__":
    main()
