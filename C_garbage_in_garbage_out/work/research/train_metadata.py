from datetime import datetime
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
OUTPUT = TASK_ROOT / "work" / "research" / "metadata_weights.pt"
SEED = 20260720
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def train_look():
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.72, 1.0), ratio=(0.82, 1.22)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.15, 0.15, 0.10, 0.015)], p=0.45
            ),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def test_look():
    return ResNet18_Weights.DEFAULT.transforms()


class Pictures(Dataset):
    def __init__(self, table, look):
        self.paths = [DATA_ROOT / name for name in table["file_name"]]
        self.targets = table["target"].astype(int).tolist()
        self.look = look

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        return self.look(image), self.targets[index]


def prepare_table():
    table = pd.read_csv(DATA_ROOT / "manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    probabilities = torch.from_numpy(bundle["logits"]).softmax(1).numpy()
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    teacher = (wild > domestic).astype(int)

    table["time"] = [
        datetime.fromtimestamp((DATA_ROOT / name).stat().st_mtime).strftime("%H:%M:%S")
        for name in table["file_name"]
    ]
    base = table["time"] < "03:43:00"
    rates = pd.Series(teacher[base], index=table.index[base]).groupby(table.loc[base, "time"]).mean()
    table["group_rate"] = table["time"].map(rates)
    table = table[base & ((table["group_rate"] <= 0.10) | (table["group_rate"] >= 0.80))].copy()
    table["target"] = (table["group_rate"] >= 0.80).astype(int)
    return table


def train_epoch(model, loader, optimizer, device, class_weight):
    model.train()
    total = 0.0
    seen = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        loss = F.cross_entropy(
            model(images), targets, weight=class_weight, label_smoothing=0.01
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimizer.step()
        total += loss.item() * len(targets)
        seen += len(targets)
    return total / seen


@torch.no_grad()
def check(model, loader, device):
    model.eval()
    truth = []
    scores = []
    for images, targets in loader:
        logits = model(images.to(device))
        truth.extend(targets.tolist())
        scores.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
    truth = np.asarray(truth)
    scores = np.asarray(scores)
    best = None
    for threshold in np.linspace(-2.0, 2.0, 401):
        answers = scores > threshold
        score = f1_score(truth, answers, average="macro")
        row = (score, -abs(threshold), threshold, answers)
        if best is None or row[:2] > best[:2]:
            best = row
    return best[0], best[2], confusion_matrix(truth, best[3])


def shift_threshold(state, threshold):
    answer = {name: value.detach().cpu().clone() for name, value in state.items()}
    answer["fc.bias"][0] += threshold / 2
    answer["fc.bias"][1] -= threshold / 2
    return answer


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    table = prepare_table()
    train = table[table["split"] == "train"].copy()
    val = table[table["split"] == "val"].copy()
    train_loader = DataLoader(
        Pictures(train, train_look()),
        batch_size=64,
        shuffle=True,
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
    class_weight = torch.tensor([1.0, 2.0], device=device)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=5e-4, weight_decay=2e-4)
    for epoch in range(2):
        loss = train_epoch(model, train_loader, optimizer, device, class_weight)
        score, threshold, matrix = check(model, val_loader, device)
        print(f"head {epoch + 1}: loss={loss:.4f}, F1={score:.4f}, threshold={threshold:+.3f}")

    # Нижние блоки оставляем исходными, подстраиваем только высокоуровневые признаки.
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 1.5e-5},
            {"params": model.fc.parameters(), "lr": 7e-5},
        ],
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 18)
    best = None
    stale = 0
    for epoch in range(18):
        loss = train_epoch(model, train_loader, optimizer, device, class_weight)
        score, threshold, matrix = check(model, val_loader, device)
        scheduler.step()
        print(
            f"epoch {epoch + 1:02d}: loss={loss:.4f}, F1={score:.4f}, "
            f"threshold={threshold:+.3f}, matrix={matrix.tolist()}"
        )
        if best is None or score > best[0] + 1e-6:
            best = (
                score,
                shift_threshold(model.state_dict(), threshold),
                epoch + 1,
                threshold,
            )
            stale = 0
        else:
            stale += 1
        if stale >= 6:
            break

    torch.save(best[1], OUTPUT)
    print(
        f"saved {OUTPUT}; best F1={best[0]:.4f}, "
        f"epoch={best[2]}, threshold={best[3]:+.3f}"
    )


if __name__ == "__main__":
    main()
