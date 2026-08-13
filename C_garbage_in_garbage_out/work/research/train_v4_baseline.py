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
OUTPUT = TASK_ROOT / "work" / "research" / "v4_baseline_weights.pt"
SEED = 20260720


class Pictures(Dataset):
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


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    truth, answer = [], []
    for pictures, targets in loader:
        pictures = pictures.to(device)
        targets = targets.to(device)
        logits = model(pictures)
        loss = loss_fn(logits, targets)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total += loss.item() * len(targets)
        truth.extend(targets.cpu().tolist())
        answer.extend(logits.argmax(1).detach().cpu().tolist())
    return total / len(loader.dataset), f1_score(truth, answer, average="macro"), confusion_matrix(truth, answer)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("device", device)
    table = pd.read_csv(TASK_ROOT / "work" / "reviewed_manifest_v4.csv")
    train = table[table["split"] == "train"].copy()
    val = table[table["split"] == "val"].copy()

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
    train_loader = DataLoader(
        Pictures(train, train_look), batch_size=64, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        Pictures(val, weights.transforms()), batch_size=96, shuffle=False, num_workers=0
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

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    loss, train_f1, _ = run_epoch(model, train_loader, loss_fn, device, optimizer)
    val_loss, val_f1, matrix = run_epoch(model, val_loader, loss_fn, device)
    print(
        f"head loss={loss:.4f} train={train_f1:.5f} val={val_f1:.5f} "
        f"matrix={matrix.tolist()}"
    )

    best = (val_f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0)
    for parameter in model.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 6)
    for epoch in range(6):
        loss, train_f1, _ = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_f1, matrix = run_epoch(model, val_loader, loss_fn, device)
        scheduler.step()
        print(
            f"epoch {epoch + 1}: loss={loss:.4f} train={train_f1:.5f} "
            f"val={val_f1:.5f} matrix={matrix.tolist()}"
        )
        if val_f1 > best[0]:
            best = (
                val_f1,
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                epoch + 1,
            )

    torch.save(best[1], OUTPUT)
    print("saved", OUTPUT, "best", best[0], "epoch", best[2])


if __name__ == "__main__":
    main()
