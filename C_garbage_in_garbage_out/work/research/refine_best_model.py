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
START = TASK_ROOT / "work" / "research" / "score_13_89_weights.pt"
OUTPUT = TASK_ROOT / "work" / "research" / "refined_best_weights.pt"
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


def freeze_batch_norm(model):
    # Маленький датасет не должен перезаписывать статистики ImageNet.
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()


def train_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    freeze_batch_norm(model)
    total_loss = 0.0
    for pictures, targets in loader:
        pictures = pictures.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(pictures)
        loss = loss_fn(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        total_loss += loss.item() * len(targets)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def check(model, loader, device):
    model.eval()
    truth, answers = [], []
    for pictures, targets in loader:
        logits = model(pictures.to(device))
        truth.extend(targets.tolist())
        answers.extend(logits.argmax(1).cpu().tolist())
    return f1_score(truth, answers, average="macro"), confusion_matrix(truth, answers)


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
    print("device", device, flush=True)

    table = pd.read_csv(MANIFEST)
    train = table[table["split"] == "train"]
    val = table[table["split"] == "val"]
    weights = ResNet18_Weights.DEFAULT
    mean = weights.transforms().mean
    std = weights.transforms().std
    train_look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.88, 1.14)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.10, 0.10, 0.08, 0.01)], p=0.35
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    train_loader = DataLoader(
        DogPictures(train, train_look), batch_size=64, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        DogPictures(val, weights.transforms()), batch_size=96, shuffle=False, num_workers=0
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(START, map_location="cpu", weights_only=True), strict=True)
    model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    # Вес wild умеренный: у лучшей посылки почти не было false positive.
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 1.5], device=device), label_smoothing=0.01
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 5e-6},
            {"params": model.fc.parameters(), "lr": 2e-5},
        ],
        weight_decay=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 10)

    base_f1, base_matrix = check(model, val_loader, device)
    print("base", base_f1, base_matrix.tolist(), flush=True)
    best = (base_f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0)
    for epoch in range(10):
        loss = train_epoch(model, train_loader, loss_fn, optimizer, device)
        val_f1, matrix = check(model, val_loader, device)
        scheduler.step()
        print(
            f"epoch {epoch + 1}: loss={loss:.4f} val={val_f1:.5f} "
            f"matrix={matrix.tolist()}",
            flush=True,
        )
        if val_f1 > best[0]:
            best = (
                val_f1,
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                epoch + 1,
            )

    torch.save(best[1], OUTPUT)
    print("saved", OUTPUT, "best", best[0], "epoch", best[2], flush=True)


if __name__ == "__main__":
    main()
