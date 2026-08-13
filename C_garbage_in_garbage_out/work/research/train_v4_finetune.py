from pathlib import Path
import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Pictures(Dataset):
    def __init__(self, table: pd.DataFrame, look):
        self.paths = [DATA_ROOT / name for name in table["file_name"]]
        self.targets = table["target"].astype(int).tolist()
        self.look = look

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as picture:
            picture = ImageOps.exif_transpose(picture).convert("RGB")
        return self.look(picture), self.targets[index]


def training_look():
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.78, 1.0), ratio=(0.86, 1.16)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.10, 0.10, 0.08, 0.01)], p=0.35
            ),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def put_svm_head(model, head, cut):
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - cut).float()
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)


def find_cut(truth, scores):
    candidates = np.unique(scores)
    candidates = (candidates[:-1] + candidates[1:]) / 2
    candidates = np.r_[scores.min() - 1, candidates, scores.max() + 1]
    best = None
    for cut in candidates:
        answer = scores > cut
        score = f1_score(truth, answer, average="macro")
        item = (score, -abs(cut), float(cut), confusion_matrix(truth, answer))
        if best is None or item[:2] > best[:2]:
            best = item
    return best


@torch.no_grad()
def check(model, loader, device):
    model.eval()
    truth, scores = [], []
    for pictures, targets in loader:
        logits = model(pictures.to(device))
        truth.extend(targets.tolist())
        scores.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
    truth = np.asarray(truth)
    scores = np.asarray(scores)
    fixed = f1_score(truth, scores > 0, average="macro")
    best = find_cut(truth, scores)
    return fixed, best


def shifted_state(model, cut):
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    state["fc.bias"][0] += cut / 2
    state["fc.bias"][1] -= cut / 2
    return state


def select_parameters(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    groups = [{"params": model.fc.parameters(), "lr": 2e-5}]
    if mode == "last":
        for parameter in model.layer4[1].parameters():
            parameter.requires_grad = True
        groups.insert(0, {"params": model.layer4[1].parameters(), "lr": 3e-6})
    elif mode == "layer4":
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        groups.insert(0, {"params": model.layer4.parameters(), "lr": 3e-6})
    elif mode == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True
        groups = [
            {"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")], "lr": 3e-6},
            {"params": model.fc.parameters(), "lr": 2e-5},
        ]
    return groups


def train_epoch(model, loader, optimizer, device):
    model.train()
    # Набор небольшой: если обновлять running statistics, BatchNorm портит
    # хорошие ImageNet-признаки уже после первой эпохи.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
    total = 0.0
    class_weight = torch.tensor([1.0, 1.25], device=device)
    for pictures, targets in loader:
        pictures = pictures.to(device)
        targets = targets.to(device)
        logits = model(pictures)
        loss = F.cross_entropy(
            logits, targets, weight=class_weight, label_smoothing=0.01
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(targets)
    return total / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("fc", "last", "layer4", "full"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("device", device, "mode", args.mode)

    table = pd.read_csv(TASK_ROOT / "work" / "reviewed_manifest_v4.csv")
    train = table[table["split"] == "train"].copy()
    val = table[table["split"] == "val"].copy()
    features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    head = LinearSVC(
        C=0.001,
        class_weight={0: 1.0, 1: 1.25},
        dual="auto",
        max_iter=20000,
        random_state=SEED,
    ).fit(features[train["source_index"]], train["target"])

    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    put_svm_head(model, head, -0.019)
    model.to(device)

    train_loader = DataLoader(
        Pictures(train, training_look()),
        batch_size=64,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        Pictures(val, ResNet18_Weights.DEFAULT.transforms()),
        batch_size=96,
        shuffle=False,
        num_workers=0,
    )

    fixed, best_cut = check(model, val_loader, device)
    print(
        f"start fixed={fixed:.5f} best={best_cut[0]:.5f} "
        f"cut={best_cut[2]:+.4f} matrix={best_cut[3].tolist()}"
    )
    best = (best_cut[0], shifted_state(model, best_cut[2]), 0, best_cut[2])

    groups = select_parameters(model, args.mode)
    optimizer = torch.optim.AdamW(groups, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, device)
        fixed, best_cut = check(model, val_loader, device)
        scheduler.step()
        print(
            f"epoch {epoch + 1:02d} loss={loss:.4f} fixed={fixed:.5f} "
            f"best={best_cut[0]:.5f} cut={best_cut[2]:+.4f} "
            f"matrix={best_cut[3].tolist()}"
        )
        if best_cut[0] > best[0] + 1e-8:
            best = (
                best_cut[0],
                shifted_state(model, best_cut[2]),
                epoch + 1,
                best_cut[2],
            )

    output = RESEARCH / f"v4_{args.mode}_weights.pt"
    torch.save(best[1], output)
    print(
        f"saved {output}; best={best[0]:.5f}, epoch={best[2]}, "
        f"cut={best[3]:+.4f}"
    )


if __name__ == "__main__":
    main()
