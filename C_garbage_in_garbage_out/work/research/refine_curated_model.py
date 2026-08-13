from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
MANIFEST = TASK_ROOT / "work" / "curated_manifest.csv"
FEATURES = TASK_ROOT / "work" / "baseline_semantics.npz"
OUTPUT = TASK_ROOT / "work" / "research" / "refined_curated_weights.pt"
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


def fit_head(features, targets):
    return LinearSVC(
        C=0.003,
        class_weight={0: 1.0, 1: 2.5},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)


def find_cut(targets, scores):
    order = np.argsort(scores)
    values = scores[order]
    best = None
    for cut in (values[:-1] + values[1:]) / 2:
        score = f1_score(targets, scores > cut, average="macro")
        row = (score, -abs(cut), cut)
        if best is None or row[:2] > best[:2]:
            best = row
    return best[2]


def build_train_head(table, all_features):
    indexes = table["source_index"].to_numpy()
    features = all_features[indexes]
    targets = table["target"].to_numpy()

    # Порог выбираем только по out-of-fold ответам train, val здесь не трогаем.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(table), dtype=np.float64)
    for fit_index, check_index in folds.split(features, targets):
        head = fit_head(features[fit_index], targets[fit_index])
        oof[check_index] = head.decision_function(features[check_index])
    cut = find_cut(targets, oof)
    return fit_head(features, targets), cut


def put_head(model, head, cut):
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - cut).float()
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)


def keep_batch_norm_fixed(model):
    # На трёх тысячах картинок статистики ImageNet надёжнее новых батчей.
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()


def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    keep_batch_norm_fixed(model)
    total_loss = 0.0
    for pictures, targets in loader:
        pictures = pictures.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(pictures), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
    all_features = np.load(FEATURES)["raw_features"]
    head, cut = build_train_head(train, all_features)

    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    put_head(model, head, cut)
    model.to(device)

    train_look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.86, 1.0), ratio=(0.90, 1.11)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.08, 0.08, 0.06, 0.01)], p=0.30
            ),
            transforms.ToTensor(),
            transforms.Normalize(weights.transforms().mean, weights.transforms().std),
        ]
    )
    train_loader = DataLoader(
        DogPictures(train, train_look), batch_size=64, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        DogPictures(val, weights.transforms()), batch_size=96, shuffle=False, num_workers=0
    )

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4[1].parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 1.8], device=device), label_smoothing=0.005
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4[1].parameters(), "lr": 2e-6},
            {"params": model.fc.parameters(), "lr": 8e-6},
        ],
        weight_decay=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 10)

    base_f1, base_matrix = check(model, val_loader, device)
    print("base", base_f1, base_matrix.tolist(), flush=True)
    best = (base_f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0)
    for epoch in range(10):
        loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        val_f1, matrix = check(model, val_loader, device)
        scheduler.step()
        print(
            f"epoch {epoch + 1}: loss={loss:.5f} val={val_f1:.6f} "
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
