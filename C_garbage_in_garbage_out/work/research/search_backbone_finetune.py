from pathlib import Path
import argparse
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
RESEARCH = TASK_ROOT / "work" / "research"
MANIFEST = TASK_ROOT / "work" / "curated_manifest.csv"
SEED = 20260720


class DogPictures(Dataset):
    def __init__(self, table, look, with_target=True):
        self.paths = [DATA_ROOT / name for name in table["file_name"]]
        self.targets = table["target"].astype(int).tolist()
        self.look = look
        self.with_target = with_target

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as picture:
            picture = ImageOps.exif_transpose(picture).convert("RGB")
        tensor = self.look(picture)
        if self.with_target:
            return tensor, self.targets[index]
        return tensor


def fit_head(features, targets):
    return LinearSVC(
        C=0.01,
        class_weight={0: 1.0, 1: 1.75},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)


def best_cut(targets, scores):
    order = np.argsort(scores)
    values = scores[order]
    best = (-1.0, 0.0)
    for cutoff in (values[:-1] + values[1:]) / 2:
        score = f1_score(targets, scores > cutoff, average="macro")
        candidate = (score, -abs(cutoff), cutoff)
        if candidate[:2] > best[:2]:
            best = candidate
    return best[2]


def fit_with_oof_cut(features, targets):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = np.zeros(len(targets), dtype=np.float64)
    for train_index, check_index in folds.split(features, targets):
        head = fit_head(features[train_index], targets[train_index])
        scores[check_index] = head.decision_function(features[check_index])
    return fit_head(features, targets), best_cut(targets, scores)


def put_head(model, head, cutoff):
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - cutoff).float()
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)


def keep_batch_norm_fixed(model):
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
def extract_features(model, loader, device):
    model.eval()
    old_head = model.fc
    model.fc = nn.Identity()
    chunks = []
    for pictures in loader:
        chunks.append(model(pictures.to(device)).cpu())
    model.fc = old_head
    return torch.cat(chunks).numpy()


def evaluate_features(features, targets, fit_mask, val_mask, hard_mask):
    head, cutoff = fit_with_oof_cut(features[fit_mask], targets[fit_mask])
    rows = {"cut": cutoff}
    for name, mask in (("val", val_mask), ("hard", hard_mask)):
        scores = head.decision_function(features[mask])
        answers = scores > cutoff
        rows[f"{name}_f1"] = f1_score(targets[mask], answers, average="macro")
        rows[f"{name}_matrix"] = confusion_matrix(targets[mask], answers).tolist()
    return rows


def trainable_groups(model, mode, backbone_lr, head_lr):
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    groups = [{"params": model.fc.parameters(), "lr": head_lr}]

    if mode == "last":
        for parameter in model.layer4[1].parameters():
            parameter.requires_grad = True
        groups.insert(0, {"params": model.layer4[1].parameters(), "lr": backbone_lr})
    elif mode == "layer4":
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        groups.insert(0, {"params": model.layer4.parameters(), "lr": backbone_lr})
    elif mode == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True
        groups = [
            {
                "params": [
                    parameter
                    for name, parameter in model.named_parameters()
                    if not name.startswith("fc.")
                ],
                "lr": backbone_lr,
            },
            {"params": model.fc.parameters(), "lr": head_lr},
        ]
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("last", "layer4", "full"), required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--hard-repeats", type=int, default=6)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=5e-5)
    parser.add_argument("--split-seed", type=int, default=SEED)
    args = parser.parse_args()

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
    print("device", device, "mode", args.mode, flush=True)

    table = pd.read_csv(MANIFEST).reset_index(drop=True)
    audit = pd.read_csv(RESEARCH / "curated_oof_audit.csv")
    hard_sources = set(audit.loc[audit["against"] >= 14, "source_index"])
    hard_rows = table[
        (table["split"] == "train") & table["source_index"].isin(hard_sources)
    ]
    hard_fit_index, hard_check_index = train_test_split(
        hard_rows.index,
        test_size=0.5,
        stratify=hard_rows["target"],
        random_state=args.split_seed,
    )
    hard_fit_index = set(hard_fit_index)
    hard_check_index = set(hard_check_index)
    fit_mask = (table["split"] == "train") & (
        ~table["source_index"].isin(hard_sources) | table.index.isin(hard_fit_index)
    )
    val_mask = table["split"] == "val"
    hard_mask = pd.Series(table.index.isin(hard_check_index), index=table.index)
    targets = table["target"].to_numpy()
    print(
        "rows",
        {"fit": int(fit_mask.sum()), "val": int(val_mask.sum()), "hard": int(hard_mask.sum())},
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
    train_table = table[fit_mask].copy()
    hard_train = table.loc[sorted(hard_fit_index)]
    train_table = pd.concat(
        [train_table] + [hard_train] * args.hard_repeats, ignore_index=True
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
    center_features = raw[table["source_index"].to_numpy()]
    head, cutoff = fit_with_oof_cut(center_features[fit_mask], targets[fit_mask])
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    put_head(model, head, cutoff)
    model.to(device)

    first = evaluate_features(
        center_features, targets, fit_mask.to_numpy(), val_mask.to_numpy(), hard_mask.to_numpy()
    )
    print("epoch 0", first, flush=True)
    rows = [{"epoch": 0, "loss": None, **first}]

    optimizer = torch.optim.AdamW(
        trainable_groups(model, args.mode, args.backbone_lr, args.head_lr),
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 1.5], device=device), label_smoothing=0.02
    )
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        scheduler.step()
        features = extract_features(model, feature_loader, device)
        result = evaluate_features(
            features, targets, fit_mask.to_numpy(), val_mask.to_numpy(), hard_mask.to_numpy()
        )
        rows.append({"epoch": epoch, "loss": loss, **result})
        torch.save(
            {name: value.detach().cpu() for name, value in model.state_dict().items()},
            RESEARCH / f"search_{args.mode}_epoch_{epoch}.pt",
        )
        print(f"epoch {epoch} loss={loss:.5f}", result, flush=True)

    output = RESEARCH / f"search_{args.mode}_metrics.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
