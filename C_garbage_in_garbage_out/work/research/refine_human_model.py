from pathlib import Path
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
OUTPUT = TASK_ROOT / "work" / "research" / "refined_human_weights.pt"
SEED = 20260720
THRESHOLD = 0.137
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def train_look():
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.88, 1.14)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.08, 0.08, 0.06, 0.01)], p=0.35),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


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


def put_svm_head(model, head, threshold):
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - threshold).float()
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)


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
    for threshold in np.linspace(-1.0, 1.0, 401):
        answer = scores > threshold
        score = f1_score(truth, answer, average="macro")
        row = (score, -abs(threshold), threshold, confusion_matrix(truth, answer))
        if best is None or row[:2] > best[:2]:
            best = row
    return best[0], best[2], best[3]


def shift_state(state, threshold):
    answer = {name: value.detach().cpu().clone() for name, value in state.items()}
    answer["fc.bias"][0] += threshold / 2
    answer["fc.bias"][1] -= threshold / 2
    return answer


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = F.cross_entropy(
            logits,
            targets,
            weight=torch.tensor([1.0, 2.0], device=device),
            label_smoothing=0.005,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(targets)
    return total / len(loader.dataset)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    table = pd.read_csv(TASK_ROOT / "work" / "reviewed_manifest.csv")
    train = table[table["split"] == "train"]
    val = table[table["split"] == "val"]
    features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    head = LinearSVC(
        C=0.003,
        class_weight={0: 1.0, 1: 2.0},
        dual="auto",
        max_iter=10000,
        random_state=SEED,
    ).fit(features[train["source_index"]], train["target"])

    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    put_svm_head(model, head, THRESHOLD)
    model.to(device)
    train_loader = DataLoader(
        Pictures(train, train_look()), batch_size=64, shuffle=True, num_workers=4, persistent_workers=True
    )
    val_loader = DataLoader(
        Pictures(val, ResNet18_Weights.DEFAULT.transforms()), batch_size=64, shuffle=False, num_workers=4
    )
    score, threshold, matrix = check(model, val_loader, device)
    print(f"start: F1={score:.5f}, threshold={threshold:+.3f}, matrix={matrix.tolist()}")

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4[1].parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4[1].parameters(), "lr": 2e-6},
            {"params": model.fc.parameters(), "lr": 8e-6},
        ],
        weight_decay=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 12)
    best = (score, shift_state(model.state_dict(), threshold), 0, threshold)
    for epoch in range(12):
        loss = train_epoch(model, train_loader, optimizer, device)
        score, threshold, matrix = check(model, val_loader, device)
        scheduler.step()
        print(
            f"epoch {epoch + 1:02d}: loss={loss:.4f}, F1={score:.5f}, "
            f"threshold={threshold:+.3f}, matrix={matrix.tolist()}"
        )
        if score > best[0] + 1e-6:
            best = (score, shift_state(model.state_dict(), threshold), epoch + 1, threshold)
    torch.save(best[1], OUTPUT)
    print(f"saved {OUTPUT}; best={best[0]:.5f}, epoch={best[2]}, threshold={best[3]:+.3f}")


if __name__ == "__main__":
    main()
