from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import DogPictures, keep_batch_norm_fixed


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720
EPOCHS = 6
WILD = list(range(269, 276)) + list(range(277, 281))


def dog_logits(output):
    domestic = torch.logsumexp(output[:, 151:269], dim=1)
    wild = torch.logsumexp(output[:, WILD], dim=1)
    return torch.stack([domestic, wild], dim=1)


def train_epoch(student, teacher, loader, optimizer, device):
    student.train()
    keep_batch_norm_fixed(student)
    teacher.eval()
    total = 0.0
    temperature = 2.0

    for pictures, _ in loader:
        pictures = pictures.to(device)
        with torch.no_grad():
            wanted = F.softmax(dog_logits(teacher(pictures)) / temperature, dim=1)
        answer = student(pictures)
        loss = F.kl_div(
            F.log_softmax(answer / temperature, dim=1),
            wanted,
            reduction="batchmean",
        ) * temperature**2

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(pictures)
    return total / len(loader.dataset)


@torch.no_grad()
def check(student, teacher, loader, device, tables):
    student.eval()
    teacher.eval()
    student_chunks = []
    teacher_chunks = []
    for pictures, _ in loader:
        pictures = pictures.to(device)
        student_chunks.append(student(pictures).cpu())
        teacher_chunks.append(dog_logits(teacher(pictures)).cpu())

    student_logits = torch.cat(student_chunks)
    teacher_logits = torch.cat(teacher_chunks)
    student_answer = student_logits.argmax(1).numpy()
    teacher_answer = teacher_logits.argmax(1).numpy()
    row = {
        "agreement": float((student_answer == teacher_answer).mean()),
        "wild_count": int(student_answer.sum()),
    }
    for name, table in tables.items():
        indexes = table["source_index"].to_numpy()
        targets = table["target"].to_numpy()
        answers = student_answer[indexes]
        row[f"{name}_f1"] = f1_score(targets, answers, average="macro")
        row[f"{name}_errors"] = int((targets != answers).sum())
        row[f"{name}_matrix"] = str(confusion_matrix(targets, answers).tolist())
    return row, torch.softmax(student_logits, dim=1).numpy()


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    archive = pd.read_csv(RESEARCH / "archive_order.csv")
    canid_indexes = archive.loc[archive["can"], "i"].astype(int).to_numpy()
    train = original.iloc[canid_indexes].copy().reset_index(drop=True)
    train["target"] = 0
    all_pictures = original.copy()
    all_pictures["target"] = 0

    weights = ResNet18_Weights.DEFAULT
    mean, std = weights.transforms().mean, weights.transforms().std
    train_look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.72, 1.0), ratio=(0.82, 1.22)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.16, 0.16, 0.10, 0.02)], p=0.45
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    train_loader = DataLoader(
        DogPictures(train, train_look),
        batch_size=48,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
    check_loader = DataLoader(
        DogPictures(all_pictures, weights.transforms()),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    tables = {
        "curated": pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv"),
        "human": pd.read_csv(RESEARCH / "human_clean_manifest.csv"),
        "recovered": pd.read_csv(RESEARCH / "recovered_manifest.csv"),
    }

    teacher = models.resnet18(weights=weights).to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    student = models.resnet18(weights=None)
    student.fc = nn.Linear(student.fc.in_features, 2)
    student.load_state_dict(
        torch.load(TASK_ROOT / "weights.pt", map_location="cpu", weights_only=True)
    )
    student.to(device)
    for parameter in student.parameters():
        parameter.requires_grad = False
    for parameter in student.layer4[1].parameters():
        parameter.requires_grad = True
    for parameter in student.fc.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW(
        [
            {"params": student.layer4[1].parameters(), "lr": 2e-5},
            {"params": student.fc.parameters(), "lr": 6e-5},
        ],
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    rows = []

    for epoch in range(EPOCHS + 1):
        loss = None if epoch == 0 else train_epoch(
            student, teacher, train_loader, optimizer, device
        )
        if epoch:
            scheduler.step()
        result, probabilities = check(student, teacher, check_loader, device, tables)
        result.update({"epoch": epoch, "loss": loss})
        rows.append(result)
        state = {
            name: value.detach().cpu().clone()
            for name, value in student.state_dict().items()
        }
        torch.save(state, RESEARCH / f"all_canids_teacher_epoch_{epoch}.pt")
        np.save(TASK_ROOT / "work" / f"all_canids_teacher_epoch_{epoch}_probs.npy", probabilities)
        print(result, flush=True)

    frame = pd.DataFrame(rows).sort_values(
        ["agreement", "human_f1", "recovered_f1"], ascending=False
    )
    frame.to_csv(RESEARCH / "all_canids_teacher_metrics.csv", index=False)
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
