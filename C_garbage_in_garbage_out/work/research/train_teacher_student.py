from pathlib import Path
import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import DogPictures, TASK_ROOT, keep_batch_norm_fixed


RESEARCH = TASK_ROOT / "work" / "research"
START = RESEARCH / "multiview_candidate_weights.pt"
SEED = 20260720
WILD = list(range(269, 276)) + list(range(277, 281))


def teacher_logits(logits):
    domestic = torch.logsumexp(logits[:, 151:269], dim=1)
    wild = torch.logsumexp(logits[:, WILD], dim=1)
    return torch.stack([domestic, wild], dim=1)


def train_epoch(student, teacher, loader, optimizer, device, hard_alpha):
    student.train()
    keep_batch_norm_fixed(student)
    teacher.eval()
    total = 0.0
    hard_total = 0.0
    soft_total = 0.0
    temperature = 2.0

    for pictures, targets in loader:
        pictures = pictures.to(device)
        targets = targets.to(device)
        with torch.no_grad():
            soft = F.softmax(teacher_logits(teacher(pictures)) / temperature, dim=1)

        output = student(pictures)
        hard_loss = F.cross_entropy(
            output,
            targets,
            weight=torch.tensor([1.0, 1.35], device=device),
            label_smoothing=0.02,
        )
        soft_loss = F.kl_div(
            F.log_softmax(output / temperature, dim=1),
            soft,
            reduction="batchmean",
        ) * temperature**2
        loss = hard_alpha * hard_loss + (1 - hard_alpha) * soft_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        total += loss.item() * len(targets)
        hard_total += hard_loss.item() * len(targets)
        soft_total += soft_loss.item() * len(targets)

    size = len(loader.dataset)
    return total / size, hard_total / size, soft_total / size


@torch.no_grad()
def check(student, teacher, loader, device):
    student.eval()
    teacher.eval()
    truth, answers, teacher_answers = [], [], []
    for pictures, targets in loader:
        pictures = pictures.to(device)
        output = student(pictures)
        teacher_output = teacher_logits(teacher(pictures))
        truth.extend(targets.tolist())
        answers.extend(output.argmax(1).cpu().tolist())
        teacher_answers.extend(teacher_output.argmax(1).cpu().tolist())

    truth = np.asarray(truth)
    answers = np.asarray(answers)
    teacher_answers = np.asarray(teacher_answers)
    return {
        "f1": f1_score(truth, answers, average="macro"),
        "teacher_f1": f1_score(truth, teacher_answers, average="macro"),
        "agreement": float((answers == teacher_answers).mean()),
        "matrix": confusion_matrix(truth, answers).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard-alpha", type=float, default=0.55)
    parser.add_argument("--tag", default="mixed")
    parser.add_argument("--backbone-lr", type=float, default=1.5e-5)
    parser.add_argument("--head-lr", type=float, default=8e-5)
    parser.add_argument("--epochs", type=int, default=8)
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
    print("device", device, flush=True)

    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    train = table[table["split"] == "train"].copy()
    val = table[table["split"] == "val"].copy()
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
        DogPictures(train, train_look), batch_size=48, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        DogPictures(val, weights.transforms()), batch_size=96, shuffle=False, num_workers=0
    )

    teacher = models.resnet18(weights=weights).to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    student = models.resnet18(weights=None)
    student.fc = nn.Linear(student.fc.in_features, 2)
    student.load_state_dict(torch.load(START, map_location="cpu", weights_only=True))
    student.to(device)
    for parameter in student.parameters():
        parameter.requires_grad = False
    for parameter in student.layer4.parameters():
        parameter.requires_grad = True
    for parameter in student.fc.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW(
        [
            {"params": student.layer4.parameters(), "lr": args.backbone_lr},
            {"params": student.fc.parameters(), "lr": args.head_lr},
        ],
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    print("epoch 0", check(student, teacher, val_loader, device), flush=True)
    rows = []
    for epoch in range(1, args.epochs + 1):
        loss, hard_loss, soft_loss = train_epoch(
            student, teacher, train_loader, optimizer, device, args.hard_alpha
        )
        scheduler.step()
        result = check(student, teacher, val_loader, device)
        rows.append(
            {
                "epoch": epoch,
                "loss": loss,
                "hard_loss": hard_loss,
                "soft_loss": soft_loss,
                **result,
            }
        )
        output = RESEARCH / f"teacher_student_{args.tag}_epoch_{epoch}.pt"
        torch.save(
            {
                name: value.detach().cpu()
                for name, value in student.state_dict().items()
            },
            output,
        )
        print(
            "epoch",
            epoch,
            f"loss={loss:.5f}",
            result,
            flush=True,
        )

    pd.DataFrame(rows).to_csv(
        RESEARCH / f"teacher_student_{args.tag}_metrics.csv", index=False
    )


if __name__ == "__main__":
    main()
