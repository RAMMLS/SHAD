from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import DogPictures, keep_batch_norm_fixed


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
BASE = RESEARCH / "score_14_16_weights.pt"
SEEDS = (20260730, 20260731, 20260732)
EPOCHS = 3


def image_features(model: nn.Module, pictures: torch.Tensor) -> torch.Tensor:
    pictures = model.conv1(pictures)
    pictures = model.bn1(pictures)
    pictures = model.relu(pictures)
    pictures = model.maxpool(pictures)
    pictures = model.layer1(pictures)
    pictures = model.layer2(pictures)
    pictures = model.layer3(pictures)
    pictures = model.layer4(pictures)
    return torch.flatten(model.avgpool(pictures), 1)


def contrastive_loss(features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # В одном классе много разных пород. Не тянем их в одну точку слишком
    # сильно: этот loss только помогает общей границе domestic / wild.
    features = F.normalize(features, dim=1)
    similarity = features @ features.T / 0.14
    diagonal = torch.eye(len(targets), dtype=torch.bool, device=targets.device)
    positives = (targets[:, None] == targets[None, :]) & ~diagonal

    similarity = similarity - similarity.max(dim=1, keepdim=True).values.detach()
    denominator = (torch.exp(similarity) * ~diagonal).sum(1).clamp_min(1e-12)
    log_probability = similarity - denominator.log()[:, None]
    positive_count = positives.sum(1).clamp_min(1)
    return -(log_probability * positives).sum(1).div(positive_count).mean()


def balanced_sampler(table: pd.DataFrame, seed: int) -> WeightedRandomSampler:
    semantics = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["logits"]
    source_indexes = table["source_index"].to_numpy()
    visual_group = semantics[source_indexes].argmax(1)
    targets = table["target"].to_numpy()

    class_count = pd.Series(targets).value_counts().to_dict()
    group_count = pd.Series(visual_group).value_counts().to_dict()
    sample_weights = np.array(
        [
            1.0 / class_count[int(target)] / np.sqrt(group_count[int(group)])
            for target, group in zip(targets, visual_group)
        ],
        dtype=np.float64,
    )
    sample_weights /= sample_weights.mean()
    return WeightedRandomSampler(
        torch.from_numpy(sample_weights),
        num_samples=len(table),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def train_one(seed: int, table: pd.DataFrame, device: torch.device) -> dict[str, torch.Tensor]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    imagenet = ResNet18_Weights.DEFAULT
    train_look = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.10, 0.10, 0.07, 0.01)], p=0.35
            ),
            transforms.RandomAffine(5, translate=(0.03, 0.03), scale=(0.95, 1.05)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(imagenet.transforms().mean, imagenet.transforms().std),
        ]
    )
    loader = DataLoader(
        DogPictures(table, train_look),
        batch_size=72,
        sampler=balanced_sampler(table, seed),
        num_workers=0,
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True))
    model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer3[1].parameters():
        parameter.requires_grad = True
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer3[1].parameters(), "lr": 3.0e-6},
            {"params": model.layer4.parameters(), "lr": 1.2e-5},
            {"params": model.fc.parameters(), "lr": 4.0e-5},
        ],
        weight_decay=4e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    class_weight = torch.tensor([1.0, 1.15], device=device)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        keep_batch_norm_fixed(model)
        total = 0.0
        for pictures, targets in loader:
            pictures = pictures.to(device)
            targets = targets.to(device)
            features = image_features(model, pictures)
            logits = model.fc(features)
            classification = F.cross_entropy(
                logits, targets, weight=class_weight, label_smoothing=0.01
            )
            metric = contrastive_loss(features, targets)
            loss = classification + 0.02 * metric

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(targets)
        scheduler.step()
        print(
            "seed", seed, "epoch", epoch, "loss", f"{total / len(table):.6f}",
            flush=True,
        )

    state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    output = RESEARCH / f"contrastive_seed_{seed}.pt"
    torch.save(state, output)
    print("saved", output, flush=True)
    return state


def average_states(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    averaged = {}
    for name, value in states[0].items():
        if value.is_floating_point():
            averaged[name] = torch.stack([state[name] for state in states]).mean(0)
        else:
            averaged[name] = value.clone()
    return averaged


def main() -> None:
    table = pd.read_csv(RESEARCH / "species_manifest.csv")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device", device, "rows", len(table), flush=True)
    states = [train_one(seed, table, device) for seed in SEEDS]
    output = RESEARCH / "contrastive_averaged.pt"
    torch.save(average_states(states), output)
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
