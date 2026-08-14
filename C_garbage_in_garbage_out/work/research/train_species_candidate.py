from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import DogPictures, keep_batch_norm_fixed


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
BASE = RESEARCH / "score_14_16_weights.pt"
SEEDS = (20260720, 20260721, 20260722)
EPOCHS = 2
HARD_ANCHORS = (383, 2484, 3257, 3581, 907, 1020, 3179, 3928)


def hard_cluster(table: pd.DataFrame) -> set[int]:
    raw = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    raw = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    source_indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    place = {int(source): number for number, source in enumerate(source_indexes)}
    selected = set()

    # Берём соседей трудного кадра только внутри его проверенного класса.
    for anchor in HARD_ANCHORS:
        anchor_place = place[anchor]
        scores = raw[source_indexes] @ raw[anchor]
        scores[targets != targets[anchor_place]] = -np.inf
        selected.update(np.argsort(scores)[-24:].tolist())
    return selected


def make_sampler(table: pd.DataFrame, seed: int, hard: set[int]) -> WeightedRandomSampler:
    # Wild-класс заметно меньше, а трудные видовые кластеры не должны снова
    # раствориться среди тысяч простых собак.
    weights = np.where(table["target"].to_numpy() == 1, 2.0, 1.0)
    weights[list(hard)] *= 6.0
    place = {int(source): number for number, source in enumerate(table["source_index"])}
    for anchor in HARD_ANCHORS:
        weights[place[anchor]] *= 2.0
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(table),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def train_once(seed: int, table: pd.DataFrame, device: torch.device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    weights = ResNet18_Weights.DEFAULT
    look = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.08, 0.08, 0.05, 0.01)], p=0.30
            ),
            transforms.RandomAffine(4, translate=(0.025, 0.025), scale=(0.96, 1.04)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(weights.transforms().mean, weights.transforms().std),
        ]
    )
    hard = hard_cluster(table)
    loader = DataLoader(
        DogPictures(table, look),
        batch_size=64,
        sampler=make_sampler(table, seed, hard),
        num_workers=0,
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True))
    model.to(device)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4[1].parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4[1].parameters(), "lr": 2.0e-5},
            {"params": model.fc.parameters(), "lr": 5.0e-5},
        ],
        weight_decay=3e-4,
    )
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 1.15], device=device), label_smoothing=0.01
    )

    total = 0.0
    for _ in range(EPOCHS):
        model.train()
        keep_batch_norm_fixed(model)
        for pictures, targets in loader:
            pictures = pictures.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(pictures), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(targets)

    state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    output = RESEARCH / f"species_replay_seed_{seed}.pt"
    torch.save(state, output)
    print(
        "seed", seed, "loss", f"{total / (EPOCHS * len(table)):.6f}",
        "hard", len(hard), "saved", output, flush=True,
    )
    return state


def average_states(states):
    result = {}
    for name, value in states[0].items():
        if value.is_floating_point():
            result[name] = torch.stack([state[name] for state in states]).mean(0)
        else:
            result[name] = value.clone()
    return result


def main() -> None:
    table = pd.read_csv(RESEARCH / "species_manifest.csv")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    states = [train_once(seed, table, device) for seed in SEEDS]
    averaged = average_states(states)
    output = RESEARCH / "species_replay_averaged.pt"
    torch.save(averaged, output)
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
