from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
OUTPUT = RESEARCH / "grouped_candidate_weights.pt"

SEED = 20260720
C_VALUE = 0.001
WILD_WEIGHT = 1.25
# Этот порог получен на проверке, где целые ImageNet-кластеры не попадали
# в обучение. Так мы меньше подстраиваемся под знакомые породы.
CUTOFF = -0.09579169988073227


def checked_labels() -> tuple[np.ndarray, np.ndarray]:
    labels: dict[int, int] = {}

    # Начинаем с широкого ручного среза, затем более поздние проверки
    # переопределяют две старые спорные метки.
    for name in ("human_clean_manifest.csv",):
        table = pd.read_csv(RESEARCH / name)
        labels.update(zip(table["source_index"], table["target"]))

    for name in ("reviewed_manifest.csv", "curated_manifest.csv"):
        table = pd.read_csv(TASK_ROOT / "work" / name)
        labels.update(zip(table["source_index"], table["target"]))

    # Эти два кадра не входили в итоговый curated manifest, но на них класс
    # различим однозначно: обычная домашняя собака и дикая лиса.
    labels[2880] = 0
    labels[1369] = 1

    indexes = np.array(sorted(labels), dtype=np.int64)
    targets = np.array([labels[index] for index in indexes], dtype=np.int64)
    return indexes, targets


def put_head(state: dict[str, torch.Tensor], head: LinearSVC) -> None:
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - CUTOFF).float()

    # Серверу нужны два логита, хотя решение задаётся одной гиперплоскостью.
    state["fc.weight"][0].copy_(-direction / 2)
    state["fc.weight"][1].copy_(direction / 2)
    state["fc.bias"][0].copy_(-shift / 2)
    state["fc.bias"][1].copy_(shift / 2)


def main() -> None:
    indexes, targets = checked_labels()
    features = np.load(RESEARCH / "last_lr5e5_epoch2_features.npy")

    head = LinearSVC(
        C=C_VALUE,
        class_weight={0: 1.0, 1: WILD_WEIGHT},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features[indexes], targets)

    state = torch.load(
        RESEARCH / "search_last_lr5e5_epoch2.pt",
        map_location="cpu",
        weights_only=True,
    )
    state = {name: value.detach().cpu().clone() for name, value in state.items()}
    put_head(state, head)
    torch.save(state, OUTPUT)

    scores = head.decision_function(features) - CUTOFF
    print("checked rows:", len(indexes))
    print("prediction counts:", np.bincount(scores > 0, minlength=2).tolist())
    print("saved:", OUTPUT)


if __name__ == "__main__":
    main()
