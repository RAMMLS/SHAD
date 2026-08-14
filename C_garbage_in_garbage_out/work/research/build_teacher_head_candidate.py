from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
OUTPUT = RESEARCH / "teacher_head_candidate_weights.pt"
SEED = 20260720

BACKBONE = RESEARCH / "recovered_final_soup_0.40.pt"
FEATURES = RESEARCH / "recovered_final_soup_0.40_features.npy"
C_VALUE = 0.01
WILD_WEIGHT = 1.25
TEACHER_WEIGHT = 0.25
CUTOFF = 0.4149308965458718
WILD = np.r_[np.arange(269, 276), np.arange(277, 281)]


def teacher_labels():
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    logits = bundle["logits"]
    shifted = logits - logits.max(1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(1, keepdims=True)
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, WILD].sum(1)
    return (wild > domestic).astype(np.int64)


def main():
    features = np.load(FEATURES)
    checked = pd.read_csv(RESEARCH / "recovered_manifest.csv")
    checked_indexes = checked["source_index"].to_numpy()
    checked_targets = checked["target"].to_numpy()

    archive = pd.read_csv(RESEARCH / "archive_order.csv").sort_values("i")
    teacher_indexes = archive.loc[archive["can"], "i"].astype(int).to_numpy()
    teacher_targets = teacher_labels()[teacher_indexes]

    # Проверенные метки остаются главными. Семантический учитель получает
    # небольшой вес и помогает только на границе похожих пород и диких видов.
    indexes = np.r_[checked_indexes, teacher_indexes]
    targets = np.r_[checked_targets, teacher_targets]
    sample_weights = np.r_[
        np.ones(len(checked_indexes)),
        np.full(len(teacher_indexes), TEACHER_WEIGHT),
    ]
    head = LinearSVC(
        C=C_VALUE,
        class_weight={0: 1.0, 1: WILD_WEIGHT},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features[indexes], targets, sample_weight=sample_weights)

    state = torch.load(BACKBONE, map_location="cpu", weights_only=True)
    state = {name: value.detach().cpu().clone() for name, value in state.items()}
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - CUTOFF).float()
    state["fc.weight"][0].copy_(-direction / 2)
    state["fc.weight"][1].copy_(direction / 2)
    state["fc.bias"][0].copy_(-shift / 2)
    state["fc.bias"][1].copy_(shift / 2)
    torch.save(state, OUTPUT)

    answers = head.decision_function(features) > CUTOFF
    print("prediction counts:", np.bincount(answers, minlength=2).tolist())
    print("saved:", OUTPUT)


if __name__ == "__main__":
    main()
