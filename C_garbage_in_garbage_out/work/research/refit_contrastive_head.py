from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import DogPictures, best_cut, put_head


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
BACKBONE = RESEARCH / "contrastive_replay_candidate_weights.pt"
OUTPUT = RESEARCH / "contrastive_refit_weights.pt"
C_VALUES = (0.0001, 0.0003, 0.001, 0.003, 0.01)
WILD_WEIGHTS = (0.75, 1.0, 1.25, 1.5)


@torch.no_grad()
def extract_all(state, table, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    old_head = model.fc
    model.fc = nn.Identity()
    loader = DataLoader(
        DogPictures(table, ResNet18_Weights.DEFAULT.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    chunks = []
    for pictures in loader:
        chunks.append(model(pictures.to(device)).cpu())
    model.fc = old_head
    return torch.cat(chunks).numpy()


def fit_head(features, targets, c_value, wild_weight, seed):
    return LinearSVC(
        C=c_value,
        class_weight={0: 1.0, 1: wild_weight},
        dual="auto",
        max_iter=30_000,
        random_state=seed,
    ).fit(features, targets)


def grouped_oof(features, targets, groups, c_value, wild_weight):
    scores = np.zeros((3, len(targets)), dtype=np.float64)
    fold_ids = np.zeros((3, len(targets)), dtype=np.int64)
    for repeat, seed in enumerate((17, 29, 43)):
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_index, val_index) in enumerate(
            folds.split(features, targets, groups)
        ):
            head = fit_head(
                features[train_index], targets[train_index], c_value, wild_weight, seed
            )
            scores[repeat, val_index] = head.decision_function(features[val_index])
            fold_ids[repeat, val_index] = fold

    mean_scores = scores.mean(0)
    cutoff = best_cut(targets, mean_scores)
    answers = mean_scores > cutoff
    fold_scores = []
    for repeat in range(3):
        for fold in range(5):
            mask = fold_ids[repeat] == fold
            fold_scores.append(f1_score(targets[mask], answers[mask], average="macro"))
    return {
        "cutoff": float(cutoff),
        "oof_f1": f1_score(targets, answers, average="macro"),
        "mean_fold": float(np.mean(fold_scores)),
        "worst_fold": float(np.min(fold_scores)),
    }


def main() -> None:
    species = pd.read_csv(RESEARCH / "species_manifest.csv")
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    state = torch.load(BACKBONE, map_location="cpu", weights_only=True)
    features = extract_all(state, original, device)

    indexes = species["source_index"].to_numpy()
    targets = species["target"].to_numpy()
    fit_features = features[indexes]
    semantics = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["logits"]
    groups = semantics[indexes].argmax(1)

    rows = []
    candidates = {}
    for c_value in C_VALUES:
        for wild_weight in WILD_WEIGHTS:
            result = grouped_oof(
                fit_features, targets, groups, c_value, wild_weight
            )
            head = fit_head(fit_features, targets, c_value, wild_weight, 71)
            full_answers = head.decision_function(fit_features) > result["cutoff"]
            row = {
                "c": c_value,
                "wild_weight": wild_weight,
                **result,
                "full_f1": f1_score(targets, full_answers, average="macro"),
                "full_errors": int((full_answers != targets).sum()),
            }
            rows.append(row)
            candidates[(c_value, wild_weight)] = head
            print(row, flush=True)

    # OOF важнее идеального запоминания train, но из близких вариантов берём
    # тот, который не оставляет заведомых ошибок на проверенной разметке.
    top_oof = max(row["oof_f1"] for row in rows)
    pool = [row for row in rows if row["oof_f1"] >= top_oof - 0.0015]
    best = max(
        pool,
        key=lambda row: (
            row["full_errors"] == 0,
            row["mean_fold"] + 0.25 * row["worst_fold"],
            -row["full_errors"],
            -row["c"],
        ),
    )
    head = candidates[(best["c"], best["wild_weight"])]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(state, strict=True)
    put_head(model, head, best["cutoff"])
    final_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    torch.save(final_state, OUTPUT)
    np.save(RESEARCH / "contrastive_features.npy", features)
    pd.DataFrame(rows).to_csv(RESEARCH / "contrastive_head_sweep.csv", index=False)
    print("selected", best, flush=True)
    print("saved", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
