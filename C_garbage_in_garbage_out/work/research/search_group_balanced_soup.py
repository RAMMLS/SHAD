from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import ResNet18_Weights

from audit_saved_backbones import check_recipe, make_folds, time_groups
from build_grouped_candidate import checked_labels
from search_backbone_finetune import DogPictures, extract_features
from search_grouped_final_soup import mix_states


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
CURRENT = RESEARCH / "grouped_final_soup_0.50.pt"
RARE = RESEARCH / "group_balance_1.00_epoch_1.pt"
ALPHAS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
RECIPES = [
    (c_value, wild_weight)
    for c_value in (0.0003, 0.001, 0.003, 0.01)
    for wild_weight in (0.75, 1.0, 1.25, 1.5)
]
SEED = 20260720


def curated_holdout(features, indexes, targets, top_groups, c_value, wild_weight):
    curated = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    place = {int(index): number for number, index in enumerate(indexes)}
    fit = np.array(
        [place[int(index)] for index in curated.loc[curated["split"] == "train", "source_index"]]
    )
    val = np.array(
        [place[int(index)] for index in curated.loc[curated["split"] == "val", "source_index"]]
    )
    folds = make_folds(targets[fit], top_groups[fit])
    _, _, cutoff = check_recipe(
        features[fit], targets[fit], folds, c_value, wild_weight
    )
    head = LinearSVC(
        C=c_value,
        class_weight={0: 1.0, 1: wild_weight},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features[fit], targets[fit])
    answers = head.decision_function(features[val]) > cutoff
    train_counts = pd.Series(top_groups[fit]).value_counts()
    rare = np.array([train_counts.get(int(group), 0) <= 10 for group in top_groups[val]])
    return {
        "val_f1": f1_score(targets[val], answers, average="macro"),
        "val_errors": int((targets[val] != answers).sum()),
        "rare_f1": f1_score(targets[val][rare], answers[rare], average="macro"),
        "rare_errors": int((targets[val][rare] != answers[rare]).sum()),
    }


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    indexes, targets = checked_labels()
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    checked = original.iloc[indexes].copy().reset_index(drop=True)
    checked["target"] = targets
    loader = DataLoader(
        DogPictures(checked, ResNet18_Weights.DEFAULT.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    baseline = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    top_groups = baseline["logits"][indexes].argmax(1)
    folds = {
        "top": make_folds(targets, top_groups),
        "time": make_folds(targets, time_groups(original, indexes)),
    }
    current = torch.load(CURRENT, map_location="cpu", weights_only=True)
    rare = torch.load(RARE, map_location="cpu", weights_only=True)
    rows = []

    for alpha in ALPHAS:
        state = mix_states(current, rare, alpha)
        stem = f"group_balanced_soup_{alpha:.2f}"
        torch.save(state, RESEARCH / f"{stem}.pt")
        feature_path = RESEARCH / f"{stem}_features.npy"
        if alpha == 0:
            features = np.load(RESEARCH / "grouped_final_soup_0.50_features.npy")
            np.save(feature_path, features)
        elif feature_path.exists():
            features = np.load(feature_path)
        else:
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, 2)
            model.load_state_dict(state, strict=True)
            model.to(device)
            features = extract_features(model, loader, device)
            np.save(feature_path, features)

        alpha_rows = []
        for c_value, wild_weight in RECIPES:
            row = {"alpha": alpha, "c": c_value, "wild_weight": wild_weight}
            for name, scheme in folds.items():
                mean, worst, cutoff = check_recipe(
                    features, targets, scheme, c_value, wild_weight
                )
                row[name] = mean
                row[f"{name}_worst"] = worst
                row[f"{name}_cut"] = cutoff
            row.update(
                curated_holdout(
                    features, indexes, targets, top_groups, c_value, wild_weight
                )
            )
            row["rank"] = (
                2 * row["top"]
                + row["top_worst"]
                + row["time"]
                + row["time_worst"]
            )
            rows.append(row)
            alpha_rows.append(row)
        best = max(alpha_rows, key=lambda row: row["rank"])
        print("alpha", alpha, "best", best, flush=True)

    result = pd.DataFrame(rows).sort_values("rank", ascending=False)
    result.to_csv(RESEARCH / "group_balanced_soup_sweep.csv", index=False)
    print(result.head(30).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
