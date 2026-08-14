from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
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
ALPHAS = (0.0, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.80, 1.0)
RECIPES = [
    (c_value, wild_weight)
    for c_value in (0.0003, 0.001, 0.003, 0.01)
    for wild_weight in (0.75, 1.0, 1.25, 1.5)
]


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    loader = DataLoader(
        DogPictures(original, ResNet18_Weights.DEFAULT.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    indexes, targets = checked_labels()
    recovered = pd.read_csv(RESEARCH / "recovered_manifest.csv")
    recovered_indexes = recovered["source_index"].to_numpy()
    recovered_targets = recovered["target"].to_numpy()
    baseline = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    top_all = baseline["logits"].argmax(1)
    checked_folds = {
        "top": make_folds(targets, top_all[indexes]),
        "time": make_folds(targets, time_groups(original, indexes)),
    }
    recovered_folds = make_folds(recovered_targets, top_all[recovered_indexes])
    current = torch.load(
        RESEARCH / "grouped_final_soup_0.50.pt", map_location="cpu", weights_only=True
    )
    recovered_state = torch.load(
        RESEARCH / "recovered_final_backbone.pt", map_location="cpu", weights_only=True
    )
    rows = []

    for alpha in ALPHAS:
        state = mix_states(current, recovered_state, alpha)
        stem = f"recovered_final_soup_{alpha:.2f}"
        torch.save(state, RESEARCH / f"{stem}.pt")
        feature_path = RESEARCH / f"{stem}_features.npy"
        if feature_path.exists():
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
            for name, folds in checked_folds.items():
                mean, worst, cutoff = check_recipe(
                    features[indexes], targets, folds, c_value, wild_weight
                )
                row[name] = mean
                row[f"{name}_worst"] = worst
                row[f"{name}_cut"] = cutoff
            recovered_mean, recovered_worst, recovered_cut = check_recipe(
                features[recovered_indexes],
                recovered_targets,
                recovered_folds,
                c_value,
                wild_weight,
            )
            row["recovered"] = recovered_mean
            row["recovered_worst"] = recovered_worst
            row["recovered_cut"] = recovered_cut
            row["rank"] = (
                2 * row["top"]
                + row["top_worst"]
                + row["time"]
                + row["time_worst"]
            )
            row["joint_rank"] = row["rank"] + recovered_mean + recovered_worst
            rows.append(row)
            alpha_rows.append(row)
        best = max(alpha_rows, key=lambda row: row["joint_rank"])
        print("alpha", alpha, "best", best, flush=True)

    result = pd.DataFrame(rows).sort_values("joint_rank", ascending=False)
    result.to_csv(RESEARCH / "recovered_final_soup_sweep.csv", index=False)
    print(result.head(30).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
