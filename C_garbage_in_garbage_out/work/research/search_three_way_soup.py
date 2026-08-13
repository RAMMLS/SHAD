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


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"


def mix(left, right, right_share):
    result = {}
    for name, value in left.items():
        if name.startswith("fc."):
            result[name] = value.clone()
        elif value.is_floating_point():
            result[name] = value * (1 - right_share) + right[name] * right_share
        else:
            result[name] = value.clone()
    return result


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    indexes, targets = checked_labels()
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    table = original.iloc[indexes].reset_index(drop=True)
    loader = DataLoader(
        DogPictures(table, ResNet18_Weights.DEFAULT.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    folds = {
        "top": make_folds(targets, bundle["logits"][indexes].argmax(1)),
        "time": make_folds(targets, time_groups(original, indexes)),
    }
    recipes = [
        (c_value, wild_weight)
        for c_value in (0.0003, 0.001, 0.003, 0.01)
        for wild_weight in (0.75, 1.0, 1.25, 1.5)
    ]

    grouped = torch.load(
        RESEARCH / "grouped_final_soup_0.50.pt",
        map_location="cpu",
        weights_only=True,
    )
    breed_stage = torch.load(
        RESEARCH / "search_last_epoch_3.pt",
        map_location="cpu",
        weights_only=True,
    )
    rows = []
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        state = mix(grouped, breed_stage, share)
        state_path = RESEARCH / f"three_way_soup_{share:.2f}.pt"
        feature_path = RESEARCH / f"three_way_soup_{share:.2f}_features.npy"
        torch.save(state, state_path)
        if share == 0:
            features = np.load(RESEARCH / "grouped_final_soup_0.50_features.npy")
            np.save(feature_path, features)
        elif share == 1:
            features = np.load(RESEARCH / "audit_search_last_epoch_3_features.npy")
            np.save(feature_path, features)
        else:
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, 2)
            model.load_state_dict(state, strict=True)
            model.to(device)
            features = extract_features(model, loader, device)
            np.save(feature_path, features)

        for c_value, wild_weight in recipes:
            row = {"breed_share": share, "c": c_value, "wild_weight": wild_weight}
            for name, scheme in folds.items():
                mean, worst, cut = check_recipe(
                    features, targets, scheme, c_value, wild_weight
                )
                row[name] = mean
                row[f"{name}_worst"] = worst
                row[f"{name}_cut"] = cut
            row["rank"] = (
                2 * row["top"]
                + row["top_worst"]
                + row["time"]
                + row["time_worst"]
            )
            rows.append(row)
        best = max(
            (row for row in rows if row["breed_share"] == share),
            key=lambda row: row["rank"],
        )
        print("breed share", share, "best", best, flush=True)

    result = pd.DataFrame(rows).sort_values("rank", ascending=False)
    result.to_csv(RESEARCH / "three_way_soup_sweep.csv", index=False)
    print(result.head(25).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
