from __future__ import annotations

from datetime import datetime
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

from build_grouped_candidate import checked_labels
from search_backbone_finetune import DogPictures, extract_features


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720

# Здесь только осмысленные стадии старых запусков. Головы у них разные, но при
# сравнении мы везде заново обучаем одну и ту же линейную голову.
CHECKPOINTS = [
    "search_last_lr5e5_epoch2.pt",
    "search_last_epoch_1.pt",
    "search_last_epoch_2.pt",
    "search_last_epoch_3.pt",
    "search_last_epoch_4.pt",
    "metric_epoch_1.pt",
    "metric_epoch_2.pt",
    "metric_epoch_3.pt",
    "robust_first.pt",
    "robust_second.pt",
    "attempt8_weights.pt",
    "clean_baseline_weights.pt",
    "v4_baseline_weights.pt",
    "v4_final_full_weights.pt",
    "consensus_weights.pt",
    "finetuned_weights.pt",
    "metadata_weights.pt",
    "source_baseline_weights.pt",
]


def best_cut(targets: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    order = np.argsort(scores)[::-1]
    truth = targets[order]
    values = scores[order]
    total_domestic = int((targets == 0).sum())
    total_wild = len(targets) - total_domestic
    true_wild = false_wild = 0
    best = (0.0, float(values[0] + 1))

    for place, target in enumerate(truth):
        if target == 1:
            true_wild += 1
        else:
            false_wild += 1
        if place + 1 < len(truth) and values[place + 1] == values[place]:
            continue

        missed_wild = total_wild - true_wild
        true_domestic = total_domestic - false_wild
        wild_f1 = 2 * true_wild / max(2 * true_wild + false_wild + missed_wild, 1)
        domestic_f1 = 2 * true_domestic / max(
            2 * true_domestic + missed_wild + false_wild, 1
        )
        value = (wild_f1 + domestic_f1) / 2
        cut = (
            values[place] - 1
            if place + 1 == len(truth)
            else (values[place] + values[place + 1]) / 2
        )
        if value > best[0]:
            best = value, float(cut)
    return best


def make_folds(targets: np.ndarray, groups: np.ndarray):
    return list(
        StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
            np.zeros(len(targets)), targets, groups
        )
    )


def check_recipe(features, targets, folds, c_value, wild_weight):
    scores = np.zeros(len(targets), dtype=np.float64)
    fold_number = np.zeros(len(targets), dtype=np.int64)

    for number, (fit_index, check_index) in enumerate(folds):
        head = LinearSVC(
            C=c_value,
            class_weight={0: 1.0, 1: wild_weight},
            dual="auto",
            max_iter=20_000,
            random_state=SEED,
        ).fit(features[fit_index], targets[fit_index])
        scores[check_index] = head.decision_function(features[check_index])
        fold_number[check_index] = number

    score, cut = best_cut(targets, scores)
    fold_scores = [
        f1_score(
            targets[fold_number == number],
            scores[fold_number == number] > cut,
            average="macro",
        )
        for number in range(5)
    ]
    return score, min(fold_scores), cut


def time_groups(table: pd.DataFrame, indexes: np.ndarray) -> np.ndarray:
    human = pd.read_csv(RESEARCH / "human_clean_manifest.csv")
    time_by_index = {}
    for row in human.itertuples():
        if isinstance(row.time, str):
            time_by_index[int(row.source_index)] = datetime.strptime(
                row.time, "%H:%M:%S"
            ).time()
    seconds = []
    for index in indexes:
        value = time_by_index.get(int(index))
        if value is None:
            stamp = (
                TASK_ROOT / "noisy_dogs" / table.iloc[index].file_name
            ).stat().st_mtime
            value = datetime.fromtimestamp(stamp).time()
        seconds.append(value.hour * 3600 + value.minute * 60 + value.second)
    return np.asarray(seconds)


def load_features(name, table, indexes, loader, device):
    cache = RESEARCH / f"audit_{Path(name).stem}_features.npy"
    if cache.exists():
        return np.load(cache)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    state = torch.load(RESEARCH / name, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device)
    features = extract_features(model, loader, device)
    np.save(cache, features)
    print("extracted", name, features.shape, flush=True)
    return features


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    indexes, targets = checked_labels()
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    checked = original.iloc[indexes].reset_index(drop=True)
    loader = DataLoader(
        DogPictures(checked, ResNet18_Weights.DEFAULT.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    baseline = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    top = baseline["logits"][indexes].argmax(1)
    by_time = time_groups(original, indexes)
    folds = {"top": make_folds(targets, top), "time": make_folds(targets, by_time)}

    recipes = [
        (c_value, wild_weight)
        for c_value in (0.0003, 0.001, 0.003)
        for wild_weight in (0.75, 1.0, 1.25, 1.5)
    ]
    rows = []
    for name in CHECKPOINTS:
        features = load_features(name, original, indexes, loader, device)
        best_row = None
        for c_value, wild_weight in recipes:
            row = {
                "checkpoint": name,
                "c": c_value,
                "wild_weight": wild_weight,
            }
            for scheme, scheme_folds in folds.items():
                mean, worst, cut = check_recipe(
                    features, targets, scheme_folds, c_value, wild_weight
                )
                row[f"{scheme}_f1"] = mean
                row[f"{scheme}_worst"] = worst
                row[f"{scheme}_cut"] = cut
            row["rank"] = (
                2 * row["top_f1"]
                + row["top_worst"]
                + row["time_f1"]
                + row["time_worst"]
            )
            rows.append(row)
            if best_row is None or row["rank"] > best_row["rank"]:
                best_row = row
        print(
            "checked",
            name,
            "rank",
            f"{best_row['rank']:.6f}",
            "recipe",
            best_row["c"],
            best_row["wild_weight"],
            flush=True,
        )

    result = pd.DataFrame(rows).sort_values("rank", ascending=False)
    result.to_csv(RESEARCH / "saved_backbone_group_cv.csv", index=False)
    print(result.head(30).to_string(index=False), flush=True)

    # Этот срез нужен отдельно: backbone видел curated train во время fine-tune,
    # поэтому только curated val является полностью честной проверкой признаков.
    curated = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    place = {int(index): number for number, index in enumerate(indexes)}
    fit_places = np.array(
        [place[int(index)] for index in curated.loc[curated["split"] == "train", "source_index"]]
    )
    val_places = np.array(
        [place[int(index)] for index in curated.loc[curated["split"] == "val", "source_index"]]
    )
    holdout_rows = []
    for name in CHECKPOINTS:
        features = np.load(RESEARCH / f"audit_{Path(name).stem}_features.npy")
        for c_value, wild_weight in recipes:
            train_targets = targets[fit_places]
            train_top = top[fit_places]
            train_folds = make_folds(train_targets, train_top)
            _, _, cut = check_recipe(
                features[fit_places],
                train_targets,
                train_folds,
                c_value,
                wild_weight,
            )
            head = LinearSVC(
                C=c_value,
                class_weight={0: 1.0, 1: wild_weight},
                dual="auto",
                max_iter=20_000,
                random_state=SEED,
            ).fit(features[fit_places], train_targets)
            answers = head.decision_function(features[val_places]) > cut
            holdout_rows.append(
                {
                    "checkpoint": name,
                    "c": c_value,
                    "wild_weight": wild_weight,
                    "cut": cut,
                    "val_f1": f1_score(targets[val_places], answers, average="macro"),
                    "val_errors": int((targets[val_places] != answers).sum()),
                }
            )
    holdout = pd.DataFrame(holdout_rows).sort_values(
        ["val_f1", "val_errors"], ascending=[False, True]
    )
    holdout.to_csv(RESEARCH / "saved_backbone_true_holdout.csv", index=False)
    print("\ntrue holdout")
    print(holdout.head(30).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
