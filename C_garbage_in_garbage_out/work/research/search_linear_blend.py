from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from sweep_human_cv import best_f1


TASK_ROOT = Path(__file__).resolve().parents[2]


RECIPES = {
    "log03w1": ("logistic", 0.03, 1.0),
    "log03w2": ("logistic", 0.03, 2.0),
    "log10w1": ("logistic", 0.10, 1.0),
    "log10w2": ("logistic", 0.10, 2.0),
    "svm1w1": ("svm", 0.001, 1.0),
    "svm3w1": ("svm", 0.003, 1.0),
    "svm3w2": ("svm", 0.003, 2.0),
}


def make_model(recipe):
    kind, strength, wild_weight = recipe
    if kind == "logistic":
        return LogisticRegression(
            C=strength,
            class_weight={0: 1.0, 1: wild_weight},
            solver="liblinear",
            max_iter=5000,
            random_state=20260720,
        )
    return LinearSVC(
        C=strength,
        class_weight={0: 1.0, 1: wild_weight},
        dual="auto",
        max_iter=10000,
        random_state=20260720,
    )


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "research" / "human_clean_manifest.csv")
    table = table[table["time"].notna()].copy().reset_index(drop=True)
    groups = pd.read_csv(TASK_ROOT / "work" / "research" / "all_copy_groups.csv")
    features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    copy_groups = groups.loc[indexes, "copy_group"].to_numpy()
    splitter = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260720).split(
            features[indexes], targets, copy_groups
        )
    )
    fold_number = np.zeros(len(table), dtype=int)
    scores = {}

    for name, recipe in RECIPES.items():
        oof = np.zeros(len(table))
        for fold, (train, val) in enumerate(splitter):
            model = make_model(recipe).fit(features[indexes[train]], targets[train])
            oof[val] = model.decision_function(features[indexes[val]])
            fold_number[val] = fold
        # Масштаб нужен, чтобы один тип головы не задавил другой числом логитов.
        scale = np.std(oof)
        scores[name] = oof / scale
        print(name, "scale", scale, "single", best_f1(targets, scores[name]))

    rows = []
    names = list(RECIPES)
    for left_place, left in enumerate(names):
        for right in names[left_place + 1 :]:
            for alpha in np.linspace(0, 1, 81):
                mixed = alpha * scores[left] + (1 - alpha) * scores[right]
                overall, threshold = best_f1(targets, mixed)
                folds = [
                    f1_score(targets[fold_number == fold], mixed[fold_number == fold] > threshold, average="macro")
                    for fold in range(5)
                ]
                rows.append((overall, min(folds), np.mean(folds), left, right, alpha, threshold, folds))

    rows.sort(reverse=True)
    print("overall worst mean left right alpha threshold folds")
    for row in rows[:40]:
        print(
            f"{row[0]:.5f} {row[1]:.5f} {row[2]:.5f} {row[3]:8s} {row[4]:8s} "
            f"{row[5]:.3f} {row[6]:+.4f} {[round(value, 5) for value in row[7]]}"
        )


if __name__ == "__main__":
    main()
