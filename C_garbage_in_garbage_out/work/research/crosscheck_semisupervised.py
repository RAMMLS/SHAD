from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from sweep_human_cv import best_f1


TASK_ROOT = Path(__file__).resolve().parents[2]


def main():
    human = pd.read_csv(TASK_ROOT / "work" / "research" / "human_clean_manifest.csv")
    human = human[human["time"].notna()].copy()
    pseudo = pd.read_csv(TASK_ROOT / "work" / "semantic_clean_manifest.csv")
    groups = pd.read_csv(TASK_ROOT / "work" / "research" / "all_copy_groups.csv")
    features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    human_indexes = human["source_index"].to_numpy()
    human_targets = human["target"].to_numpy()
    human_groups = groups.loc[human_indexes, "copy_group"].to_numpy()
    extra = pseudo[~pseudo["source_index"].isin(human_indexes)].copy()
    extra_indexes = extra["source_index"].to_numpy()
    extra_targets = extra["target"].to_numpy()
    extra_groups = groups.loc[extra_indexes, "copy_group"].to_numpy()
    splitter = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260720).split(
            features[human_indexes], human_targets, human_groups
        )
    )

    recipes = []
    for weight in (0.0, 0.1, 0.35, 0.5, 0.75, 1.0):
        for c_value in (0.001, 0.003):
            recipes.append(("svm", c_value, weight))
        for c_value in (0.03, 0.1):
            recipes.append(("logistic", c_value, weight))

    rows = []
    for kind, strength, pseudo_weight in recipes:
        oof = np.zeros(len(human))
        folds = []
        for train, val in splitter:
            val_groups = set(human_groups[val])
            safe_extra = np.array([group not in val_groups for group in extra_groups])
            indexes = human_indexes[train]
            targets = human_targets[train]
            weights = np.ones(len(train))
            if pseudo_weight:
                indexes = np.r_[indexes, extra_indexes[safe_extra]]
                targets = np.r_[targets, extra_targets[safe_extra]]
                weights = np.r_[weights, np.full(safe_extra.sum(), pseudo_weight)]
            if kind == "svm":
                model = LinearSVC(
                    C=strength,
                    class_weight="balanced",
                    dual="auto",
                    max_iter=10000,
                    random_state=20260720,
                )
            else:
                model = LogisticRegression(
                    C=strength,
                    solver="liblinear",
                    max_iter=5000,
                    random_state=20260720,
                )
            model.fit(features[indexes], targets, sample_weight=weights)
            scores = model.decision_function(features[human_indexes[val]])
            oof[val] = scores
            folds.append(best_f1(human_targets[val], scores)[0])
        score, threshold = best_f1(human_targets, oof)
        rows.append((score, np.mean(folds), min(folds), kind, strength, pseudo_weight, threshold))

    rows.sort(reverse=True)
    print("OOF mean worst kind C pseudo_weight threshold")
    for row in rows:
        print(
            f"{row[0]:.5f} {row[1]:.5f} {row[2]:.5f} {row[3]:8s} "
            f"{row[4]:.3g} {row[5]:.2f} {row[6]:+.4f}"
        )


if __name__ == "__main__":
    main()
