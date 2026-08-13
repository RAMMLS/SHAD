from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from build_curated_candidate import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720


def fit_head(features, targets, c_value, wild_weight):
    return LinearSVC(
        C=c_value,
        class_weight={0: 1.0, 1: wild_weight},
        dual=False,
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)


def training_rows(center, augmented, targets, indexes, view_count, include_center):
    pieces = [augmented[view, indexes] for view in range(view_count)]
    if include_center:
        pieces.insert(0, center[indexes])
    x = np.concatenate(pieces)
    y = np.tile(targets[indexes], len(pieces))
    return x, y


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    all_center = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    center = all_center[table["source_index"].to_numpy()]
    augmented = np.load(TASK_ROOT / "work" / "research" / "augmented_features.npz")["features"]
    targets = table["target"].to_numpy()
    is_train = table["split"].to_numpy() == "train"
    train_index = np.flatnonzero(is_train)
    val_index = np.flatnonzero(~is_train)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train_index, targets[train_index]))

    rows = []
    for view_count in (1, 2, 4):
        for include_center in (False, True):
            for c_value in (0.0003, 0.001, 0.003, 0.01):
                for wild_weight in (1.0, 1.5, 2.0, 2.5):
                    oof = np.zeros(len(train_index), dtype=np.float64)
                    for fit_place, check_place in folds:
                        fit_index = train_index[fit_place]
                        check_index = train_index[check_place]
                        x_fit, y_fit = training_rows(
                            center, augmented, targets, fit_index, view_count, include_center
                        )
                        head = fit_head(x_fit, y_fit, c_value, wild_weight)
                        oof[check_place] = head.decision_function(center[check_index])
                    oof_f1, _, cut, _ = best_cut(targets[train_index], oof)

                    x_train, y_train = training_rows(
                        center, augmented, targets, train_index, view_count, include_center
                    )
                    head = fit_head(x_train, y_train, c_value, wild_weight)
                    val_answer = head.decision_function(center[val_index]) > cut
                    val_f1 = f1_score(targets[val_index], val_answer, average="macro")
                    matrix = confusion_matrix(targets[val_index], val_answer).tolist()
                    rows.append(
                        {
                            "views": view_count,
                            "center": include_center,
                            "c": c_value,
                            "wild_weight": wild_weight,
                            "oof_f1": oof_f1,
                            "cut": cut,
                            "val_f1": val_f1,
                            "matrix": matrix,
                        }
                    )

    frame = pd.DataFrame(rows)
    frame["rank"] = frame["val_f1"] + frame["oof_f1"]
    frame = frame.sort_values(["rank", "val_f1"], ascending=False)
    output = TASK_ROOT / "work" / "research" / "augmented_head_sweep.csv"
    frame.to_csv(output, index=False)
    print(frame.head(80).to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
