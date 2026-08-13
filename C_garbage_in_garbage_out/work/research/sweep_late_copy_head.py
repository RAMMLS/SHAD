from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from build_curated_candidate import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720


def clock_in_seconds(value: str) -> int:
    hour, minute, second = value.rstrip(")").split(", ")[-3:]
    return int(hour) * 3600 + int(minute) * 60 + int(second)


def fit_head(features, targets, c_value, wild_weight):
    return LinearSVC(
        C=c_value,
        class_weight={0: 1.0, 1: wild_weight},
        dual=False,
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)


def main() -> None:
    curated = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    clean_by_index = curated.set_index("source_index")
    pairs = pd.read_csv(RESEARCH / "late_nearest_early.csv")
    pairs["second"] = pairs["time"].map(clock_in_seconds)
    pairs = pairs[
        (pairs["second"] >= 13990)
        & (pairs["second"] <= 13996)
        & (pairs["cosine"] >= 0.90)
    ].copy()
    pairs["target"] = pairs["near_index"].map(clean_by_index["target"])
    pairs["near_split"] = pairs["near_index"].map(clean_by_index["split"])
    pairs = pairs.dropna(subset=["target", "near_split"])

    train = curated[curated["split"] == "train"].copy()
    val = curated[curated["split"] == "val"].copy()
    copy_train = pairs[pairs["near_split"] == "train"].copy()
    copy_val = pairs[pairs["near_split"] == "val"].copy()

    raw = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    train_x = raw[train["source_index"].to_numpy()]
    train_y = train["target"].to_numpy()
    copy_train_x = raw[copy_train["source_index"].to_numpy()]
    copy_train_y = copy_train["target"].astype(int).to_numpy()
    joined_x = np.concatenate([train_x, copy_train_x])
    joined_y = np.concatenate([train_y, copy_train_y])
    groups = np.concatenate(
        [train["source_index"].to_numpy(), copy_train["near_index"].to_numpy()]
    )

    val_x = raw[val["source_index"].to_numpy()]
    val_y = val["target"].to_numpy()
    copy_val_x = raw[copy_val["source_index"].to_numpy()]
    copy_val_y = copy_val["target"].astype(int).to_numpy()

    folds = list(
        StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
            joined_x, joined_y, groups
        )
    )
    rows = []
    for c_value in (0.0003, 0.001, 0.003, 0.01, 0.03):
        for wild_weight in (0.75, 1.0, 1.25, 1.5, 1.75, 2.0):
            oof = np.zeros(len(joined_y), dtype=np.float64)
            for fit_index, check_index in folds:
                head = fit_head(
                    joined_x[fit_index], joined_y[fit_index], c_value, wild_weight
                )
                oof[check_index] = head.decision_function(joined_x[check_index])
            oof_f1, _, cut, _ = best_cut(joined_y, oof)

            head = fit_head(joined_x, joined_y, c_value, wild_weight)
            val_answer = head.decision_function(val_x) > cut
            copy_answer = head.decision_function(copy_val_x) > cut
            rows.append(
                {
                    "c": c_value,
                    "wild_weight": wild_weight,
                    "cut": cut,
                    "oof_f1": oof_f1,
                    "val_f1": f1_score(val_y, val_answer, average="macro"),
                    "copy_val_f1": f1_score(
                        copy_val_y, copy_answer, average="macro"
                    ),
                    "matrix": confusion_matrix(val_y, val_answer).tolist(),
                }
            )

    frame = pd.DataFrame(rows)
    frame["rank"] = frame["oof_f1"] + frame["val_f1"] + frame["copy_val_f1"]
    frame = frame.sort_values("rank", ascending=False)
    frame.to_csv(RESEARCH / "late_copy_head_sweep.csv", index=False)
    print("train rows", len(train), "+", len(copy_train), "copies")
    print("copy val", len(copy_val))
    print(frame.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
