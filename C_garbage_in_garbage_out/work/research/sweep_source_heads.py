from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
FEATURES = TASK_ROOT / "work" / "baseline_semantics.npz"
SEED = 20260720


def best_cut(targets, scores):
    candidates = np.unique(scores)
    candidates = (candidates[:-1] + candidates[1:]) / 2
    candidates = np.r_[scores.min() - 1, candidates, scores.max() + 1]
    best = None
    for cut in candidates:
        answers = scores > cut
        score = f1_score(targets, answers, average="macro")
        item = (score, -abs(cut), cut, answers)
        if best is None or item[:2] > best[:2]:
            best = item
    return best[0], best[2], best[3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="source_manifest.csv")
    parser.add_argument("--output", default="source_head_sweep.csv")
    args = parser.parse_args()
    manifest = TASK_ROOT / "work" / args.manifest
    output = TASK_ROOT / "work" / "research" / args.output

    table = pd.read_csv(manifest)
    raw = np.load(FEATURES)["raw_features"]
    train = table[table["split"] == "train"]
    val = table[table["split"] == "val"]
    x_train = raw[train["source_index"]]
    y_train = train["target"].to_numpy()
    x_val = raw[val["source_index"]]
    y_val = val["target"].to_numpy()

    rows = []
    for c in [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]:
        for wild_weight in [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
            model = LinearSVC(
                C=c,
                class_weight={0: 1.0, 1: wild_weight},
                dual="auto",
                max_iter=20_000,
                random_state=SEED,
            ).fit(x_train, y_train)
            train_scores = model.decision_function(x_train)
            train_f1, cut, _ = best_cut(y_train, train_scores)
            val_scores = model.decision_function(x_val)
            val_answers = val_scores > cut
            rows.append(
                {
                    "kind": "svm",
                    "c": c,
                    "wild_weight": wild_weight,
                    "cut": cut,
                    "train_f1": train_f1,
                    "val_f1": f1_score(y_val, val_answers, average="macro"),
                    "matrix": confusion_matrix(y_val, val_answers).tolist(),
                }
            )

    for c in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
        for wild_weight in [1.0, 1.5, 2.0, 2.5, 3.0]:
            model = LogisticRegression(
                C=c,
                class_weight={0: 1.0, 1: wild_weight},
                max_iter=20_000,
                random_state=SEED,
            ).fit(x_train, y_train)
            train_scores = model.decision_function(x_train)
            train_f1, cut, _ = best_cut(y_train, train_scores)
            val_scores = model.decision_function(x_val)
            val_answers = val_scores > cut
            rows.append(
                {
                    "kind": "logistic",
                    "c": c,
                    "wild_weight": wild_weight,
                    "cut": cut,
                    "train_f1": train_f1,
                    "val_f1": f1_score(y_val, val_answers, average="macro"),
                    "matrix": confusion_matrix(y_val, val_answers).tolist(),
                }
            )

    result = pd.DataFrame(rows).sort_values(["val_f1", "train_f1"], ascending=False)
    result.to_csv(output, index=False)
    print(result.head(30).to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
