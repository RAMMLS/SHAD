from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]


def best_result(truth, scores):
    best = None
    for threshold in np.linspace(-1.0, 1.0, 801):
        answer = scores > threshold
        score = f1_score(truth, answer, average="macro")
        row = (score, -abs(threshold), threshold, confusion_matrix(truth, answer))
        if best is None or row[:2] > best[:2]:
            best = row
    return best[0], best[2], best[3]


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "research" / "human_clean_manifest.csv")
    groups = pd.read_csv(TASK_ROOT / "work" / "research" / "all_copy_groups.csv")
    features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    copy_groups = groups.loc[indexes, "copy_group"].to_numpy()
    oof_scores = np.zeros(len(table))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260720)

    for fold, (train, val) in enumerate(splitter.split(features[indexes], targets, copy_groups), 1):
        model = LinearSVC(
            C=0.001,
            class_weight="balanced",
            dual="auto",
            max_iter=10000,
            random_state=20260720,
        ).fit(features[indexes[train]], targets[train])
        scores = model.decision_function(features[indexes[val]])
        oof_scores[val] = scores
        result = best_result(targets[val], scores)
        zero_f1 = f1_score(targets[val], scores > 0, average="macro")
        print(
            f"fold {fold}: zero={zero_f1:.5f}, best={result[0]:.5f}, "
            f"threshold={result[1]:+.3f}, matrix={result[2].tolist()}"
        )

    result = best_result(targets, oof_scores)
    print(
        f"OOF: F1={result[0]:.5f}, threshold={result[1]:+.3f}, "
        f"matrix={result[2].tolist()}"
    )
    for threshold in np.arange(0.0, 0.51, 0.05):
        score = f1_score(targets, oof_scores > threshold, average="macro")
        print(f"threshold {threshold:+.2f}: F1={score:.5f}")


if __name__ == "__main__":
    main()
