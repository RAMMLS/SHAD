from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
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
    human = pd.read_csv(TASK_ROOT / "work" / "research" / "human_clean_manifest.csv")
    # Копии помечены без времени; для честной проверки берём только исходное ядро.
    human = human[human["time"].notna()].copy()
    pseudo = pd.read_csv(TASK_ROOT / "work" / "semantic_clean_manifest.csv")
    features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    human_indexes = set(human["source_index"])
    extra = pseudo[~pseudo["source_index"].isin(human_indexes)].copy()
    train_human = human[human["split"] == "train"]
    val = human[human["split"] == "val"]
    train_extra = extra[extra["split"] == "train"]

    print("human train/val", len(train_human), len(val), "extra pseudo", len(train_extra))
    rows = []
    for pseudo_weight in (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
        if pseudo_weight == 0:
            indexes = train_human["source_index"].to_numpy()
            targets = train_human["target"].to_numpy()
            sample_weight = np.ones(len(indexes))
        else:
            indexes = np.r_[
                train_human["source_index"].to_numpy(),
                train_extra["source_index"].to_numpy(),
            ]
            targets = np.r_[
                train_human["target"].to_numpy(),
                train_extra["target"].to_numpy(),
            ]
            sample_weight = np.r_[
                np.ones(len(train_human)),
                np.full(len(train_extra), pseudo_weight),
            ]

        for kind in ("logistic", "svm"):
            strengths = (0.003, 0.01, 0.03, 0.1) if kind == "logistic" else (0.0003, 0.001, 0.003)
            for strength in strengths:
                if kind == "logistic":
                    model = LogisticRegression(
                        C=strength,
                        class_weight=None,
                        solver="liblinear",
                        max_iter=5000,
                        random_state=20260720,
                    )
                else:
                    model = LinearSVC(
                        C=strength,
                        class_weight="balanced",
                        dual="auto",
                        max_iter=10000,
                        random_state=20260720,
                    )
                model.fit(features[indexes], targets, sample_weight=sample_weight)
                scores = model.decision_function(features[val["source_index"]])
                result = best_result(val["target"].to_numpy(), scores)
                rows.append((result[0], kind, strength, pseudo_weight, result[1], result[2]))

    rows.sort(reverse=True)
    print("F1 kind strength pseudo_weight threshold matrix")
    for row in rows[:35]:
        print(
            f"{row[0]:.5f} {row[1]:8s} {row[2]:.4g} {row[3]:.2f} "
            f"{row[4]:+.3f} {row[5].tolist()}"
        )


if __name__ == "__main__":
    main()
