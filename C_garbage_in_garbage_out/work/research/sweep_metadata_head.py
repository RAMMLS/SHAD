from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"


def metadata_labels(table, teacher):
    times = [
        datetime.fromtimestamp((DATA_ROOT / name).stat().st_mtime).strftime("%H:%M:%S")
        for name in table["file_name"]
    ]
    times = pd.Series(times, index=table.index)
    base = times < "03:43:00"
    rates = pd.Series(teacher[base], index=table.index[base]).groupby(times[base]).mean()
    group_rate = times.map(rates)
    useful = base & ((group_rate <= 0.10) | (group_rate >= 0.80))
    targets = (group_rate >= 0.80).astype(int).to_numpy()
    return useful.to_numpy(), targets


def main():
    table = pd.read_csv(DATA_ROOT / "manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    features = bundle["raw_features"]
    probabilities = np.exp(bundle["logits"] - bundle["logits"].max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    teacher = (wild > domestic).astype(int)
    useful, targets = metadata_labels(table, teacher)
    is_train = table["split"].to_numpy() == "train"
    train = useful & is_train
    val = useful & ~is_train

    rows = []
    for c_value in (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3):
        for wild_weight in (0.75, 1.0, 1.25, 1.5, 1.75, 2.0):
            models = [
                (
                    "svm",
                    LinearSVC(
                        C=c_value,
                        class_weight={0: 1.0, 1: wild_weight},
                        dual="auto",
                        max_iter=10000,
                        random_state=20260720,
                    ),
                ),
                (
                    "logistic",
                    LogisticRegression(
                        C=c_value,
                        class_weight={0: 1.0, 1: wild_weight},
                        solver="liblinear",
                        max_iter=5000,
                        random_state=20260720,
                    ),
                ),
            ]
            for name, model in models:
                model.fit(features[train], targets[train])
                scores = model.decision_function(features)
                for threshold in np.linspace(-1.5, 1.5, 301):
                    answer = scores > threshold
                    score = f1_score(targets[val], answer[val], average="macro")
                    rows.append((score, name, c_value, wild_weight, threshold))

    # LDA — ещё одна простая граница без подбора регуляризации SVM.
    for shrinkage in (None, "auto", 0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        solver = "svd" if shrinkage is None else "lsqr"
        model = LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage)
        model.fit(features[train], targets[train])
        scores = model.decision_function(features)
        for threshold in np.linspace(-3, 3, 301):
            answer = scores > threshold
            score = f1_score(targets[val], answer[val], average="macro")
            shrinkage_number = -1.0 if shrinkage == "auto" else float(shrinkage or 0)
            rows.append((score, "lda", shrinkage_number, 0.0, threshold))

    rows.sort(reverse=True)
    print("metadata train/val:", int(train.sum()), int(val.sum()))
    print("F1 model C/shrinkage wild_weight threshold")
    seen = set()
    shown = 0
    for row in rows:
        # Не печатаем сотню соседних порогов одной модели.
        key = row[1:4]
        if key in seen:
            continue
        seen.add(key)
        print(f"{row[0]:.5f} {row[1]:8s} {row[2]:.5g} {row[3]:.2f} {row[4]:+.3f}")
        shown += 1
        if shown == 30:
            break


if __name__ == "__main__":
    main()
