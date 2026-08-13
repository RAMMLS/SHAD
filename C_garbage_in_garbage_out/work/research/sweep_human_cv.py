from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]


def best_f1(truth, scores):
    order = np.argsort(scores)[::-1]
    sorted_truth = truth[order]
    sorted_scores = scores[order]
    total_0 = int((truth == 0).sum())
    total_1 = len(truth) - total_0
    tp_1 = 0
    fp_1 = 0
    best = (0.0, float(sorted_scores[0] + 1))

    # Идём по возможным границам один раз, одинаковые score не разделяем.
    for place, target in enumerate(sorted_truth):
        if target == 1:
            tp_1 += 1
        else:
            fp_1 += 1
        if place + 1 < len(truth) and sorted_scores[place + 1] == sorted_scores[place]:
            continue
        fn_1 = total_1 - tp_1
        tp_0 = total_0 - fp_1
        f1_1 = 2 * tp_1 / max(2 * tp_1 + fp_1 + fn_1, 1)
        f1_0 = 2 * tp_0 / max(2 * tp_0 + fn_1 + fp_1, 1)
        score = (f1_0 + f1_1) / 2
        if place + 1 == len(truth):
            threshold = float(sorted_scores[-1] - 1)
        else:
            threshold = float((sorted_scores[place] + sorted_scores[place + 1]) / 2)
        if score > best[0]:
            best = score, threshold
    return best


def make_model(kind, strength, wild_weight):
    weights = {0: 1.0, 1: wild_weight}
    if kind == "svm":
        return LinearSVC(
            C=strength, class_weight=weights, dual="auto", max_iter=10000, random_state=20260720
        )
    if kind == "logistic":
        return LogisticRegression(
            C=strength, class_weight=weights, solver="liblinear", max_iter=5000, random_state=20260720
        )
    if kind == "ridge":
        return RidgeClassifier(alpha=strength, class_weight=weights)
    if kind == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=strength)
    raise ValueError(kind)


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "research" / "human_clean_manifest.csv")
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

    recipes = []
    for scaled in (False, True):
        for c_value in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
            for wild_weight in (1.0, 1.5, 2.0, 2.5):
                recipes.append(("svm", c_value, wild_weight, scaled))
        for c_value in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
            for wild_weight in (1.0, 1.5, 2.0, 2.5):
                recipes.append(("logistic", c_value, wild_weight, scaled))
        for alpha in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
            for wild_weight in (1.0, 1.5, 2.0, 2.5):
                recipes.append(("ridge", alpha, wild_weight, scaled))
    for shrinkage in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9):
        recipes.append(("lda", shrinkage, 1.0, False))

    rows = []
    for kind, strength, wild_weight, scaled in recipes:
        oof = np.zeros(len(table))
        fold_scores = []
        for train, val in splitter:
            train_x = features[indexes[train]]
            val_x = features[indexes[val]]
            if scaled:
                scaler = StandardScaler().fit(train_x)
                train_x = scaler.transform(train_x)
                val_x = scaler.transform(val_x)
            model = make_model(kind, strength, wild_weight)
            model.fit(train_x, targets[train])
            scores = model.decision_function(val_x)
            oof[val] = scores
            fold_scores.append(best_f1(targets[val], scores)[0])
        score, threshold = best_f1(targets, oof)
        rows.append(
            (
                score,
                np.mean(fold_scores),
                min(fold_scores),
                kind,
                strength,
                wild_weight,
                scaled,
                threshold,
            )
        )

    rows.sort(reverse=True)
    print("OOF mean_fold worst_fold kind strength wild_weight scaled threshold")
    for row in rows[:40]:
        print(
            f"{row[0]:.5f} {row[1]:.5f} {row[2]:.5f} {row[3]:8s} "
            f"{row[4]:.5g} {row[5]:.1f} {str(row[6]):5s} {row[7]:+.4f}"
        )


if __name__ == "__main__":
    main()
