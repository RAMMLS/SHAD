from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from sweep_v4_heads import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720


def new_head(kind, strength, wild_weight):
    weights = {0: 1.0, 1: wild_weight}
    if kind == "svm":
        return LinearSVC(
            C=strength,
            class_weight=weights,
            dual="auto",
            max_iter=30000,
            random_state=SEED,
        )
    return LogisticRegression(
        C=strength,
        class_weight=weights,
        solver="liblinear",
        max_iter=10000,
        random_state=SEED,
    )


def make_oof(source, labels, splits, kind, strength, wild_weight, scaled):
    scores = np.zeros(len(labels))
    for train, val in splits:
        train_x = source[train]
        val_x = source[val]
        if scaled:
            scaler = StandardScaler().fit(train_x)
            train_x = scaler.transform(train_x)
            val_x = scaler.transform(val_x)
        head = new_head(kind, strength, wild_weight).fit(train_x, labels[train])
        scores[val] = head.decision_function(val_x)
    return scores


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "reviewed_manifest_v4.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    indexes = table["source_index"].to_numpy()
    labels = table["target"].to_numpy()
    logits = bundle["logits"][indexes]
    canine_indexes = np.r_[np.arange(151, 276), np.arange(277, 281)]

    sources = {"canid": logits[:, canine_indexes]}
    splitters = {
        "random": list(
            StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                indexes, labels
            )
        ),
        "top": list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                indexes, labels, table["top"]
            )
        ),
    }

    recipes = []
    for kind, strengths in (
        ("svm", (0.0001, 0.0003, 0.001, 0.003, 0.01)),
        ("logistic", (0.003, 0.01, 0.03)),
    ):
        for strength in strengths:
            for wild_weight in (1.0, 1.25, 1.5):
                for scaled in (False, True):
                    recipes.append((kind, strength, wild_weight, scaled))

    rows = []
    for source_name, source in sources.items():
        for recipe in recipes:
            item = {
                "source": source_name,
                "kind": recipe[0],
                "strength": recipe[1],
                "wild_weight": recipe[2],
                "scaled": recipe[3],
            }
            for split_name, splits in splitters.items():
                scores = make_oof(source, labels, splits, *recipe)
                score, cut = best_cut(labels, scores)
                fold_scores = [
                    f1_score(labels[val], scores[val] > cut, average="macro")
                    for _, val in splits
                ]
                item[split_name + "_f1"] = score
                item[split_name + "_worst"] = min(fold_scores)
                item[split_name + "_cut"] = cut
            rows.append(item)

    result = pd.DataFrame(rows)
    result["robust"] = result[["random_f1", "top_f1"]].min(axis=1)
    result = result.sort_values(
        ["robust", "random_f1", "top_worst"], ascending=False
    )
    print(result.head(50).to_string(index=False))
    result.to_csv(
        TASK_ROOT / "work" / "research" / "v4_logit_head_sweep.csv", index=False
    )


if __name__ == "__main__":
    main()
