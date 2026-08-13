from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = TASK_ROOT / "work" / "reviewed_manifest_v4.csv"
FEATURES = TASK_ROOT / "work" / "baseline_semantics.npz"
OUTPUT = TASK_ROOT / "work" / "research" / "v4_head_sweep.csv"
SEED = 20260720


def best_cut(truth: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    order = np.argsort(scores)[::-1]
    truth = truth[order]
    scores = scores[order]
    total_0 = int((truth == 0).sum())
    total_1 = len(truth) - total_0
    tp_1 = 0
    fp_1 = 0
    best = (0.0, float(scores[0] + 1))

    for place, target in enumerate(truth):
        if target == 1:
            tp_1 += 1
        else:
            fp_1 += 1
        if place + 1 < len(truth) and scores[place + 1] == scores[place]:
            continue
        fn_1 = total_1 - tp_1
        tp_0 = total_0 - fp_1
        f1_wild = 2 * tp_1 / max(2 * tp_1 + fp_1 + fn_1, 1)
        f1_domestic = 2 * tp_0 / max(2 * tp_0 + fn_1 + fp_1, 1)
        macro = (f1_domestic + f1_wild) / 2
        next_score = scores[place + 1] if place + 1 < len(scores) else scores[-1] - 1
        cut = float((scores[place] + next_score) / 2)
        if macro > best[0]:
            best = macro, cut
    return best


def build_head(kind: str, strength: float, wild_weight: float):
    weights = {0: 1.0, 1: wild_weight}
    if kind == "svm":
        return LinearSVC(
            C=strength,
            class_weight=weights,
            dual="auto",
            max_iter=20000,
            random_state=SEED,
        )
    return LogisticRegression(
        C=strength,
        class_weight=weights,
        solver="liblinear",
        max_iter=10000,
        random_state=SEED,
    )


def make_oof(features, targets, indexes, splits, recipe):
    scores = np.zeros(len(targets))
    for train, val in splits:
        head = build_head(*recipe)
        head.fit(features[indexes[train]], targets[train])
        scores[val] = head.decision_function(features[indexes[val]])
    return scores


def main() -> None:
    table = pd.read_csv(MANIFEST)
    features = np.load(FEATURES)["raw_features"]
    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    top_groups = table["top"].to_numpy()

    random_splits = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
            indexes, targets
        )
    )
    top_splits = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
            indexes, targets, top_groups
        )
    )
    hard = table["time"].to_numpy() == "03:41:36"

    recipes = []
    for strength in (0.0003, 0.001, 0.003, 0.01, 0.03):
        for wild_weight in (1.0, 1.25, 1.5, 1.75, 2.0):
            recipes.append(("svm", strength, wild_weight))
    for strength in (0.003, 0.01, 0.03, 0.1):
        for wild_weight in (1.0, 1.25, 1.5, 1.75, 2.0):
            recipes.append(("logistic", strength, wild_weight))

    rows = []
    for recipe in recipes:
        random_oof = make_oof(features, targets, indexes, random_splits, recipe)
        random_f1, cut = best_cut(targets, random_oof)
        random_zero = f1_score(targets, random_oof > 0, average="macro")

        top_oof = make_oof(features, targets, indexes, top_splits, recipe)
        top_f1, top_cut = best_cut(targets, top_oof)

        head = build_head(*recipe)
        head.fit(features[indexes[~hard]], targets[~hard])
        hard_scores = head.decision_function(features[indexes[hard]])
        hard_f1 = f1_score(targets[hard], hard_scores > cut, average="macro")
        hard_recall = ((hard_scores > cut) & (targets[hard] == 1)).sum() / max(
            (targets[hard] == 1).sum(), 1
        )

        rows.append(
            {
                "kind": recipe[0],
                "strength": recipe[1],
                "wild_weight": recipe[2],
                "random_f1": random_f1,
                "random_zero": random_zero,
                "cut": cut,
                "top_group_f1": top_f1,
                "top_cut": top_cut,
                "hard_f1": hard_f1,
                "hard_wild_recall": hard_recall,
            }
        )

    result = pd.DataFrame(rows)
    result["robust"] = result[["random_f1", "top_group_f1", "hard_f1"]].min(axis=1)
    result = result.sort_values(
        ["robust", "random_f1", "top_group_f1"], ascending=False
    )
    result.to_csv(OUTPUT, index=False)
    print(result.head(30).to_string(index=False))
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
