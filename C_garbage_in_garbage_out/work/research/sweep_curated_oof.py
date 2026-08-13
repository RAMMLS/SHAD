from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = TASK_ROOT / "work" / "curated_manifest.csv"
FEATURES = TASK_ROOT / "work" / "baseline_semantics.npz"
OUTPUT = TASK_ROOT / "work" / "research" / "curated_oof_sweep.csv"
SEED = 20260720


def best_cut(targets, scores):
    order = np.argsort(scores)
    sorted_scores = scores[order]
    cuts = (sorted_scores[:-1] + sorted_scores[1:]) / 2
    best = None
    for cut in cuts:
        answers = scores > cut
        score = f1_score(targets, answers, average="macro")
        item = (score, -abs(cut), cut)
        if best is None or item[:2] > best[:2]:
            best = item
    return best[0], best[2]


def main() -> None:
    table = pd.read_csv(MANIFEST)
    raw = np.load(FEATURES)["raw_features"]
    train = table[table["split"] == "train"].reset_index(drop=True)
    val = table[table["split"] == "val"]
    x = raw[train["source_index"]]
    y = train["target"].to_numpy()
    x_val = raw[val["source_index"]]
    y_val = val["target"].to_numpy()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = []
    for c in [0.0003, 0.001, 0.003, 0.01, 0.03]:
        for wild_weight in [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]:
            oof = np.zeros(len(train), dtype=np.float64)
            for fit_index, check_index in folds.split(x, y):
                model = LinearSVC(
                    C=c,
                    class_weight={0: 1.0, 1: wild_weight},
                    dual="auto",
                    max_iter=20_000,
                    random_state=SEED,
                ).fit(x[fit_index], y[fit_index])
                oof[check_index] = model.decision_function(x[check_index])

            oof_f1, cut = best_cut(y, oof)
            final = LinearSVC(
                C=c,
                class_weight={0: 1.0, 1: wild_weight},
                dual="auto",
                max_iter=20_000,
                random_state=SEED,
            ).fit(x, y)
            val_answers = final.decision_function(x_val) > cut
            rows.append(
                {
                    "c": c,
                    "wild_weight": wild_weight,
                    "cut": cut,
                    "oof_f1": oof_f1,
                    "val_f1": f1_score(y_val, val_answers, average="macro"),
                    "matrix": confusion_matrix(y_val, val_answers).tolist(),
                }
            )

    result = pd.DataFrame(rows).sort_values(["val_f1", "oof_f1"], ascending=False)
    result.to_csv(OUTPUT, index=False)
    print(result.to_string(index=False))
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
