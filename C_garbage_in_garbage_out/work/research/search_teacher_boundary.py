from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC

from build_distilled_candidate import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720
WILD = np.r_[np.arange(269, 276), np.arange(277, 281)]


def check_direction(targets, scores, folds):
    answers = np.zeros(len(targets), dtype=int)
    parts = []
    for fit, check in folds:
        _, cut = best_cut(targets[fit], scores[fit])
        answers[check] = scores[check] > cut
        parts.append(f1_score(targets[check], answers[check], average="macro"))
    return f1_score(targets, answers, average="macro"), min(parts)


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    source = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    raw = bundle["raw_features"]
    logits = bundle["logits"]
    domestic = torch.logsumexp(torch.from_numpy(logits[:, 151:269]), dim=1).numpy()
    wild = torch.logsumexp(torch.from_numpy(logits[:, WILD]), dim=1).numpy()
    teacher = wild - domestic

    fit_index = source["source_index"].to_numpy()
    indexes = table["source_index"].to_numpy()
    y = table["target"].to_numpy()
    top = logits[indexes].argmax(1)
    second = table["source_second"].to_numpy()
    folds = {
        "random": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(indexes, y)),
        "top": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(indexes, y, top)),
        "second": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(indexes, y, second)),
    }

    rows = []
    for teacher_cut in (-1.0, -0.5, -0.2341, 0.0, 0.5):
        pseudo = (teacher[fit_index] > teacher_cut).astype(int)
        for kind in ("svm", "logistic", "ridge"):
            strengths = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03) if kind != "ridge" else (10, 30, 100, 300, 1000)
            for strength in strengths:
                for wild_weight in (0.5, 1.0, 2.0):
                    weights = {0: 1.0, 1: wild_weight}
                    if kind == "svm":
                        head = LinearSVC(C=strength, class_weight=weights, dual=False, max_iter=20_000, random_state=SEED)
                    elif kind == "logistic":
                        head = LogisticRegression(C=strength, class_weight=weights, solver="liblinear", max_iter=20_000, random_state=SEED)
                    else:
                        head = RidgeClassifier(alpha=strength, class_weight=weights)
                    head.fit(raw[fit_index], pseudo)
                    scores = head.decision_function(raw[indexes])
                    row = {"teacher_cut": teacher_cut, "kind": kind, "strength": strength, "wild_weight": wild_weight}
                    for name, split in folds.items():
                        row[f"{name}_f1"], row[f"{name}_worst"] = check_direction(y, scores, split)
                    rows.append(row)

    frame = pd.DataFrame(rows)
    frame["rank"] = 2 * frame["top_f1"] + frame["top_worst"] + frame["second_f1"] + frame["second_worst"] + frame["random_f1"]
    frame = frame.sort_values("rank", ascending=False)
    output = TASK_ROOT / "work" / "research" / "teacher_boundary_sweep.csv"
    frame.to_csv(output, index=False)
    print(frame.head(60).to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
