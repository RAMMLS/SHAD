from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC

from build_distilled_candidate import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720
WILD = np.r_[np.arange(269, 276), np.arange(277, 281)]


def semantic_score(logits):
    domestic = torch.logsumexp(torch.from_numpy(logits[:, 151:269]), dim=1).numpy()
    wild = torch.logsumexp(torch.from_numpy(logits[:, WILD]), dim=1).numpy()
    return wild - domestic


def honest_score(targets, scores, folds):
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
    center_bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    tta_bundle = np.load(TASK_ROOT / "work" / "tta_semantics.npz")
    raw = center_bundle["raw_features"]
    center = semantic_score(center_bundle["logits"])
    tta = semantic_score(tta_bundle["logits"])

    indexes = table["source_index"].to_numpy()
    source_index = source["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    top = center_bundle["logits"][indexes].argmax(1)
    second = table["source_second"].to_numpy()
    folds = {
        "random": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(indexes, targets)),
        "top": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(indexes, targets, top)),
        "second": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(indexes, targets, second)),
    }

    teachers = {
        "center": center,
        "tta": tta,
        "mean": (center / center[indexes].std() + tta / tta[indexes].std()) / 2,
        "lower": np.minimum(center / center[indexes].std(), tta / tta[indexes].std()),
        "upper": np.maximum(center / center[indexes].std(), tta / tta[indexes].std()),
    }
    rows = []
    for teacher_name, teacher in teachers.items():
        teacher_f1, teacher_cut = best_cut(targets, teacher[indexes])
        pseudo = (teacher[source_index] > teacher_cut).astype(int)
        for c_value in (0.003, 0.006, 0.01, 0.02, 0.03):
            for wild_weight in (0.25, 0.5, 0.75, 1.0):
                head = LinearSVC(
                    C=c_value,
                    class_weight={0: 1.0, 1: wild_weight},
                    dual=False,
                    max_iter=20_000,
                    random_state=SEED,
                ).fit(raw[source_index], pseudo)
                scores = head.decision_function(raw[indexes])
                row = {
                    "teacher": teacher_name,
                    "teacher_f1": teacher_f1,
                    "teacher_cut": teacher_cut,
                    "c": c_value,
                    "wild_weight": wild_weight,
                }
                for name, split in folds.items():
                    row[f"{name}_f1"], row[f"{name}_worst"] = honest_score(targets, scores, split)
                rows.append(row)

    frame = pd.DataFrame(rows)
    frame["rank"] = 2 * frame["top_f1"] + frame["top_worst"] + frame["second_f1"] + frame["second_worst"] + frame["random_f1"]
    frame = frame.sort_values("rank", ascending=False)
    output = TASK_ROOT / "work" / "research" / "multiview_teacher_sweep.csv"
    frame.to_csv(output, index=False)
    print(frame.head(60).to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
