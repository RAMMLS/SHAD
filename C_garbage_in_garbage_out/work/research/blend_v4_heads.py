from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC
from torchvision import models
from torchvision.models import ResNet18_Weights

from sweep_v4_heads import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720


def raw_head():
    return LinearSVC(
        C=0.001,
        class_weight={0: 1.0, 1: 1.25},
        dual="auto",
        max_iter=30000,
        random_state=SEED,
    )


def logit_head():
    return LinearSVC(
        C=0.001,
        class_weight={0: 1.0, 1: 1.0},
        dual="auto",
        max_iter=30000,
        random_state=SEED,
    )


def make_oof(raw, logits, labels, splits):
    raw_scores = np.zeros(len(labels))
    logit_scores = np.zeros(len(labels))
    for train, val in splits:
        first = raw_head().fit(raw[train], labels[train])
        second = logit_head().fit(logits[train], labels[train])
        raw_scores[val] = first.decision_function(raw[val])
        logit_scores[val] = second.decision_function(logits[val])
    return raw_scores / raw_scores.std(), logit_scores / logit_scores.std()


def proto_scores(raw):
    original = models.resnet18(weights=ResNet18_Weights.DEFAULT).fc
    weight = original.weight.detach().cpu().numpy()
    indexes = np.r_[np.arange(151, 269), np.arange(269, 276), np.arange(277, 281)]
    labels = np.r_[np.zeros(118, dtype=int), np.ones(11, dtype=int)]
    head = LogisticRegression(
        C=0.03,
        solver="liblinear",
        max_iter=10000,
        random_state=SEED,
    ).fit(weight[indexes], labels)
    scores = head.decision_function(raw)
    return scores / scores.std()


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "reviewed_manifest_v4.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    indexes = table["source_index"].to_numpy()
    labels = table["target"].to_numpy()
    raw = bundle["raw_features"][indexes]
    canid = np.r_[np.arange(151, 276), np.arange(277, 281)]
    logits = bundle["logits"][indexes][:, canid]
    proto = proto_scores(raw)

    splitters = {
        "random": list(
            StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                raw, labels
            )
        ),
        "top": list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                raw, labels, table["top"]
            )
        ),
    }
    all_rows = []
    for split_name, splits in splitters.items():
        raw_scores, logit_scores = make_oof(raw, logits, labels, splits)
        rows = []
        for raw_part in np.linspace(0, 1, 21):
            for logit_part in np.linspace(0, 1 - raw_part, int(round((1 - raw_part) * 20)) + 1):
                proto_part = 1 - raw_part - logit_part
                scores = raw_part * raw_scores + logit_part * logit_scores + proto_part * proto
                overall, cut = best_cut(labels, scores)
                folds = [
                    f1_score(labels[val], scores[val] > cut, average="macro")
                    for _, val in splits
                ]
                rows.append(
                    (overall, min(folds), np.mean(folds), raw_part, logit_part, proto_part, cut, folds)
                )
        rows.sort(reverse=True)
        print("\n", split_name)
        for row in rows[:30]:
            print(
                f"F1={row[0]:.5f} worst={row[1]:.5f} mean={row[2]:.5f} "
                f"raw={row[3]:.2f} logit={row[4]:.2f} proto={row[5]:.2f} "
                f"cut={row[6]:+.4f} folds={[round(v, 5) for v in row[7]]}"
            )
            all_rows.append((split_name, *row[:-1]))

    pd.DataFrame(
        all_rows,
        columns=["split", "f1", "worst", "mean", "raw", "logit", "proto", "cut"],
    ).to_csv(TASK_ROOT / "work" / "research" / "v4_blend_results.csv", index=False)


if __name__ == "__main__":
    main()
