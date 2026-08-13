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


def image_head():
    return LinearSVC(
        C=0.001,
        class_weight={0: 1.0, 1: 1.25},
        dual="auto",
        max_iter=20000,
        random_state=SEED,
    )


def make_oof(features, labels, splits):
    scores = np.zeros(len(labels))
    for train, val in splits:
        head = image_head().fit(features[train], labels[train])
        scores[val] = head.decision_function(features[val])
    return scores


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "reviewed_manifest_v4.csv")
    all_features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    features = all_features[table["source_index"]]
    labels = table["target"].to_numpy()

    original = models.resnet18(weights=ResNet18_Weights.DEFAULT).fc
    weight = original.weight.detach().cpu().numpy()
    class_indexes = np.r_[np.arange(151, 269), np.arange(269, 276), np.arange(277, 281)]
    class_labels = np.r_[np.zeros(118, dtype=int), np.ones(11, dtype=int)]
    proto = LogisticRegression(
        C=0.03,
        solver="liblinear",
        max_iter=10000,
        random_state=SEED,
    ).fit(weight[class_indexes], class_labels)
    proto_scores = proto.decision_function(features)
    proto_scores /= proto_scores.std()

    splitters = {
        "random": StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
            features, labels
        ),
        "top-group": StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=SEED
        ).split(features, labels, table["top"]),
    }
    for split_name, split_source in splitters.items():
        splits = list(split_source)
        image_scores = make_oof(features, labels, splits)
        image_scores /= image_scores.std()
        rows = []
        for alpha in np.linspace(0, 1, 81):
            scores = alpha * image_scores + (1 - alpha) * proto_scores
            overall, cut = best_cut(labels, scores)
            folds = [
                f1_score(labels[val], scores[val] > cut, average="macro")
                for _, val in splits
            ]
            rows.append((overall, min(folds), np.mean(folds), alpha, cut, folds))
        rows.sort(reverse=True)
        print("\n", split_name)
        for row in rows[:15]:
            print(
                f"overall={row[0]:.5f} worst={row[1]:.5f} mean={row[2]:.5f} "
                f"alpha={row[3]:.3f} cut={row[4]:+.4f} "
                f"folds={[round(value, 5) for value in row[5]]}"
            )


if __name__ == "__main__":
    main()
