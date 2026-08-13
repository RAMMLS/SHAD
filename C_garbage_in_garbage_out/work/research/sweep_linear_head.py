from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]


def teacher_view(logits):
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    canine = domestic + wild
    top = probabilities.argmax(1)
    top_is_canid = ((top >= 151) & (top < 276)) | ((top >= 277) & (top < 281))
    confidence = np.maximum(domestic, wild) / np.maximum(canine, 1e-12)
    return (wild > domestic).astype(int), top_is_canid, confidence, canine


def score_on_val(scores, center, tta, is_val):
    thresholds = np.linspace(-1.25, 1.25, 251)
    best = None
    for threshold in thresholds:
        answers = scores > threshold
        center_mask = center[1] & is_val
        tta_mask = tta[1] & is_val
        stable = center_mask & tta_mask & (center[0] == tta[0])
        center_f1 = f1_score(center[0][center_mask], answers[center_mask], average="macro")
        tta_f1 = f1_score(tta[0][tta_mask], answers[tta_mask], average="macro")
        stable_f1 = f1_score(center[0][stable], answers[stable], average="macro")
        quality = min(center_f1, tta_f1, stable_f1)
        row = (quality, (center_f1 + tta_f1 + stable_f1) / 3, threshold, center_f1, tta_f1, stable_f1)
        if best is None or row > best:
            best = row
    return best


def main():
    table = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    clean = pd.read_csv(TASK_ROOT / "work" / "semantic_clean_manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    features = bundle["raw_features"]
    center = teacher_view(bundle["logits"])
    tta = teacher_view(np.load(TASK_ROOT / "work" / "tta_semantics.npz")["logits"])
    is_val = table["split"].to_numpy() == "val"
    train_clean = clean[clean["split"] == "train"]

    sets = {
        "clean": train_clean["source_index"].to_numpy(),
        "center_canid": np.flatnonzero(center[1] & ~is_val),
        "stable_canid": np.flatnonzero(center[1] & tta[1] & (center[0] == tta[0]) & ~is_val),
        "center_conf65": np.flatnonzero(center[1] & (center[2] >= 0.65) & ~is_val),
        "center_conf75": np.flatnonzero(center[1] & (center[2] >= 0.75) & ~is_val),
    }

    results = []
    for set_name, indexes in sets.items():
        targets = center[0][indexes]
        for c_value in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            for wild_weight in (1.0, 1.25, 1.5, 1.75, 2.0):
                model = LogisticRegression(
                    C=c_value,
                    class_weight={0: 1.0, 1: wild_weight},
                    max_iter=3000,
                    solver="liblinear",
                    random_state=20260720,
                ).fit(features[indexes], targets)
                best = score_on_val(model.decision_function(features), center, tta, is_val)
                results.append((best[0], best[1], set_name, "logistic", c_value, wild_weight, *best[2:]))

        for c_value in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
            model = LinearSVC(C=c_value, class_weight="balanced", dual="auto", max_iter=10000).fit(
                features[indexes], targets
            )
            best = score_on_val(model.decision_function(features), center, tta, is_val)
            results.append((best[0], best[1], set_name, "svm", c_value, 0.0, *best[2:]))

    results.sort(reverse=True)
    print("min_f1 mean_f1 set model C wild_weight threshold center tta stable")
    for row in results[:30]:
        print(
            f"{row[0]:.5f} {row[1]:.5f} {row[2]:14s} {row[3]:8s} "
            f"{row[4]:.4g} {row[5]:.2f} {row[6]:+.3f} {row[7]:.5f} {row[8]:.5f} {row[9]:.5f}"
        )


if __name__ == "__main__":
    main()
