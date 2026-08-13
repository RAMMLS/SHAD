from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from torchvision import models
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]


def teacher_view(logits):
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    top = probabilities.argmax(1)
    canid = ((top >= 151) & (top < 276)) | ((top >= 277) & (top < 281))
    return (wild > domestic).astype(int), canid


def best_threshold(scores, views, val):
    best = None
    for threshold in np.linspace(np.quantile(scores, 0.05), np.quantile(scores, 0.95), 1001):
        answer = scores > threshold
        vals = [f1_score(y[canid & val], answer[canid & val], average="macro") for y, canid in views]
        row = (min(vals), sum(vals) / len(vals), threshold, *vals)
        if best is None or row > best:
            best = row
    return best


def main():
    table = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    val = table["split"].to_numpy() == "val"
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    features = bundle["raw_features"]
    views = [
        teacher_view(bundle["logits"]),
        teacher_view(np.load(TASK_ROOT / "work" / "tta_semantics.npz")["logits"]),
    ]

    imagenet = models.resnet18(weights=ResNet18_Weights.DEFAULT).fc
    weight = imagenet.weight.detach().numpy()
    bias = imagenet.bias.detach().numpy()
    indexes = np.r_[np.arange(151, 269), np.arange(269, 276), np.arange(277, 281)]
    targets = np.r_[np.zeros(118, dtype=int), np.ones(11, dtype=int)]

    print("min_f1 mean_f1 model C threshold center tta")
    rows = []
    for add_bias in (False, True):
        prototype = weight[indexes]
        image_features = features
        if add_bias:
            prototype = np.c_[prototype, bias[indexes]]
            image_features = np.c_[features, np.ones(len(features))]

        for c_value in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10):
            for kind in ("svm", "logistic"):
                if kind == "svm":
                    model = LinearSVC(C=c_value, class_weight="balanced", dual="auto", max_iter=10000)
                else:
                    model = LogisticRegression(
                        C=c_value, class_weight="balanced", solver="liblinear", max_iter=5000
                    )
                model.fit(prototype, targets)
                scores = model.decision_function(image_features)
                best = best_threshold(scores, views, val)
                rows.append((*best[:2], f"{kind}-bias{int(add_bias)}", c_value, *best[2:]))
    rows.sort(reverse=True)
    for row in rows[:30]:
        print(
            f"{row[0]:.5f} {row[1]:.5f} {row[2]:14s} {row[3]:.4g} "
            f"{row[4]:+.5f} {row[5]:.5f} {row[6]:.5f}"
        )


if __name__ == "__main__":
    main()
