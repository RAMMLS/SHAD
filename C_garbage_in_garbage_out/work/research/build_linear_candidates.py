from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.svm import LinearSVC
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"


def teacher_targets(logits):
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    top = probabilities.argmax(1)
    top_is_canid = ((top >= 151) & (top < 276)) | ((top >= 277) & (top < 281))
    return (wild > domestic).astype(int), top_is_canid


def save_head(name, features, targets, indexes, c_value, threshold):
    head = LinearSVC(
        C=c_value,
        class_weight="balanced",
        dual="auto",
        max_iter=10000,
        random_state=20260720,
    ).fit(features[indexes], targets[indexes])

    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - threshold).float()
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)

    output = RESEARCH / name
    torch.save(model.state_dict(), output)
    print("saved:", output)


def main():
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    features = bundle["raw_features"]
    targets, top_is_canid = teacher_targets(bundle["logits"])
    clean = pd.read_csv(TASK_ROOT / "work" / "semantic_clean_manifest.csv")

    save_head(
        "svm_all_canids_weights.pt",
        features,
        targets,
        np.flatnonzero(top_is_canid),
        c_value=0.01,
        threshold=-0.02,
    )
    save_head(
        "svm_clean_weights.pt",
        features,
        targets,
        clean["source_index"].to_numpy(),
        c_value=0.001,
        threshold=0.28,
    )


if __name__ == "__main__":
    main()
