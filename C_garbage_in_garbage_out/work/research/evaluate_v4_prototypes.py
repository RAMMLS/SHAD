from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from torchvision import models
from torchvision.models import ResNet18_Weights

from sweep_v4_heads import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720


def fit_proto(kind, strength, balanced, prototypes, labels):
    class_weight = "balanced" if balanced else None
    if kind == "svm":
        model = LinearSVC(
            C=strength,
            class_weight=class_weight,
            dual="auto",
            max_iter=20000,
            random_state=SEED,
        )
    else:
        model = LogisticRegression(
            C=strength,
            class_weight=class_weight,
            solver="liblinear",
            max_iter=10000,
            random_state=SEED,
        )
    return model.fit(prototypes, labels)


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "reviewed_manifest_v4.csv")
    features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    indexes = table["source_index"].to_numpy()
    labels = table["target"].to_numpy()
    train = table["split"].to_numpy() == "train"
    val = ~train
    hard = table["time"].to_numpy() == "03:41:36"

    original_head = models.resnet18(weights=ResNet18_Weights.DEFAULT).fc
    weight = original_head.weight.detach().cpu().numpy()
    bias = original_head.bias.detach().cpu().numpy()
    class_indexes = np.r_[np.arange(151, 269), np.arange(269, 276), np.arange(277, 281)]
    class_labels = np.r_[np.zeros(118, dtype=int), np.ones(11, dtype=int)]

    image_head = LinearSVC(
        C=0.001,
        class_weight={0: 1.0, 1: 1.25},
        dual="auto",
        max_iter=20000,
        random_state=SEED,
    ).fit(features[indexes[train]], labels[train])
    image_scores = image_head.decision_function(features[indexes])
    image_scale = image_scores[train].std()

    candidates = []
    mean_direction = weight[class_indexes[class_labels == 1]].mean(0) - weight[
        class_indexes[class_labels == 0]
    ].mean(0)
    candidates.append(("mean", features[indexes] @ mean_direction))

    for add_bias in (False, True):
        prototypes = weight[class_indexes]
        image_features = features
        if add_bias:
            prototypes = np.c_[prototypes, bias[class_indexes]]
            image_features = np.c_[features, np.ones(len(features))]
        for kind in ("svm", "logistic"):
            for strength in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
                for balanced in (False, True):
                    head = fit_proto(
                        kind, strength, balanced, prototypes, class_labels
                    )
                    name = f"{kind}_c{strength:g}_b{int(balanced)}_bias{int(add_bias)}"
                    candidates.append((name, head.decision_function(image_features[indexes])))

    rows = []
    for name, proto_scores in candidates:
        proto_scale = proto_scores[train].std()
        for alpha in np.linspace(0, 1, 41):
            mixed = (
                alpha * image_scores / image_scale
                + (1 - alpha) * proto_scores / proto_scale
            )
            train_f1, cut = best_cut(labels[train], mixed[train])
            answer = mixed > cut
            val_f1 = f1_score(labels[val], answer[val], average="macro")
            hard_f1 = f1_score(labels[hard], answer[hard], average="macro")
            rows.append(
                {
                    "name": name,
                    "alpha_image": alpha,
                    "train_f1": train_f1,
                    "val_f1": val_f1,
                    "hard_f1": hard_f1,
                    "cut": cut,
                    "matrix": confusion_matrix(labels[val], answer[val]).tolist(),
                }
            )

    result = pd.DataFrame(rows).sort_values(
        ["val_f1", "hard_f1", "train_f1"], ascending=False
    )
    print(result.head(40).to_string(index=False))
    result.to_csv(TASK_ROOT / "work" / "research" / "v4_prototype_blends.csv", index=False)


if __name__ == "__main__":
    main()
