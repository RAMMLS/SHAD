from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
OUTPUT = RESEARCH / "augmented_teacher_weights.pt"
PROBS = TASK_ROOT / "work" / "augmented_teacher_probs.npy"
SEED = 20260720
WILD = np.r_[np.arange(269, 276), np.arange(277, 281)]


def teacher_answers(features: np.ndarray, teacher: nn.Linear) -> np.ndarray:
    weight = teacher.weight.detach().numpy()
    bias = teacher.bias.detach().numpy()
    logits = torch.from_numpy(features @ weight.T + bias)
    domestic = torch.logsumexp(logits[:, 151:269], dim=1)
    wild = torch.logsumexp(logits[:, WILD], dim=1)
    return (wild > domestic).numpy().astype(np.int64)


def put_binary_head(model, head) -> None:
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0]).float()
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)


def main() -> None:
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    is_val = table["split"].to_numpy() == "val"

    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    center = bundle["raw_features"][indexes]
    augmented = np.load(RESEARCH / "augmented_features.npz")["features"]
    teacher = models.resnet18(weights=ResNet18_Weights.DEFAULT).fc

    # Два разных кропа дают голове границу по породам, а не по конкретным кадрам.
    views = np.concatenate([center, augmented[0], augmented[1]])
    pseudo_targets = teacher_answers(views, teacher)
    head = LinearSVC(
        C=0.01,
        dual=False,
        max_iter=20_000,
        random_state=SEED,
    ).fit(views, pseudo_targets)

    center_teacher = teacher_answers(center, teacher)
    center_answer = head.predict(center)
    print("teacher agreement", float((center_answer == center_teacher).mean()))
    print("val F1", f1_score(targets[is_val], center_answer[is_val], average="macro"))
    print("val matrix", confusion_matrix(targets[is_val], center_answer[is_val]).tolist())

    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    put_binary_head(model, head)
    torch.save(model.state_dict(), OUTPUT)

    all_features = bundle["raw_features"]
    scores = head.decision_function(all_features)
    probabilities = np.empty((len(scores), 2), dtype=np.float32)
    probabilities[:, 1] = 1 / (1 + np.exp(-scores))
    probabilities[:, 0] = 1 - probabilities[:, 1]
    np.save(PROBS, probabilities)
    print("counts", np.bincount(probabilities.argmax(1), minlength=2).tolist())
    print("saved", OUTPUT)
    print("saved", PROBS)


if __name__ == "__main__":
    main()
