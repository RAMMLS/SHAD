from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = TASK_ROOT / "work" / "curated_manifest.csv"
FEATURES = TASK_ROOT / "work" / "baseline_semantics.npz"
SEED = 20260720


def fit_head(features, targets, c, wild_weight):
    return LinearSVC(
        C=c,
        class_weight={0: 1.0, 1: wild_weight},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)


def best_cut(targets, scores):
    order = np.argsort(scores)
    sorted_scores = scores[order]
    cuts = (sorted_scores[:-1] + sorted_scores[1:]) / 2
    best = None
    for cut in cuts:
        answers = scores > cut
        score = f1_score(targets, answers, average="macro")
        item = (score, -abs(cut), cut, answers)
        if best is None or item[:2] > best[:2]:
            best = item
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c", type=float, default=0.003)
    parser.add_argument("--wild-weight", type=float, default=1.75)
    parser.add_argument("--name", default="curated_candidate")
    args = parser.parse_args()
    output = TASK_ROOT / "work" / "research" / f"{args.name}_weights.pt"
    probabilities_path = TASK_ROOT / "work" / f"{args.name}_probs.npy"

    table = pd.read_csv(MANIFEST)
    raw = np.load(FEATURES)["raw_features"]
    indexes = table["source_index"].to_numpy()
    features = raw[indexes]
    targets = table["target"].to_numpy()

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(table), dtype=np.float64)
    for fit_index, check_index in folds.split(features, targets):
        head = fit_head(features[fit_index], targets[fit_index], args.c, args.wild_weight)
        oof[check_index] = head.decision_function(features[check_index])
    oof_f1, _, cut, oof_answers = best_cut(targets, oof)
    print("OOF", oof_f1, "cut", cut)
    print(confusion_matrix(targets, oof_answers))

    head = fit_head(features, targets, args.c, args.wild_weight)
    direction = torch.from_numpy(head.coef_[0]).to(torch.float32)
    shift = torch.tensor(head.intercept_[0] - cut, dtype=torch.float32)
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)
    torch.save(model.state_dict(), output)

    logits = raw @ model.fc.weight.detach().numpy().T + model.fc.bias.detach().numpy()
    probabilities = np.exp(logits - logits.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    np.save(probabilities_path, probabilities)
    print("counts", np.bincount(probabilities.argmax(1), minlength=2).tolist())
    print("saved", output)
    print("saved", probabilities_path)


if __name__ == "__main__":
    main()
