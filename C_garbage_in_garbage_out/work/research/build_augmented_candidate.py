from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights

from build_curated_candidate import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = TASK_ROOT / "work" / "research" / "augmented_candidate_weights.pt"
PROBS = TASK_ROOT / "work" / "augmented_candidate_probs.npy"
SEED = 20260720


def fit_head(features, targets):
    return LinearSVC(
        C=0.01,
        class_weight={0: 1.0, 1: 1.75},
        dual=False,
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    raw = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    features = raw[table["source_index"].to_numpy()]
    targets = table["target"].to_numpy()
    is_train = table["split"].to_numpy() == "train"

    # Порог выбираем по старой надёжной схеме: OOF только на train, val не трогаем.
    train_x = features[is_train]
    train_y = targets[is_train]
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(train_y), dtype=np.float64)
    for fit_index, check_index in folds.split(train_x, train_y):
        head = fit_head(train_x[fit_index], train_y[fit_index])
        oof[check_index] = head.decision_function(train_x[check_index])
    oof_f1, _, cut, answers = best_cut(train_y, oof)
    print("train OOF", oof_f1, "cut", cut)
    print(confusion_matrix(train_y, answers))

    checked_head = fit_head(train_x, train_y)
    val_answer = checked_head.decision_function(features[~is_train]) > cut
    print("untouched val", f1_score(targets[~is_train], val_answer, average="macro"))
    print(confusion_matrix(targets[~is_train], val_answer))

    # После выбора режима возвращаем val в обучение, как делали в версии 13.98.
    head = fit_head(features, targets)
    all_answers = head.decision_function(features) > cut
    print("full curated", f1_score(targets, all_answers, average="macro"))
    print(confusion_matrix(targets, all_answers))

    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - cut).float()
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)
    torch.save(model.state_dict(), OUTPUT)

    scores = raw @ direction.numpy() + float(shift)
    probabilities = np.empty((len(raw), 2), dtype=np.float32)
    probabilities[:, 1] = 1 / (1 + np.exp(-scores))
    probabilities[:, 0] = 1 - probabilities[:, 1]
    np.save(PROBS, probabilities)
    print("counts", np.bincount(probabilities.argmax(1), minlength=2).tolist())
    print("saved", OUTPUT)
    print("saved", PROBS)


if __name__ == "__main__":
    main()
