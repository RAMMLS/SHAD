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


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "work" / "curated_manifest.csv"
FEATURES = HERE / "work" / "baseline_semantics.npz"
OUTPUT = HERE / "weights.pt"
SEED = 20260720


def train_head(features, targets):
    return LinearSVC(
        C=0.01,
        class_weight={0: 1.0, 1: 1.75},
        dual=False,
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)


def choose_cut(targets, scores):
    order = np.argsort(scores)
    values = scores[order]
    best = None

    for cut in (values[:-1] + values[1:]) / 2:
        answers = scores > cut
        score = f1_score(targets, answers, average="macro")
        row = (score, -abs(cut), cut, answers)
        if best is None or row[:2] > best[:2]:
            best = row
    return best


def put_head_into_resnet(head, cut):
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)

    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - cut).float()
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)
    return model


def check_saved_weights():
    # Сервер создаёт такую же ResNet-18 и строго загружает наш state_dict.
    fresh_model = models.resnet18(weights=None)
    fresh_model.fc = nn.Linear(fresh_model.fc.in_features, 2)
    state = torch.load(OUTPUT, map_location="cpu", weights_only=True)
    fresh_model.load_state_dict(state, strict=True)
    fresh_model.eval()

    with torch.no_grad():
        answer = fresh_model(torch.zeros(1, 3, 224, 224))
    if answer.shape != (1, 2) or not torch.isfinite(answer).all():
        raise RuntimeError("Финальные веса не прошли проверку")


def main():
    table = pd.read_csv(MANIFEST)
    all_features = np.load(FEATURES)["raw_features"]
    indexes = table["source_index"].to_numpy()
    features = all_features[indexes]
    targets = table["target"].to_numpy()
    is_train = table["split"].to_numpy() == "train"
    train_features = features[is_train]
    train_targets = targets[is_train]

    # Порог подбираем только по train. Отложенный val остаётся честной проверкой.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_scores = np.zeros(len(train_targets), dtype=np.float64)
    for fit_index, check_index in folds.split(train_features, train_targets):
        head = train_head(train_features[fit_index], train_targets[fit_index])
        oof_scores[check_index] = head.decision_function(train_features[check_index])
    oof_f1, _, cut, answers = choose_cut(train_targets, oof_scores)
    print(f"train OOF Macro F1: {oof_f1:.6f}")
    print("confusion matrix:")
    print(confusion_matrix(train_targets, answers))

    checked_head = train_head(train_features, train_targets)
    val_answers = checked_head.decision_function(features[~is_train]) > cut
    val_f1 = f1_score(targets[~is_train], val_answers, average="macro")
    print(f"untouched val Macro F1: {val_f1:.6f}")

    # После выбора параметров возвращаем проверенные val-картинки в обучение.
    final_head = train_head(features, targets)
    model = put_head_into_resnet(final_head, cut)
    torch.save(model.state_dict(), OUTPUT)
    check_saved_weights()
    print(f"saved: {OUTPUT} ({OUTPUT.stat().st_size / 1024 / 1024:.1f} MiB)")


if __name__ == "__main__":
    main()
