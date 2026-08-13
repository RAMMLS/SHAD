from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights

from build_distilled_candidate import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720
WILD = np.r_[np.arange(269, 276), np.arange(277, 281)]
OUTPUT = TASK_ROOT / "work" / "research" / "multiview_candidate_weights.pt"
PROBS = TASK_ROOT / "work" / "multiview_candidate_probs.npy"


def semantic_score(logits):
    domestic = torch.logsumexp(torch.from_numpy(logits[:, 151:269]), dim=1).numpy()
    wild = torch.logsumexp(torch.from_numpy(logits[:, WILD]), dim=1).numpy()
    return wild - domestic


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    source = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv")
    center_bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    tta_bundle = np.load(TASK_ROOT / "work" / "tta_semantics.npz")
    raw = center_bundle["raw_features"]
    center = semantic_score(center_bundle["logits"])
    tta = semantic_score(tta_bundle["logits"])

    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    center_scale = center[indexes].std()
    tta_scale = tta[indexes].std()
    teacher = (center / center_scale + tta / tta_scale) / 2
    teacher_f1, teacher_cut = best_cut(targets, teacher[indexes])
    print("teacher", teacher_f1, "cut", teacher_cut)

    source_index = source["source_index"].to_numpy()
    pseudo_labels = (teacher[source_index] > teacher_cut).astype(int)
    head = LinearSVC(
        C=0.003,
        class_weight={0: 1.0, 1: 1.0},
        dual=False,
        max_iter=20_000,
        random_state=SEED,
    ).fit(raw[source_index], pseudo_labels)

    scores = head.decision_function(raw[indexes])
    score, cut = best_cut(targets, scores)
    answers = scores > cut
    print("full curated", score, "cut", cut)
    print(confusion_matrix(targets, answers))

    top = center_bundle["logits"][indexes].argmax(1)
    second = table["source_second"].to_numpy()
    schemes = {
        "random": StratifiedKFold(5, shuffle=True, random_state=SEED).split(scores, targets),
        "top": StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(scores, targets, top),
        "second": StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(scores, targets, second),
    }
    all_cuts = []
    for name, folds in schemes.items():
        honest = np.zeros(len(targets), dtype=int)
        cuts = []
        parts = []
        for fit_index, check_index in folds:
            _, fold_cut = best_cut(targets[fit_index], scores[fit_index])
            honest[check_index] = scores[check_index] > fold_cut
            cuts.append(fold_cut)
            all_cuts.append(fold_cut)
            parts.append(f1_score(targets[check_index], honest[check_index], average="macro"))
        print(name, f1_score(targets, honest, average="macro"), "worst", min(parts), "cuts", cuts)
    print("median fold cut", float(np.median(all_cuts)))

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

    all_scores = head.decision_function(raw) - cut
    probabilities = np.empty((len(raw), 2), dtype=np.float32)
    probabilities[:, 1] = 1 / (1 + np.exp(-all_scores))
    probabilities[:, 0] = 1 - probabilities[:, 1]
    np.save(PROBS, probabilities)
    print("counts", np.bincount(probabilities.argmax(1), minlength=2).tolist())
    print("saved", OUTPUT)
    print("saved", PROBS)


if __name__ == "__main__":
    main()
