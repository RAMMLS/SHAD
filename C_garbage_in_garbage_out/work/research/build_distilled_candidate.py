from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720
WILD_INDEX = np.r_[np.arange(269, 276), np.arange(277, 281)]
OUTPUT = TASK_ROOT / "work" / "research" / "distilled_candidate_weights.pt"
PROBS = TASK_ROOT / "work" / "distilled_candidate_probs.npy"


def best_cut(targets, scores):
    order = np.argsort(scores)[::-1]
    truth = targets[order]
    values = scores[order]
    total_0 = int((targets == 0).sum())
    total_1 = len(targets) - total_0
    tp_1 = fp_1 = 0
    best = (0.0, float(values[0] + 1))
    for place, target in enumerate(truth):
        if target == 1:
            tp_1 += 1
        else:
            fp_1 += 1
        if place + 1 < len(truth) and values[place + 1] == values[place]:
            continue
        fn_1 = total_1 - tp_1
        tp_0 = total_0 - fp_1
        f1_1 = 2 * tp_1 / max(2 * tp_1 + fp_1 + fn_1, 1)
        f1_0 = 2 * tp_0 / max(2 * tp_0 + fn_1 + fp_1, 1)
        score = (f1_0 + f1_1) / 2
        cut = values[place] - 1 if place + 1 == len(truth) else (values[place] + values[place + 1]) / 2
        if score > best[0]:
            best = score, float(cut)
    return best


def main():
    curated = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    source = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    raw = bundle["raw_features"]
    logits = bundle["logits"]

    domestic = torch.logsumexp(torch.from_numpy(logits[:, 151:269]), dim=1).numpy()
    wild = torch.logsumexp(torch.from_numpy(logits[:, WILD_INDEX]), dim=1).numpy()
    soft_target = np.tanh((wild - domestic) / 2)

    source_index = source["source_index"].to_numpy()
    head = Ridge(alpha=100.0).fit(raw[source_index], soft_target[source_index])
    indexes = curated["source_index"].to_numpy()
    scores = head.predict(raw[indexes])
    targets = curated["target"].to_numpy()

    # Направление уже обучено без ручных меток. Ими калибруем только одну границу.
    score, cut = best_cut(targets, scores)
    answers = scores > cut
    print("full curated", score, "cut", cut)
    print(confusion_matrix(targets, answers))

    top = logits[indexes].argmax(1)
    second = curated["source_second"].to_numpy()
    schemes = {
        "random": StratifiedKFold(5, shuffle=True, random_state=SEED).split(scores, targets),
        "top": StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
            scores, targets, top
        ),
        "second": StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
            scores, targets, second
        ),
    }
    all_cuts = []
    for name, folds in schemes.items():
        values = []
        honest = np.zeros(len(targets), dtype=int)
        for fit_index, check_index in folds:
            _, fold_cut = best_cut(targets[fit_index], scores[fit_index])
            honest[check_index] = scores[check_index] > fold_cut
            values.append(fold_cut)
            all_cuts.append(fold_cut)
        print(name, f1_score(targets, honest, average="macro"), "cuts", values)

    print("median fold cut", float(np.median(all_cuts)))
    print("nearby thresholds")
    for nearby in np.linspace(cut - 0.08, cut + 0.08, 17):
        result = f1_score(targets, scores > nearby, average="macro")
        print(f"{nearby:+.5f} {result:.6f} {int((scores > nearby).sum())}")

    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    direction = torch.from_numpy(head.coef_).float()
    shift = torch.tensor(head.intercept_ - cut).float()
    with torch.no_grad():
        model.fc.weight[0].copy_(-direction / 2)
        model.fc.weight[1].copy_(direction / 2)
        model.fc.bias[0].copy_(-shift / 2)
        model.fc.bias[1].copy_(shift / 2)
    torch.save(model.state_dict(), OUTPUT)

    all_scores = head.predict(raw) - cut
    probabilities = np.empty((len(raw), 2), dtype=np.float32)
    probabilities[:, 1] = 1 / (1 + np.exp(-all_scores))
    probabilities[:, 0] = 1 - probabilities[:, 1]
    np.save(PROBS, probabilities)
    print("counts", np.bincount(probabilities.argmax(1), minlength=2).tolist())
    print("saved", OUTPUT)
    print("saved", PROBS)


if __name__ == "__main__":
    main()
