from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import DogPictures


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
BASE = RESEARCH / "score_14_16_weights.pt"
TUNED = RESEARCH / "contrastive_averaged.pt"
OUTPUT = RESEARCH / "contrastive_candidate_weights.pt"
ALPHAS = (0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)


def mix_states(base, tuned, alpha):
    mixed = {}
    for name, value in base.items():
        if value.is_floating_point():
            mixed[name] = value * (1 - alpha) + tuned[name] * alpha
        else:
            mixed[name] = value.clone()
    return mixed


@torch.no_grad()
def run_model(state, loader, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    probabilities = []
    features = []
    hook = model.avgpool.register_forward_hook(
        lambda _module, _inputs, output: features.append(output.flatten(1).cpu())
    )
    for pictures, _ in loader:
        logits = model(pictures.to(device))
        probabilities.append(logits.softmax(1).cpu())
    hook.remove()
    return torch.cat(probabilities).numpy(), torch.cat(features).numpy()


def grouped_score(features, targets, groups):
    scores = []
    for seed in (17, 29, 43):
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        fold_scores = []
        for train_index, val_index in folds.split(features, targets, groups):
            head = LinearSVC(C=0.001, class_weight={0: 1.0, 1: 1.25}, dual="auto")
            head.fit(features[train_index], targets[train_index])
            answers = head.predict(features[val_index])
            fold_scores.append(f1_score(targets[val_index], answers, average="macro"))
        scores.append((float(np.mean(fold_scores)), float(np.min(fold_scores))))
    return float(np.mean([score[0] for score in scores])), float(
        np.mean([score[1] for score in scores])
    )


def main() -> None:
    species = pd.read_csv(RESEARCH / "species_manifest.csv")
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    loader = DataLoader(
        DogPictures(original, ResNet18_Weights.DEFAULT.transforms()),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    base = torch.load(BASE, map_location="cpu", weights_only=True)
    tuned = torch.load(TUNED, map_location="cpu", weights_only=True)

    source_indexes = species["source_index"].to_numpy()
    targets = species["target"].to_numpy()
    semantics = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["logits"]
    groups = semantics[source_indexes].argmax(1)

    rows = []
    candidates = {}
    base_answer = None
    base_right = None
    for alpha in ALPHAS:
        state = mix_states(base, tuned, alpha)
        probabilities, features = run_model(state, loader, device)
        answers = probabilities.argmax(1)
        if base_answer is None:
            base_answer = answers.copy()
            base_right = base_answer[source_indexes] == targets

        mean_cv, worst_cv = grouped_score(features[source_indexes], targets, groups)
        regressions = int((base_right & (answers[source_indexes] != targets)).sum())
        fixes = int((~base_right & (answers[source_indexes] == targets)).sum())
        row = {
            "alpha": alpha,
            "species_f1": f1_score(targets, answers[source_indexes], average="macro"),
            "species_errors": int((answers[source_indexes] != targets).sum()),
            "fixes": fixes,
            "regressions": regressions,
            "group_cv": mean_cv,
            "worst_group_cv": worst_cv,
            "changes": int((answers != base_answer).sum()),
            "wild_count": int(answers.sum()),
        }
        rows.append(row)
        candidates[alpha] = (state, probabilities)
        print(row, flush=True)

    # Выбираем широкое улучшение признаков, но не разрешаем ему ломать больше
    # одного проверенного кадра относительно серверного контроля 14.16.
    safe = [row for row in rows if row["regressions"] <= 1 and row["alpha"] > 0]
    if not safe:
        raise RuntimeError("contrastive fine-tune did not produce a safe candidate")
    best = max(
        safe,
        key=lambda row: (
            row["group_cv"] + 0.25 * row["worst_group_cv"],
            -row["species_errors"],
            row["alpha"],
        ),
    )
    state, probabilities = candidates[best["alpha"]]
    torch.save(state, OUTPUT)
    np.save(TASK_ROOT / "work" / "contrastive_candidate_probs.npy", probabilities)
    pd.DataFrame(rows).to_csv(RESEARCH / "contrastive_soup_sweep.csv", index=False)
    print("selected", best, flush=True)
    print("saved", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
