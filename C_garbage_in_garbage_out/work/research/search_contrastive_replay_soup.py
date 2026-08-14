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
CONTRASTIVE = RESEARCH / "contrastive_averaged.pt"
REPLAY = RESEARCH / "species_replay_averaged.pt"
OUTPUT = RESEARCH / "contrastive_replay_candidate_weights.pt"
CONTRASTIVE_SHARES = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
REPLAY_SHARES = (0.05, 0.10, 0.15, 0.20, 0.25)


def three_way_state(base, contrastive, replay, contrastive_share, replay_share):
    result = {}
    for name, value in base.items():
        if value.is_floating_point():
            result[name] = (
                value
                + (contrastive[name] - value) * contrastive_share
                + (replay[name] - value) * replay_share
            )
        else:
            result[name] = value.clone()
    return result


@torch.no_grad()
def run_model(state, loader, device, keep_features=True):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    probabilities = []
    features = []
    hook = None
    if keep_features:
        hook = model.avgpool.register_forward_hook(
            lambda _module, _inputs, output: features.append(output.flatten(1).cpu())
        )
    for pictures, _ in loader:
        probabilities.append(model(pictures.to(device)).softmax(1).cpu())
    if hook is not None:
        hook.remove()
    feature_array = torch.cat(features).numpy() if features else None
    return torch.cat(probabilities).numpy(), feature_array


def grouped_score(features, targets, groups):
    means = []
    worst = []
    for seed in (17, 29, 43):
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        scores = []
        for train_index, val_index in folds.split(features, targets, groups):
            head = LinearSVC(C=0.001, class_weight={0: 1.0, 1: 1.25}, dual="auto")
            head.fit(features[train_index], targets[train_index])
            scores.append(
                f1_score(targets[val_index], head.predict(features[val_index]), average="macro")
            )
        means.append(float(np.mean(scores)))
        worst.append(float(np.min(scores)))
    return float(np.mean(means)), float(np.mean(worst))


def main() -> None:
    species = pd.read_csv(RESEARCH / "species_manifest.csv")
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    look = ResNet18_Weights.DEFAULT.transforms()
    species_loader = DataLoader(
        DogPictures(species, look), batch_size=128, shuffle=False, num_workers=0
    )
    full_loader = DataLoader(
        DogPictures(original, look), batch_size=128, shuffle=False, num_workers=0
    )
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    base = torch.load(BASE, map_location="cpu", weights_only=True)
    contrastive = torch.load(CONTRASTIVE, map_location="cpu", weights_only=True)
    replay = torch.load(REPLAY, map_location="cpu", weights_only=True)
    base_probs, _ = run_model(base, species_loader, device, keep_features=False)
    base_answer = base_probs.argmax(1)
    targets = species["target"].to_numpy()
    base_right = base_answer == targets

    semantics = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["logits"]
    groups = semantics[species["source_index"].to_numpy()].argmax(1)

    rows = []
    states = {}
    for contrastive_share in CONTRASTIVE_SHARES:
        for replay_share in REPLAY_SHARES:
            state = three_way_state(
                base, contrastive, replay, contrastive_share, replay_share
            )
            probabilities, features = run_model(state, species_loader, device)
            answers = probabilities.argmax(1)
            mean_cv, worst_cv = grouped_score(features, targets, groups)
            row = {
                "contrastive_share": contrastive_share,
                "replay_share": replay_share,
                "species_f1": f1_score(targets, answers, average="macro"),
                "species_errors": int((answers != targets).sum()),
                "fixes": int((~base_right & (answers == targets)).sum()),
                "regressions": int((base_right & (answers != targets)).sum()),
                "group_cv": mean_cv,
                "worst_group_cv": worst_cv,
                "species_changes": int((answers != base_answer).sum()),
            }
            rows.append(row)
            states[(contrastive_share, replay_share)] = state
            print(row, flush=True)

    safe = [row for row in rows if row["regressions"] == 0 and row["fixes"] >= 2]
    if not safe:
        safe = [row for row in rows if row["regressions"] <= 1 and row["fixes"] >= 2]
    if not safe:
        raise RuntimeError("no safe contrastive + replay soup found")
    best = max(
        safe,
        key=lambda row: (
            row["group_cv"] + 0.25 * row["worst_group_cv"],
            row["fixes"] - row["regressions"],
            row["contrastive_share"],
        ),
    )
    key = (best["contrastive_share"], best["replay_share"])
    state = states[key]
    full_probabilities, _ = run_model(state, full_loader, device, keep_features=False)
    torch.save(state, OUTPUT)
    np.save(TASK_ROOT / "work" / "contrastive_replay_candidate_probs.npy", full_probabilities)
    pd.DataFrame(rows).to_csv(RESEARCH / "contrastive_replay_sweep.csv", index=False)
    print("selected", best, flush=True)
    print("full changes", int((full_probabilities.argmax(1) != np.load(TASK_ROOT / "work" / "grouped_final_candidate_probs.npy").argmax(1)).sum()), flush=True)
    print("saved", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
