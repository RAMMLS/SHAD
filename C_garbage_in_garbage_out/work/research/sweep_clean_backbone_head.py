from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import ResNet18_Weights

from build_distilled_candidate import best_cut
from search_backbone_finetune import DogPictures, TASK_ROOT, extract_features, put_head


RESEARCH = TASK_ROOT / "work" / "research"
BACKBONE = RESEARCH / "clean_baseline_weights.pt"
SEED = 20260720


def new_head(c_value, wild_weight):
    return LinearSVC(
        C=c_value,
        class_weight={0: 1.0, 1: wild_weight},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    )


def honest_cut(features, targets, groups, c_value, wild_weight, grouped):
    if grouped:
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
            features, targets, groups
        )
    else:
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(
            features, targets
        )
    scores = np.zeros(len(targets))
    for fit_index, check_index in folds:
        head = new_head(c_value, wild_weight).fit(
            features[fit_index], targets[fit_index]
        )
        scores[check_index] = head.decision_function(features[check_index])
    return best_cut(targets, scores)[1]


def main():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    loader = DataLoader(
        DogPictures(original, ResNet18_Weights.DEFAULT.transforms(), with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(BACKBONE, map_location="cpu", weights_only=True))
    model.to(device)
    features = extract_features(model, loader, device)
    np.save(RESEARCH / "clean_baseline_features.npy", features)

    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    train_mask = table["split"].to_numpy() == "train"
    val_mask = ~train_mask
    x_train = features[indexes[train_mask]]
    y_train = targets[train_mask]
    groups = table.loc[train_mask, "source_second"].to_numpy()
    rows = []
    for c_value in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03):
        for wild_weight in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            head = new_head(c_value, wild_weight).fit(x_train, y_train)
            for cut_kind, grouped in (("random", False), ("block", True)):
                cut = honest_cut(
                    x_train, y_train, groups, c_value, wild_weight, grouped
                )
                scores = head.decision_function(features[indexes])
                answers = scores > cut
                matrix = confusion_matrix(targets[val_mask], answers[val_mask])
                rows.append(
                    {
                        "c": c_value,
                        "wild_weight": wild_weight,
                        "cut_kind": cut_kind,
                        "cut": cut,
                        "train_f1": f1_score(
                            targets[train_mask], answers[train_mask], average="macro"
                        ),
                        "val_f1": f1_score(
                            targets[val_mask], answers[val_mask], average="macro"
                        ),
                        "val_matrix": matrix.tolist(),
                    }
                )

    frame = pd.DataFrame(rows).sort_values(
        ["val_f1", "train_f1"], ascending=False
    )
    frame.to_csv(RESEARCH / "clean_backbone_head_sweep.csv", index=False)
    print(frame.head(30).to_string(index=False), flush=True)

    # На выход кладём лучший честно откалиброванный вариант.
    best = frame.iloc[0]
    head = new_head(best.c, best.wild_weight).fit(x_train, y_train)
    put_head(model, head, best.cut)
    output = RESEARCH / "clean_baseline_refit_weights.pt"
    torch.save(
        {name: value.detach().cpu() for name, value in model.state_dict().items()}, output
    )
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
