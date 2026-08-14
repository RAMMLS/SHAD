from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import DogPictures


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
INPUT = RESEARCH / "contrastive_replay_candidate_weights.pt"
OUTPUT = RESEARCH / "contrastive_calibrated_weights.pt"


@torch.no_grad()
def predict(state, table, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    loader = DataLoader(
        DogPictures(table, ResNet18_Weights.DEFAULT.transforms()),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    chunks = []
    for pictures, _ in loader:
        chunks.append(model(pictures.to(device)).softmax(1).cpu())
    return torch.cat(chunks).numpy()


def best_cut(probabilities, species, base_answers):
    indexes = species["source_index"].to_numpy()
    targets = species["target"].to_numpy()
    selected = probabilities[indexes]
    scores = np.log(np.maximum(selected[:, 1], 1e-12)) - np.log(
        np.maximum(selected[:, 0], 1e-12)
    )
    base_right = base_answers[indexes] == targets

    values = np.sort(np.unique(scores))
    candidates = np.r_[0.0, (values[:-1] + values[1:]) / 2]
    rows = []
    for cut in candidates:
        answers = (scores > cut).astype(int)
        rows.append(
            {
                "cut": float(cut),
                "f1": f1_score(targets, answers, average="macro"),
                "errors": int((answers != targets).sum()),
                "fixes": int((~base_right & (answers == targets)).sum()),
                "regressions": int((base_right & (answers != targets)).sum()),
            }
        )
    safe = [row for row in rows if row["regressions"] == 0]
    return min(
        safe,
        key=lambda row: (
            row["errors"],
            -row["fixes"],
            abs(row["cut"]),
        ),
    )


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    species = pd.read_csv(RESEARCH / "species_manifest.csv")
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    state = torch.load(INPUT, map_location="cpu", weights_only=True)
    probabilities = predict(state, original, device)
    base_answers = np.load(TASK_ROOT / "work" / "grouped_final_candidate_probs.npy").argmax(1)
    choice = best_cut(probabilities, species, base_answers)

    # Вычитаем cut из разности двух логитов, не меняя сам backbone.
    cut = choice["cut"]
    state["fc.bias"][0] += cut / 2
    state["fc.bias"][1] -= cut / 2
    calibrated = predict(state, original, device)
    torch.save(state, OUTPUT)
    np.save(TASK_ROOT / "work" / "contrastive_calibrated_probs.npy", calibrated)

    indexes = species["source_index"].to_numpy()
    targets = species["target"].to_numpy()
    answers = calibrated.argmax(1)
    print("selected", choice, flush=True)
    print(
        "verified",
        {
            "f1": f1_score(targets, answers[indexes], average="macro"),
            "errors": int((answers[indexes] != targets).sum()),
            "changes": int((answers != base_answers).sum()),
            "wild_count": int(answers.sum()),
        },
        flush=True,
    )
    print("saved", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
