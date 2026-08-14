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
BASE = RESEARCH / "score_14_16_weights.pt"
TUNED = RESEARCH / "species_replay_averaged.pt"
OUTPUT = RESEARCH / "species_candidate_weights.pt"
ALPHAS = (0.00, 0.05, 0.075, 0.10, 0.125)


def mix_states(base, tuned, alpha):
    result = {}
    for name, value in base.items():
        if value.is_floating_point():
            result[name] = value * (1 - alpha) + tuned[name] * alpha
        else:
            result[name] = value.clone()
    return result


@torch.no_grad()
def predict(state, loader, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    chunks = []
    for pictures, _ in loader:
        chunks.append(model(pictures.to(device)).cpu())
    return torch.cat(chunks).softmax(1).numpy()


def main() -> None:
    table = pd.read_csv(RESEARCH / "species_manifest.csv")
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
    base_probs = predict(base, loader, device)
    base_answer = base_probs.argmax(1)
    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    base_right = base_answer[indexes] == targets

    rows = []
    candidates = {}
    for alpha in ALPHAS:
        state = mix_states(base, tuned, alpha)
        probabilities = predict(state, loader, device)
        answer = probabilities.argmax(1)
        regressions = int((base_right & (answer[indexes] != targets)).sum())
        fixes = int((~base_right & (answer[indexes] == targets)).sum())
        row = {
            "alpha": alpha,
            "f1": f1_score(targets, answer[indexes], average="macro"),
            "errors": int((answer[indexes] != targets).sum()),
            "fixes": fixes,
            "regressions": regressions,
            "changes": int((answer != base_answer).sum()),
            "wild_count": int(answer.sum()),
        }
        rows.append(row)
        candidates[alpha] = (state, probabilities)
        print(row, flush=True)

    # Сначала запрещаем регрессии на золотой разметке, затем берём самый
    # осторожный вариант среди кандидатов с максимальным числом исправлений.
    safe = [row for row in rows if row["regressions"] == 0]
    pool = safe or rows
    best = min(pool, key=lambda row: (row["errors"], -row["fixes"], row["changes"], row["alpha"]))
    state, probabilities = candidates[best["alpha"]]
    torch.save(state, OUTPUT)
    np.save(TASK_ROOT / "work" / "species_candidate_probs.npy", probabilities)
    pd.DataFrame(rows).to_csv(RESEARCH / "species_soup_sweep.csv", index=False)
    print("selected", best, flush=True)
    print("saved", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
