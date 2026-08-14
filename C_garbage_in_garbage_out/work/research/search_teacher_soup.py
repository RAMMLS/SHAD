from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import DogPictures
from search_grouped_final_soup import mix_states


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
ALPHAS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80)
WILD = np.r_[np.arange(269, 276), np.arange(277, 281)]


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


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    loader = DataLoader(
        DogPictures(original, ResNet18_Weights.DEFAULT.transforms()),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    tables = {
        "curated": pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv"),
        "human": pd.read_csv(RESEARCH / "human_clean_manifest.csv"),
        "recovered": pd.read_csv(RESEARCH / "recovered_manifest.csv"),
    }
    baseline = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    logits = baseline["logits"]
    shifted = logits - logits.max(1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(1, keepdims=True)
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, WILD].sum(1)
    teacher = wild > domestic

    current = torch.load(TASK_ROOT / "weights.pt", map_location="cpu", weights_only=True)
    distilled = torch.load(
        RESEARCH / "all_canids_teacher_epoch_6.pt",
        map_location="cpu",
        weights_only=True,
    )
    rows = []
    for alpha in ALPHAS:
        state = mix_states(current, distilled, alpha)
        path = RESEARCH / f"teacher_soup_{alpha:.2f}.pt"
        torch.save(state, path)
        probs = predict(state, loader, device)
        np.save(TASK_ROOT / "work" / f"teacher_soup_{alpha:.2f}_probs.npy", probs)
        answers = probs.argmax(1)
        row = {
            "alpha": alpha,
            "agreement": float((answers == teacher).mean()),
            "wild_count": int(answers.sum()),
        }
        for name, table in tables.items():
            indexes = table["source_index"].to_numpy()
            targets = table["target"].to_numpy()
            checked = answers[indexes]
            row[f"{name}_f1"] = f1_score(targets, checked, average="macro")
            row[f"{name}_errors"] = int((targets != checked).sum())
            row[f"{name}_matrix"] = str(confusion_matrix(targets, checked).tolist())
        rows.append(row)
        print(row, flush=True)

    frame = pd.DataFrame(rows)
    frame["rank"] = (
        frame["agreement"]
        + frame["curated_f1"]
        + frame["human_f1"]
        + frame["recovered_f1"]
    )
    frame = frame.sort_values("rank", ascending=False)
    frame.to_csv(RESEARCH / "teacher_soup_sweep.csv", index=False)
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
