from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import ResNet18_Weights

from search_backbone_finetune import (
    DogPictures,
    TASK_ROOT,
    extract_features,
    fit_with_oof_cut,
    put_head,
)


RESEARCH = TASK_ROOT / "work" / "research"
TUNED = RESEARCH / "attempt8_weights.pt"
OLD = RESEARCH / "score_13_98_attempt7_weights.pt"
SEED = 20260720


def read_slice(name):
    table = pd.read_csv(TASK_ROOT / "work" / name)
    return table["source_index"].to_numpy(), table["target"].to_numpy(), table


def slice_f1(answers, indexes, targets, mask=None):
    if mask is None:
        mask = np.ones(len(indexes), dtype=bool)
    return f1_score(targets[mask], answers[indexes[mask]], average="macro")


def mixed_model(alpha, clean_state, tuned_state):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    state = {}
    for name, clean_value in clean_state.items():
        if name.startswith("fc."):
            state[name] = tuned_state[name].clone()
        elif clean_value.is_floating_point():
            state[name] = clean_value * (1 - alpha) + tuned_state[name] * alpha
        else:
            state[name] = clean_value.clone()
    model.load_state_dict(state, strict=True)
    return model


def main():
    torch.manual_seed(SEED)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print("device", device, flush=True)

    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    original["target"] = 0
    look = ResNet18_Weights.DEFAULT.transforms()
    loader = DataLoader(
        DogPictures(original, look, with_target=False),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    curated_i, curated_y, curated = read_slice("curated_manifest.csv")
    source_i, source_y, source = read_slice("source_manifest.csv")
    human_i, human_y, _ = read_slice("research/human_clean_manifest.csv")
    reviewed_i, reviewed_y, _ = read_slice("reviewed_manifest.csv")
    v4_i, v4_y, _ = read_slice("reviewed_manifest_v4.csv")

    audit = pd.read_csv(RESEARCH / "curated_oof_audit.csv")
    hard_sources = set(audit.loc[audit["against"] >= 14, "source_index"])
    hard_mask = curated["source_index"].isin(hard_sources).to_numpy()
    val_mask = curated["split"].to_numpy() == "val"
    source_val = source["split"].to_numpy() == "val"

    clean = models.resnet18(weights=ResNet18_Weights.DEFAULT).state_dict()
    tuned = torch.load(TUNED, map_location="cpu", weights_only=True)
    old_state = torch.load(OLD, map_location="cpu", weights_only=True)
    old_model = models.resnet18(weights=None)
    old_model.fc = nn.Linear(old_model.fc.in_features, 2)
    old_model.load_state_dict(old_state, strict=True)
    old_model.to(device).eval()

    # Старые вероятности уже посчитаны строгим forward-check скриптом.
    old_answers = np.load(TASK_ROOT / "work" / "attempt_7_probs.npy").argmax(1)
    rows = []
    for alpha in (0.0, 0.10, 0.20, 0.30, 0.40, 0.55, 0.70, 0.85, 1.0):
        model = mixed_model(alpha, clean, tuned).to(device)
        features = extract_features(model, loader, device)
        head, cutoff = fit_with_oof_cut(features[curated_i], curated_y)
        put_head(model, head, cutoff)
        with torch.no_grad():
            direction = model.fc.weight[1] - model.fc.weight[0]
            shift = model.fc.bias[1] - model.fc.bias[0]
        scores = features @ direction.cpu().numpy() + float(shift.cpu())
        answers = (scores > 0).astype(int)

        row = {
            "alpha": alpha,
            "cutoff": cutoff,
            "flips": int((answers != old_answers).sum()),
            "curated": slice_f1(answers, curated_i, curated_y),
            "curated_val": slice_f1(answers, curated_i, curated_y, val_mask),
            "hard": slice_f1(answers, curated_i, curated_y, hard_mask),
            "source": slice_f1(answers, source_i, source_y),
            "source_val": slice_f1(answers, source_i, source_y, source_val),
            "human": slice_f1(answers, human_i, human_y),
            "reviewed": slice_f1(answers, reviewed_i, reviewed_y),
            "reviewed_v4": slice_f1(answers, v4_i, v4_y),
            "wild_count": int(answers.sum()),
        }
        rows.append(row)
        output = RESEARCH / f"soup_alpha_{alpha:.2f}.pt"
        torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, output)
        print(row, flush=True)
        del model, features
        if device.type == "mps":
            torch.mps.empty_cache()

    frame = pd.DataFrame(rows)
    frame.to_csv(RESEARCH / "backbone_soup_sweep.csv", index=False)
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
