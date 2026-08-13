from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"


class Pictures(Dataset):
    def __init__(self, table):
        self.paths = [DATA_ROOT / name for name in table["file_name"]]
        self.look = ResNet18_Weights.DEFAULT.transforms()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        return self.look(image)


@torch.no_grad()
def get_probabilities(weights_path, table):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    loader = DataLoader(Pictures(table), batch_size=128, num_workers=4)
    probabilities = []
    for images in loader:
        probabilities.append(model(images.to(device)).softmax(1).cpu())
    return torch.cat(probabilities).numpy()


def teacher_targets(logits):
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    top = probabilities.argmax(1)
    top_is_canid = ((top >= 151) & (top < 276)) | ((top >= 277) & (top < 281))
    return (wild > domestic).astype(int), top_is_canid


def show_score(name, truth, answers):
    score = f1_score(truth, answers, average="macro")
    print(f"{name}: F1={score:.5f}")
    print(confusion_matrix(truth, answers))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: check_candidate.py WEIGHTS OUTPUT_PROBS")
    weights_path = Path(sys.argv[1]).resolve()
    output_path = Path(sys.argv[2]).resolve()
    table = pd.read_csv(DATA_ROOT / "manifest.csv")
    probabilities = get_probabilities(weights_path, table)
    np.save(output_path, probabilities)
    answers = probabilities.argmax(1)

    center = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["logits"]
    tta = np.load(TASK_ROOT / "work" / "tta_semantics.npz")["logits"]
    center_targets, center_canid = teacher_targets(center)
    tta_targets, tta_canid = teacher_targets(tta)
    stable = center_canid & tta_canid & (center_targets == tta_targets)
    is_val = table["split"].to_numpy() == "val"
    show_score("center top-canid", center_targets[center_canid], answers[center_canid])
    show_score(
        "center top-canid, val",
        center_targets[center_canid & is_val],
        answers[center_canid & is_val],
    )
    show_score("TTA top-canid", tta_targets[tta_canid], answers[tta_canid])
    show_score(
        "TTA top-canid, val",
        tta_targets[tta_canid & is_val],
        answers[tta_canid & is_val],
    )
    show_score("stable agreement", center_targets[stable], answers[stable])

    clean = pd.read_csv(TASK_ROOT / "work" / "semantic_clean_manifest.csv")
    clean_index = clean["source_index"].to_numpy()
    show_score("clean pseudo labels", clean["target"], answers[clean_index])

    inverted = 1 - table["label"].map({"domestic": 0, "wild": 1}).to_numpy()
    show_score("inverted original, all", inverted, answers)
    show_score("inverted original, top-canid", inverted[center_canid], answers[center_canid])
    print("prediction counts:", np.bincount(answers, minlength=2).tolist())
    print("saved:", output_path)


if __name__ == "__main__":
    main()
