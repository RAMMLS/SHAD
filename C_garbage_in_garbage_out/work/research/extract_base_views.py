from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720


class Pictures(Dataset):
    def __init__(self, table, look):
        self.paths = [DATA_ROOT / name for name in table["file_name"]]
        self.look = look

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as picture:
            picture = ImageOps.exif_transpose(picture).convert("RGB")
        return self.look(picture)


@torch.no_grad()
def extract(model, table, look, device):
    loader = DataLoader(Pictures(table, look), batch_size=128, num_workers=0)
    chunks = []
    for pictures in loader:
        chunks.append(model(pictures.to(device)).flatten(1).cpu())
    return torch.cat(chunks).numpy()


def main():
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    table = pd.read_csv(DATA_ROOT / "manifest.csv")
    normal = ResNet18_Weights.DEFAULT.transforms()
    mean, std = normal.mean, normal.std

    # Кропы мягкие: мы хотим устойчивую границу, а не новый датасет из обрезков.
    random_look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.86, 1.0), ratio=(0.90, 1.11)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.08, 0.08, 0.05, 0.01)], p=0.25
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    state = torch.load(
        RESEARCH / "score_14_16_weights.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(state, strict=True)
    feature_model = nn.Sequential(*list(model.children())[:-1]).to(device).eval()

    views = [extract(feature_model, table, normal, device)]
    print("center", views[0].shape, flush=True)
    for number in range(4):
        torch.manual_seed(SEED + number + 1)
        views.append(extract(feature_model, table, random_look, device))
        print("view", number + 1, views[-1].shape, flush=True)

    output = RESEARCH / "base_14_16_views.npz"
    np.savez_compressed(output, features=np.stack(views))
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
