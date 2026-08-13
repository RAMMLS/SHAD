from pathlib import Path
import random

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
OUTPUT = TASK_ROOT / "work" / "research" / "augmented_features.npz"
SEED = 20260720
VIEWS = 4


class Pictures(Dataset):
    def __init__(self, table, look):
        self.paths = [DATA_ROOT / name for name in table["file_name"]]
        self.look = look

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        return self.look(image)


def feature_model():
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    return nn.Sequential(*list(model.children())[:-1])


@torch.no_grad()
def describe(model, table, look, device):
    loader = DataLoader(Pictures(table, look), batch_size=128, num_workers=4)
    chunks = []
    for images in loader:
        chunks.append(model(images.to(device)).flatten(1).cpu())
    return torch.cat(chunks).numpy()


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("device", device, flush=True)

    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    weights = ResNet18_Weights.DEFAULT
    look = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.72, 1.0), ratio=(0.82, 1.22)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.ColorJitter(0.16, 0.16, 0.12, 0.02)], p=0.45
            ),
            transforms.ToTensor(),
            transforms.Normalize(weights.transforms().mean, weights.transforms().std),
        ]
    )
    model = feature_model().to(device).eval()
    views = []
    for view in range(VIEWS):
        torch.manual_seed(SEED + view)
        features = describe(model, table, look, device)
        views.append(features)
        print("view", view + 1, features.shape, flush=True)
    np.savez_compressed(OUTPUT, features=np.stack(views))
    print("saved", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
