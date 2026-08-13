from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.models import ResNet18_Weights


HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE / "noisy_dogs"
MANIFEST = DATA_ROOT / "manifest.csv"
WORK = HERE / "work"


class AllPictures(Dataset):
    def __init__(self, table: pd.DataFrame):
        self.paths = [DATA_ROOT / name for name in table["file_name"]]
        self.look = ResNet18_Weights.DEFAULT.transforms()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        return self.look(image)


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def phash(image: Image.Image) -> int:
    pixels = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32)
    positions = np.arange(32, dtype=np.float32) + 0.5
    frequencies = np.arange(8, dtype=np.float32)[:, None]
    basis = np.cos(math.pi * frequencies * positions / 32.0)
    low_frequencies = basis @ pixels @ basis.T
    middle = np.median(low_frequencies.ravel()[1:])

    answer = 0
    for bit in (low_frequencies > middle).ravel():
        answer = (answer << 1) | int(bit)
    return answer


def dhash(image: Image.Image) -> int:
    pixels = np.asarray(image.convert("L").resize((9, 8)), dtype=np.int16)
    answer = 0
    for bit in (pixels[:, 1:] > pixels[:, :-1]).ravel():
        answer = (answer << 1) | int(bit)
    return answer


def find_copy_groups(table: pd.DataFrame) -> list[int]:
    hashes = []
    for row in table.itertuples():
        image = open_rgb(DATA_ROOT / row.file_name)
        hashes.append((phash(image), dhash(image)))

    parents = list(range(len(table)))

    def root_of(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(left: int, right: int) -> None:
        left_root = root_of(left)
        right_root = root_of(right)
        if left_root != right_root:
            parents[right_root] = left_root

    # Здесь начинается поиск дублей. Оба хэша должны считать пару копией.
    for right in range(len(hashes)):
        for left in range(right):
            phash_gap = (hashes[right][0] ^ hashes[left][0]).bit_count()
            dhash_gap = (hashes[right][1] ^ hashes[left][1]).bit_count()
            if phash_gap <= 8 and dhash_gap <= 8:
                join(left, right)

    group_numbers = {}
    answer = []
    for index in range(len(table)):
        group_root = root_of(index)
        if group_root not in group_numbers:
            group_numbers[group_root] = len(group_numbers)
        answer.append(group_numbers[group_root])
    return answer


@torch.no_grad()
def describe_pictures(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT).to(device).eval()
    loader = DataLoader(
        AllPictures(table),
        batch_size=128,
        shuffle=False,
        num_workers=4,
        persistent_workers=True,
    )

    logits_all = []
    raw_features_all = []
    features_all = []
    for images in loader:
        images = images.to(device)
        x = model.conv1(images)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = torch.flatten(model.avgpool(x), 1)
        raw_features_all.append(x.cpu())
        features_all.append(torch.nn.functional.normalize(x, dim=1).cpu())
        logits_all.append(model.fc(x).cpu())

    return (
        torch.cat(logits_all).numpy(),
        torch.cat(raw_features_all).numpy(),
        torch.cat(features_all).numpy(),
    )


def mark_classes(table: pd.DataFrame, logits: np.ndarray) -> pd.DataFrame:
    probabilities = torch.from_numpy(logits).softmax(1).numpy()

    # В ImageNet классы 151..268 — породы собак, дальше идут дикие псовые.
    domestic_score = probabilities[:, 151:269].sum(1)
    wild_score = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    canine_score = domestic_score + wild_score
    top_class = probabilities.argmax(1)

    top_is_domestic = (top_class >= 151) & (top_class < 269)
    top_is_wild = ((top_class >= 269) & (top_class < 276)) | (
        (top_class >= 277) & (top_class < 281)
    )
    confidence = np.maximum(domestic_score, wild_score) / np.maximum(canine_score, 1e-12)

    marked = table.copy()
    marked["source_index"] = np.arange(len(marked))
    marked["old_target"] = marked["label"].map({"domestic": 0, "wild": 1})
    marked["target"] = (wild_score > domestic_score).astype(int)
    marked["confidence"] = confidence
    marked["canine_score"] = canine_score
    marked["top_class"] = top_class
    categories = ResNet18_Weights.DEFAULT.meta["categories"]
    marked["top_name"] = [categories[index] for index in top_class]
    marked["top_is_canine"] = top_is_domestic | top_is_wild
    return marked


def make_clean_manifest(marked: pd.DataFrame) -> pd.DataFrame:
    marked["copy_group"] = find_copy_groups(marked)

    # Сомнительные и явно посторонние изображения не заставляем выбрать класс.
    useful = marked[
        marked["top_is_canine"]
        & (marked["confidence"] >= 0.80)
        & (marked["canine_score"] >= 0.10)
    ].copy()

    # Из каждой группы копий оставляем самый уверенный кадр.
    return (
        useful.sort_values(
            ["copy_group", "confidence", "canine_score"],
            ascending=[True, False, False],
        )
        .drop_duplicates("copy_group")
        .sort_values("source_index")
    )


def main() -> None:
    WORK.mkdir(exist_ok=True)
    table = pd.read_csv(MANIFEST)
    logits, raw_features, features = describe_pictures(table)
    marked = mark_classes(table, logits)
    clean = make_clean_manifest(marked)

    clean.to_csv(WORK / "semantic_clean_manifest.csv", index=False)
    np.savez_compressed(
        WORK / "baseline_semantics.npz",
        logits=logits,
        raw_features=raw_features,
        features=features,
    )

    changed = int((clean["target"] != clean["old_target"]).sum())
    print(f"all={len(table)}; clean={len(clean)}; relabeled={changed}")
    print(clean["target"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
