from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from torchvision import models
from torchvision.models import ResNet18_Weights

from sweep_v4_heads import best_cut


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
OUTPUT_DIR = TASK_ROOT / "work" / "research"
SEED = 20260720


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "reviewed_manifest_v4.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    indexes = table["source_index"].to_numpy()
    labels = table["target"].to_numpy()
    features = bundle["raw_features"][indexes]

    splits = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
            features, labels
        )
    )
    raw_scores = np.zeros(len(table))
    for train, val in splits:
        head = LinearSVC(
            C=0.001,
            class_weight={0: 1.0, 1: 1.25},
            dual="auto",
            max_iter=30000,
            random_state=SEED,
        ).fit(features[train], labels[train])
        raw_scores[val] = head.decision_function(features[val])
    raw_scores /= raw_scores.std()

    original = models.resnet18(weights=ResNet18_Weights.DEFAULT).fc
    weight = original.weight.detach().cpu().numpy()
    class_indexes = np.r_[np.arange(151, 269), np.arange(269, 276), np.arange(277, 281)]
    class_labels = np.r_[np.zeros(118, dtype=int), np.ones(11, dtype=int)]
    proto = LogisticRegression(
        C=0.03, solver="liblinear", max_iter=10000, random_state=SEED
    ).fit(weight[class_indexes], class_labels)
    proto_scores = proto.decision_function(features)
    proto_scores /= proto_scores.std()

    scores = 0.95 * raw_scores + 0.05 * proto_scores
    f1, cut = best_cut(labels, scores)
    table["score"] = scores
    table["answer"] = (scores > cut).astype(int)
    errors = table[table["answer"] != table["target"]].copy()
    errors["gap"] = (errors["score"] - cut).abs()
    errors = errors.sort_values(["target", "gap"], ascending=[True, False]).reset_index(drop=True)
    errors.to_csv(OUTPUT_DIR / "v4_oof_errors.csv", index=False)
    print("F1", f1, "cut", cut, "errors", len(errors))

    tile_w, tile_h = 300, 245
    columns, per_page = 4, 20
    for start in range(0, len(errors), per_page):
        part = errors.iloc[start : start + per_page]
        page = Image.new("RGB", (tile_w * columns, tile_h * 5), "white")
        draw = ImageDraw.Draw(page)
        for place, row in enumerate(part.itertuples()):
            with Image.open(DATA_ROOT / row.file_name) as picture:
                picture = ImageOps.exif_transpose(picture).convert("RGB")
                picture.thumbnail((286, 178))
            left = (place % columns) * tile_w + 7
            top = (place // columns) * tile_h + 5
            page.paste(picture, (left + (286 - picture.width) // 2, top))
            lines = [
                f"#{row.source_index} target={row.target} answer={row.answer}",
                f"time={row.time} top={row.top} score={row.score:+.2f}",
                Path(row.file_name).name[:22],
            ]
            for line_number, line in enumerate(lines):
                draw.text((left, top + 182 + line_number * 16), line, fill="black")
        number = start // per_page + 1
        path = OUTPUT_DIR / f"v4_oof_errors_{number}.jpg"
        page.save(path, quality=92)
        print("saved", path)


if __name__ == "__main__":
    main()
