from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
OUTPUT = TASK_ROOT / "work" / "research" / "human_oof_errors.jpg"
THRESHOLD = -0.039


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "research" / "human_clean_manifest.csv")
    table = table[table["time"].notna()].copy().reset_index(drop=True)
    groups = pd.read_csv(TASK_ROOT / "work" / "research" / "all_copy_groups.csv")
    features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    copy_groups = groups.loc[indexes, "copy_group"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260720)
    scores = np.zeros(len(table))
    for train, val in splitter.split(features[indexes], targets, copy_groups):
        model = LogisticRegression(
            C=0.03,
            solver="liblinear",
            max_iter=5000,
            random_state=20260720,
        ).fit(features[indexes[train]], targets[train])
        scores[val] = model.decision_function(features[indexes[val]])

    table["answer"] = scores > THRESHOLD
    table["score"] = scores
    errors = table[table["answer"] != table["target"]].copy()
    errors.to_csv(TASK_ROOT / "work" / "research" / "human_oof_errors.csv", index=False)
    print("F1", f1_score(targets, table["answer"], average="macro"))
    print(confusion_matrix(targets, table["answer"]))
    print(errors[["source_index", "file_name", "time", "target", "answer", "score", "label"]].to_string(index=False))

    tile_w, tile_h, columns = 300, 255, 4
    rows = (len(errors) + columns - 1) // columns
    sheet = Image.new("RGB", (tile_w * columns, tile_h * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for place, row in enumerate(errors.itertuples()):
        with Image.open(DATA_ROOT / row.file_name) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((290, 190))
        left = place % columns * tile_w + 5
        top = place // columns * tile_h + 5
        sheet.paste(image, (left + (290 - image.width) // 2, top))
        lines = [
            f"#{row.source_index} {row.file_name.split('/')[-1][:13]}",
            f"target={row.target} answer={int(row.answer)} score={row.score:+.2f}",
            f"time={row.time} noisy={row.label}",
        ]
        for number, line in enumerate(lines):
            draw.text((left, top + 193 + 15 * number), line, fill="black")
    sheet.save(OUTPUT, quality=94)
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
