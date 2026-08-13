from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC

from train_metadata import DATA_ROOT, TASK_ROOT, prepare_table


OUTPUT = TASK_ROOT / "work" / "research" / "metadata_val_errors.jpg"


def main():
    table = prepare_table()
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    features = bundle["raw_features"]
    train = table[table["split"] == "train"]
    val = table[table["split"] == "val"].copy()
    head = LinearSVC(
        C=0.003,
        class_weight={0: 1.0, 1: 2.0},
        dual="auto",
        max_iter=10000,
        random_state=20260720,
    ).fit(features[train.index], train["target"])
    scores = head.decision_function(features[val.index])
    val["answer"] = scores > -0.21
    val["score"] = scores
    errors = val[val["answer"] != val["target"]].copy()
    print("F1", f1_score(val["target"], val["answer"], average="macro"))
    print(confusion_matrix(val["target"], val["answer"]))
    print(errors[["file_name", "time", "target", "answer", "score", "label"]].to_string(index=False))

    tile_w, tile_h, columns = 280, 260, 4
    rows = (len(errors) + columns - 1) // columns
    sheet = Image.new("RGB", (tile_w * columns, tile_h * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for place, row in enumerate(errors.itertuples()):
        with Image.open(DATA_ROOT / row.file_name) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((270, 205))
        left = place % columns * tile_w + 5
        top = place // columns * tile_h + 5
        sheet.paste(image, (left + (270 - image.width) // 2, top))
        lines = [
            row.file_name.split("/")[-1][:16],
            f"time={row.time} target={row.target} answer={int(row.answer)}",
            f"score={row.score:+.3f} noisy={row.label}",
        ]
        for number, line in enumerate(lines):
            draw.text((left, top + 208 + 15 * number), line, fill="black")
    sheet.save(OUTPUT, quality=94)
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
