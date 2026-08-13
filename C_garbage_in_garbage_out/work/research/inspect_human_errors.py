from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
OUTPUT = TASK_ROOT / "work" / "research" / "human_val_errors.jpg"


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "research" / "human_clean_manifest.csv")
    features = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    train = table[table["split"] == "train"]
    val = table[table["split"] == "val"].copy()
    head = LinearSVC(
        C=0.001,
        class_weight="balanced",
        dual="auto",
        max_iter=10000,
        random_state=20260720,
    ).fit(features[train["source_index"]], train["target"])
    scores = head.decision_function(features[val["source_index"]])
    val["answer"] = scores > 0.425
    val["score"] = scores
    errors = val[val["answer"] != val["target"]]
    print("F1", f1_score(val["target"], val["answer"], average="macro"))
    print(confusion_matrix(val["target"], val["answer"]))
    print(errors[["source_index", "file_name", "time", "target", "answer", "score", "label"]].to_string(index=False))

    tile_w, tile_h, columns = 320, 270, 3
    rows = (len(errors) + columns - 1) // columns
    sheet = Image.new("RGB", (tile_w * columns, tile_h * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for place, row in enumerate(errors.itertuples()):
        with Image.open(DATA_ROOT / row.file_name) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((310, 210))
        left = place % columns * tile_w + 5
        top = place // columns * tile_h + 5
        sheet.paste(image, (left + (310 - image.width) // 2, top))
        lines = [
            f"#{row.source_index} {row.file_name.split('/')[-1][:15]}",
            f"target={row.target} answer={int(row.answer)} score={row.score:+.3f}",
            f"time={row.time} noisy={row.label}",
        ]
        for number, line in enumerate(lines):
            draw.text((left, top + 213 + 16 * number), line, fill="black")
    sheet.save(OUTPUT, quality=94)
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
