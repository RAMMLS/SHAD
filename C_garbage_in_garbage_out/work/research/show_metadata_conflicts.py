from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.models import ResNet18_Weights

from train_metadata import DATA_ROOT, TASK_ROOT, prepare_table


OUTPUT = TASK_ROOT / "work" / "research" / "metadata_conflicts.jpg"


def main():
    table = prepare_table()
    logits = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["logits"]
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    table["teacher"] = (wild[table.index] > domestic[table.index]).astype(int)
    table["top"] = probabilities[table.index].argmax(1)
    categories = ResNet18_Weights.DEFAULT.meta["categories"]
    table["top_name"] = [categories[number] for number in table["top"]]
    conflicts = table[table["target"] != table["teacher"]].copy()
    conflicts.to_csv(TASK_ROOT / "work" / "research" / "metadata_conflicts.csv", index=True)
    print("conflicts", len(conflicts))
    print(conflicts[["file_name", "time", "target", "teacher", "top_name", "label"]].to_string(index=True))

    tile_w, tile_h, columns = 300, 260, 4
    rows = (len(conflicts) + columns - 1) // columns
    sheet = Image.new("RGB", (tile_w * columns, tile_h * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for place, (source_index, row) in enumerate(conflicts.iterrows()):
        with Image.open(DATA_ROOT / row["file_name"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((290, 195))
        left = place % columns * tile_w + 5
        top = place // columns * tile_h + 5
        sheet.paste(image, (left + (290 - image.width) // 2, top))
        lines = [
            f"#{source_index} {row['file_name'].split('/')[-1][:13]}",
            f"time={row['time']} block={row['target']} teacher={row['teacher']}",
            f"top={row['top_name'][:28]} noisy={row['label']}",
        ]
        for number, line in enumerate(lines):
            draw.text((left, top + 198 + 15 * number), line, fill="black")
    sheet.save(OUTPUT, quality=94)
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
