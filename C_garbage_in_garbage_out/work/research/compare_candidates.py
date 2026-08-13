from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
OUTPUT = TASK_ROOT / "work" / "research" / "linear_candidate_disagreements.jpg"


def teacher_details(logits):
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    canine = domestic + wild
    top = probabilities.argmax(1)
    target = (wild > domestic).astype(int)
    confidence = np.maximum(domestic, wild) / np.maximum(canine, 1e-12)
    return target, confidence, canine, top


def make_sheet(table):
    tile_width = 260
    tile_height = 250
    columns = 4
    rows = (len(table) + columns - 1) // columns
    sheet = Image.new("RGB", (tile_width * columns, tile_height * rows), "white")
    draw = ImageDraw.Draw(sheet)

    for place, row in enumerate(table.itertuples()):
        with Image.open(DATA_ROOT / row.file_name) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((250, 185))
        left = (place % columns) * tile_width + 5
        top = (place // columns) * tile_height + 5
        sheet.paste(image, (left + (250 - image.width) // 2, top))
        lines = [
            f"{row.file_name.split('/')[-1][:12]}  old={row.old_target}",
            f"logreg={row.corrected} svm={row.tuned} teacher={row.teacher}/{row.tta_teacher}",
            f"{row.top_name[:32]}",
            f"conf={row.confidence:.3f} canine={row.canine_score:.3f}",
        ]
        for number, line in enumerate(lines):
            draw.text((left, top + 188 + 14 * number), line, fill="black")
    sheet.save(OUTPUT, quality=92)


def main():
    table = pd.read_csv(DATA_ROOT / "manifest.csv")
    center = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["logits"]
    teacher, confidence, canine, top = teacher_details(center)
    tta = np.load(TASK_ROOT / "work" / "tta_semantics.npz")["logits"]
    tta_teacher, _, _, _ = teacher_details(tta)
    corrected = np.load(TASK_ROOT / "work" / "corrected_probs_check.npy").argmax(1)
    tuned = np.load(TASK_ROOT / "work" / "svm_clean_probs.npy").argmax(1)
    categories = ResNet18_Weights.DEFAULT.meta["categories"]

    table["old_target"] = table["label"].map({"domestic": 0, "wild": 1})
    table["teacher"] = teacher
    table["tta_teacher"] = tta_teacher
    table["corrected"] = corrected
    table["tuned"] = tuned
    table["confidence"] = confidence
    table["canine_score"] = canine
    table["top_name"] = [categories[index] for index in top]
    disagreements = table[corrected != tuned].copy()
    disagreements["tuned_matches_teacher"] = disagreements["tuned"] == disagreements["teacher"]
    disagreements = disagreements.sort_values(
        ["tuned_matches_teacher", "canine_score", "confidence"],
        ascending=[False, False, False],
    )

    print("disagreements:", len(disagreements))
    print("tuned matches center:", int(disagreements["tuned_matches_teacher"].sum()))
    print("corrected matches center:", int((disagreements["corrected"] == disagreements["teacher"]).sum()))
    print(
        disagreements[
            [
                "file_name",
                "split",
                "old_target",
                "corrected",
                "tuned",
                "teacher",
                "top_name",
                "confidence",
                "canine_score",
            ]
        ].to_string(index=False)
    )
    make_sheet(disagreements)
    print("saved:", OUTPUT)


if __name__ == "__main__":
    main()
