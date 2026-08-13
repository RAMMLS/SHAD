from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
OUTPUT_DIR = TASK_ROOT / "work" / "research"


def draw_pages(rows: pd.DataFrame, prefix: str) -> None:
    tile_w, tile_h = 300, 245
    columns, per_page = 4, 20

    for page_start in range(0, len(rows), per_page):
        piece = rows.iloc[page_start : page_start + per_page]
        page = Image.new("RGB", (tile_w * columns, tile_h * 5), "white")
        draw = ImageDraw.Draw(page)

        for place, row in enumerate(piece.itertuples()):
            with Image.open(DATA_ROOT / row.file_name) as picture:
                picture = ImageOps.exif_transpose(picture).convert("RGB")
                picture.thumbnail((286, 178))
            left = (place % columns) * tile_w + 7
            top = (place // columns) * tile_h + 5
            page.paste(picture, (left + (286 - picture.width) // 2, top))

            reviewed = "-" if pd.isna(row.reviewed) else str(int(row.reviewed))
            lines = [
                f"#{row.source_index} {Path(row.file_name).name[:18]}",
                f"old={row.old} new={row.new} reviewed={reviewed}",
                f"old wild={row.old_score:.3f} new wild={row.new_score:.3f}",
            ]
            for line_number, line in enumerate(lines):
                draw.text((left, top + 182 + line_number * 16), line, fill="black")

        page_number = page_start // per_page + 1
        path = OUTPUT_DIR / f"{prefix}_{page_number}.jpg"
        page.save(path, quality=92)
        print("saved", path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", default="svm_clean_probs.npy")
    parser.add_argument("--new", default="score_15_candidate_probs.npy")
    parser.add_argument("--prefix", default="final_changes")
    args = parser.parse_args()
    table = pd.read_csv(DATA_ROOT / "manifest.csv")
    old_probs = np.load(TASK_ROOT / "work" / args.old)
    new_probs = np.load(TASK_ROOT / "work" / args.new)
    reviewed = pd.read_csv(TASK_ROOT / "work" / "reviewed_manifest_v4.csv")
    reviewed_labels = reviewed.set_index("source_index")["target"]

    table["source_index"] = table.index
    table["old"] = old_probs.argmax(1)
    table["new"] = new_probs.argmax(1)
    table["old_score"] = old_probs[:, 1]
    table["new_score"] = new_probs[:, 1]
    table["reviewed"] = table["source_index"].map(reviewed_labels)
    changed = table[table["old"] != table["new"]].copy()

    # Сначала смотрим изменения, которые не входили в ручную выборку.
    changed["outside_review"] = changed["reviewed"].isna()
    changed = changed.sort_values(
        ["outside_review", "new_score"], ascending=[False, False]
    ).reset_index(drop=True)
    print("changed", len(changed))
    print(pd.crosstab(changed["old"], changed["new"]))
    print("outside reviewed", int(changed["outside_review"].sum()))
    draw_pages(changed, args.prefix)


if __name__ == "__main__":
    main()
