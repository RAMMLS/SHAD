from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageOps


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
RESEARCH = TASK_ROOT / "work" / "research"


def main() -> None:
    source = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv")
    curated = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    rows = source[~source["source_index"].isin(curated["source_index"])].copy()
    rows = rows.sort_values("source_index")

    width, height = 280, 230
    columns, per_page = 5, 30
    for start in range(0, len(rows), per_page):
        part = rows.iloc[start : start + per_page]
        page = Image.new("RGB", (width * columns, height * 6), "white")
        draw = ImageDraw.Draw(page)
        for place, row in enumerate(part.itertuples()):
            with Image.open(DATA_ROOT / row.file_name) as picture:
                picture = ImageOps.exif_transpose(picture).convert("RGB")
                picture.thumbnail((265, 180))
            left = place % columns * width + 7
            top = place // columns * height + 5
            page.paste(picture, (left + (265 - picture.width) // 2, top))
            draw.text(
                (left, top + 184),
                f"#{row.source_index} target={row.target} teacher={row.teacher}",
                fill="black",
            )
            draw.text(
                (left, top + 201),
                f"top={row.top} second={row.source_second}",
                fill="black",
            )

        output = RESEARCH / f"curated_drops_{start // per_page + 1}.jpg"
        page.save(output, quality=93)
        print("saved", output)


if __name__ == "__main__":
    main()
