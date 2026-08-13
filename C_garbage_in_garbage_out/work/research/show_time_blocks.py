from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageOps


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
OUTPUT_DIR = TASK_ROOT / "work" / "research"


def save_pages(rows: pd.DataFrame, prefix: str) -> None:
    tile_w, tile_h = 280, 225
    columns, per_page = 5, 30

    for start in range(0, len(rows), per_page):
        part = rows.iloc[start : start + per_page]
        page = Image.new("RGB", (tile_w * columns, tile_h * 6), "white")
        draw = ImageDraw.Draw(page)

        for place, row in enumerate(part.itertuples()):
            with Image.open(DATA_ROOT / row.file_name) as picture:
                picture = ImageOps.exif_transpose(picture).convert("RGB")
                picture.thumbnail((265, 170))
            left = (place % columns) * tile_w + 7
            top = (place // columns) * tile_h + 5
            page.paste(picture, (left + (265 - picture.width) // 2, top))
            lines = [
                f"#{row.source_index} teacher={row.teacher}",
                f"top={row.top} noisy={row.label} {row.split}",
                f"{Path(row.file_name).name[:18]}",
            ]
            for line_number, line in enumerate(lines):
                draw.text((left, top + 174 + 15 * line_number), line, fill="black")

        page_number = start // per_page + 1
        path = OUTPUT_DIR / f"{prefix}_{page_number}.jpg"
        page.save(path, quality=92)
        print("saved", path)


def main() -> None:
    archive = pd.read_csv(OUTPUT_DIR / "archive_order.csv")
    manifest = pd.read_csv(DATA_ROOT / "manifest.csv")
    archive = archive.rename(columns={"i": "source_index", "name": "file_name"})
    archive["clock"] = archive["time"].str.extract(
        r", (\d+), (\d+), (\d+)\)"
    ).apply(lambda row: f"{int(row.iloc[0]):02d}:{int(row.iloc[1]):02d}:{int(row.iloc[2]):02d}", axis=1)

    for clock in ("03:41:36", "03:42:28"):
        rows = archive[archive["clock"] == clock].copy()
        rows = rows.sort_values(["teacher", "top", "source_index"])
        save_pages(rows, "time_" + clock.replace(":", ""))


if __name__ == "__main__":
    main()
