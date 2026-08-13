from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageOps


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
RESEARCH = TASK_ROOT / "work" / "research"


def clock_in_seconds(value: str) -> int:
    hour, minute, second = value.rstrip(")").split(", ")[-3:]
    return int(hour) * 3600 + int(minute) * 60 + int(second)


def fit_picture(path: Path, size=(260, 180)) -> Image.Image:
    with Image.open(path) as picture:
        picture = ImageOps.exif_transpose(picture).convert("RGB")
    picture.thumbnail(size)
    tile = Image.new("RGB", size, "white")
    left = (size[0] - picture.width) // 2
    top = (size[1] - picture.height) // 2
    tile.paste(picture, (left, top))
    return tile


def save_sheet(rows: pd.DataFrame, name: str) -> None:
    pair_width, pair_height = 540, 230
    columns, rows_per_page = 3, 5

    for start in range(0, len(rows), columns * rows_per_page):
        part = rows.iloc[start : start + columns * rows_per_page]
        page = Image.new(
            "RGB", (pair_width * columns, pair_height * rows_per_page), "white"
        )
        draw = ImageDraw.Draw(page)

        for place, row in enumerate(part.itertuples()):
            left = place % columns * pair_width
            top = place // columns * pair_height
            late = fit_picture(DATA_ROOT / row.file_name)
            early = fit_picture(DATA_ROOT / row.near_file)
            page.paste(late, (left + 5, top + 5))
            page.paste(early, (left + 275, top + 5))
            draw.text(
                (left + 7, top + 188),
                f"late #{row.source_index} -> early #{row.near_index}",
                fill="black",
            )
            draw.text(
                (left + 7, top + 205),
                f"cos={row.cosine:.4f} target={int(row.near_target)} "
                f"near_split={row.near_split}",
                fill="black",
            )

        page_number = start // (columns * rows_per_page) + 1
        output = RESEARCH / f"{name}_{page_number}.jpg"
        page.save(output, quality=93)
        print("saved", output)


def main() -> None:
    pairs = pd.read_csv(RESEARCH / "late_nearest_early.csv")
    curated = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    curated = curated.set_index("source_index")

    pairs["second"] = pairs["time"].map(clock_in_seconds)
    pairs = pairs[(pairs["second"] >= 13990) & (pairs["second"] <= 13996)].copy()
    pairs["near_target"] = pairs["near_index"].map(curated["target"])
    pairs["near_split"] = pairs["near_index"].map(curated["split"])
    pairs = pairs.dropna(subset=["near_target", "near_split"])

    # Сначала смотрим слабые совпадения, потом обычную выборку уверенных пар.
    borderline = pairs.sort_values("cosine").head(30)
    confident = pairs[pairs["cosine"] >= 0.95].sample(30, random_state=20260814)
    save_sheet(borderline, "late_copy_borderline")
    save_sheet(confident, "late_copy_confident")


if __name__ == "__main__":
    main()
