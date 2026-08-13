from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
OUTPUT_DIR = TASK_ROOT / "work" / "research"


def main() -> None:
    table = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv")
    conflicts = table[table["target"] != table["teacher"]].copy()
    old = np.load(TASK_ROOT / "work" / "score_13_89_exact_probs.npy")
    conflicts["old_wild"] = old[conflicts["source_index"], 1]
    names = ResNet18_Weights.DEFAULT.meta["categories"]
    conflicts["top_name"] = [names[number] for number in conflicts["top"]]
    conflicts = conflicts.sort_values(["target", "source_second", "source_index"])

    tile_w, tile_h, columns, per_page = 360, 300, 4, 20
    for start in range(0, len(conflicts), per_page):
        piece = conflicts.iloc[start : start + per_page]
        page = Image.new("RGB", (tile_w * columns, tile_h * 5), "white")
        draw = ImageDraw.Draw(page)
        for place, row in enumerate(piece.itertuples()):
            with Image.open(DATA_ROOT / row.file_name) as picture:
                picture = ImageOps.exif_transpose(picture).convert("RGB")
                picture.thumbnail((344, 215))
            left = (place % columns) * tile_w + 8
            top = (place // columns) * tile_h + 5
            page.paste(picture, (left + (344 - picture.width) // 2, top))
            lines = [
                f"#{row.source_index} source={row.target} teacher={row.teacher}",
                f"time={row.source_second} old wild={row.old_wild:.3f}",
                row.top_name,
                Path(row.file_name).stem,
            ]
            for number, line in enumerate(lines):
                draw.text((left, top + 220 + 17 * number), line, fill="black")
        number = start // per_page + 1
        output = OUTPUT_DIR / f"source_conflicts_{number}.jpg"
        page.save(output, quality=95)
        print("saved", output)


if __name__ == "__main__":
    main()
