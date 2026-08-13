from hashlib import sha256
from pathlib import Path

import pandas as pd


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
ARCHIVE = TASK_ROOT / "work" / "research" / "archive_order.csv"
OUTPUT = TASK_ROOT / "work" / "source_manifest.csv"


def seconds_from_time(value: str) -> int:
    hour, minute, second = map(int, value.removesuffix(")").split(", ")[-3:])
    return hour * 3600 + minute * 60 + second


def source_target(row) -> int:
    second = row.source_second

    # Это цельные wild-блоки исходной выгрузки.
    if second == 13_296 or 13_350 <= second <= 13_358 or 13_366 <= second <= 13_368:
        return 1

    # Между ними идут цельные блоки домашних собак.
    if 13_304 <= second <= 13_346 or 13_360 <= second <= 13_364:
        return 0

    # В одну секунду попал стык двух блоков. Здесь ImageNet-разделение
    # совпадает с самими картинками: сначала породы собак, затем wild-классы.
    if second == 13_348:
        return int(row.teacher)

    raise ValueError(f"Неизвестный исходный блок: {row.time}")


def main() -> None:
    table = pd.read_csv(ARCHIVE).rename(columns={"i": "source_index", "name": "file_name"})
    table["source_second"] = table["time"].map(seconds_from_time)

    # После 03:42:48 начинаются OOD-вставки, затем пережатые копии и пустышки.
    table = table[table["source_second"] <= 13_368].copy()
    table["target"] = table.apply(source_target, axis=1)
    table["exact_copy"] = [
        sha256((DATA_ROOT / name).read_bytes()).hexdigest()
        for name in table["file_name"]
    ]

    # Настоящие конфликтующие дубли здесь побайтно одинаковые.
    table = table.sort_values("source_index").drop_duplicates("exact_copy")
    table = table[
        [
            "file_name",
            "split",
            "target",
            "source_index",
            "source_second",
            "exact_copy",
            "teacher",
            "top",
        ]
    ]
    table.to_csv(OUTPUT, index=False)

    print("saved", OUTPUT)
    print("rows", len(table), "exact groups", table["exact_copy"].nunique())
    print("classes", table["target"].value_counts().sort_index().to_dict())
    print(pd.crosstab(table["split"], table["target"]))


if __name__ == "__main__":
    main()
