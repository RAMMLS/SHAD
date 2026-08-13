from pathlib import Path

import pandas as pd

from build_human_manifest import HUMAN_LABELS
from build_v4_manifest import EXTRA_DOMESTIC, EXTRA_WILD


TASK_ROOT = Path(__file__).resolve().parents[2]
SOURCE = TASK_ROOT / "work" / "source_manifest.csv"
ARCHIVE = TASK_ROOT / "work" / "research" / "archive_order.csv"
OUTPUT = TASK_ROOT / "work" / "curated_manifest.csv"


# Эти конфликты не попадали в первый ручной просмотр временных блоков.
MORE_LABELS = {
    26: 1,
    334: 0,
    625: 0,
    964: 1,
    1042: 0,
    1074: 1,
    1412: 0,
    1448: 0,
    1580: 0,
    1757: 1,
    1830: 1,
    1992: 1,
    2443: 1,
    2861: 0,
    3179: 0,
    3377: 0,
    3424: 1,
    3471: 0,
    3556: 0,
    3581: 0,
    3821: 1,
    4150: 0,
}


# На этих кадрах нет пригодного для задачи псового или класс неразличим.
DROP = {316, 383, 989, 1598, 1741, 2745, 2880, 3035, 3280, 3777}


def main() -> None:
    table = pd.read_csv(SOURCE)
    archive = pd.read_csv(ARCHIVE).rename(columns={"i": "source_index"})
    table = table.merge(archive[["source_index", "can"]], on="source_index", how="left")

    useful_extra = EXTRA_DOMESTIC | EXTRA_WILD | set(MORE_LABELS)
    table = table[table["can"] | table["source_index"].isin(useful_extra)].copy()
    table = table[~table["source_index"].isin(DROP)].copy()

    labels = dict(HUMAN_LABELS)
    labels.update(MORE_LABELS)
    for source_index, target in labels.items():
        table.loc[table["source_index"] == source_index, "target"] = target

    table = table.drop(columns="can").sort_values("source_index")
    table.to_csv(OUTPUT, index=False)
    print("saved", OUTPUT)
    print("rows", len(table), "exact groups", table["exact_copy"].nunique())
    print("classes", table["target"].value_counts().sort_index().to_dict())
    print(pd.crosstab(table["split"], table["target"]))


if __name__ == "__main__":
    main()
