from pathlib import Path

import numpy as np
import pandas as pd

from build_human_manifest import HUMAN_LABELS


TASK_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = TASK_ROOT / "noisy_dogs"
RESEARCH = TASK_ROOT / "work" / "research"
OUTPUT = TASK_ROOT / "work" / "reviewed_manifest_v4.csv"


# ImageNet не узнал их как canid, но на самих кадрах собаки видны нормально.
EXTRA_DOMESTIC = {
    67, 119, 129, 164, 293, 294, 334, 377, 485, 646, 656, 743,
    966, 1030, 1048, 1205, 1206, 1411, 1412, 1445, 1476, 1649,
    1766, 1780, 2032, 2132, 2156, 2159, 2207, 2225, 2240, 2378, 2504,
    2520, 2534, 2594, 2677, 2707, 2903, 2969, 3061, 3182, 3307, 3309,
    3346, 3409, 3444, 3550, 3620, 3971, 3978, 4186,
}


# Эти кадры относятся к диким псовым, хотя top-1 ушёл в другой ImageNet-класс.
EXTRA_WILD = {
    401, 4127, 435, 1074, 1479, 1598, 2107, 2350, 2396, 3345, 3497,
    3560,
}


# Здесь top-1 похож на собаку, но на изображении другой вид.
DROP_OOD = {316, 989, 2745, 2880, 3179, 3280, 3777}


# Самый сложный ранний блок содержит и настоящих волков, и домашних хаски.
# Учитель ошибся на этих волках; остальные его ответы проверены по картинкам.
HARD_WILD_FIXES = {1830, 2443, 3471, 3821, 4062}


# В старом ручном аудите один кадр со щенками был принят за wild.
# Остальные проверенные исправления переносим в новую таблицу целиком.
LABEL_FIXES = dict(HUMAN_LABELS)
LABEL_FIXES[317] = 0
LABEL_FIXES[3759] = 0


def clock_from_archive(value: str) -> str:
    numbers = value.removesuffix(")").split(", ")
    return ":".join(f"{int(number):02d}" for number in numbers[-3:])


def main() -> None:
    archive = pd.read_csv(RESEARCH / "archive_order.csv")
    archive = archive.rename(
        columns={"i": "source_index", "name": "file_name"}
    )
    archive["time"] = archive["time"].map(clock_from_archive)
    groups = pd.read_csv(RESEARCH / "all_copy_groups.csv")
    archive["copy_group"] = groups["copy_group"]

    teacher = archive["teacher"].astype(int)
    group_rate = teacher.groupby(archive["time"]).transform("mean")
    archive["target"] = np.where(group_rate >= 0.80, 1, 0)

    main_batch = archive["time"] < "03:43:00"
    pure_block = (group_rate <= 0.10) | (group_rate >= 0.80)
    mixed_block = archive["time"] == "03:42:28"
    hard_block = archive["time"] == "03:41:36"

    # На границе 03:42:28 два класса попали в одну секунду. Там берём
    # проверенный ImageNet-ответ, а не среднюю метку всей секунды.
    archive.loc[mixed_block, "target"] = teacher[mixed_block]
    archive.loc[hard_block, "target"] = teacher[hard_block]
    archive.loc[archive["source_index"].isin(HARD_WILD_FIXES), "target"] = 1
    for source_index, target in LABEL_FIXES.items():
        archive.loc[archive["source_index"] == source_index, "target"] = target

    clear_canid = archive["can"] | archive["source_index"].isin(
        EXTRA_DOMESTIC | EXTRA_WILD
    )
    useful_block = pure_block | mixed_block | hard_block
    useful = archive[main_batch & useful_block & clear_canid].copy()
    useful = useful[~useful["source_index"].isin(DROP_OOD)]
    useful.loc[useful["source_index"].isin(EXTRA_DOMESTIC), "target"] = 0
    useful.loc[useful["source_index"].isin(EXTRA_WILD), "target"] = 1

    # Одна сцена должна влиять на обучение только один раз.
    useful = useful.sort_values("source_index").drop_duplicates("copy_group")
    useful = useful[
        [
            "file_name", "split", "time", "target", "source_index",
            "copy_group", "teacher", "top",
        ]
    ].sort_values("source_index")
    useful.to_csv(OUTPUT, index=False)

    print("saved", OUTPUT)
    print("rows", len(useful), "groups", useful["copy_group"].nunique())
    print("classes", useful["target"].value_counts().sort_index().to_dict())
    print(pd.crosstab(useful["split"], useful["target"]))
    print("hard block")
    print(pd.crosstab(useful["time"] == "03:41:36", useful["target"]))


if __name__ == "__main__":
    main()
