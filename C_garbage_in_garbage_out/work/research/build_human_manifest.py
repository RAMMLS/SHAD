from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_metadata import DATA_ROOT, TASK_ROOT, prepare_table


OUTPUT = TASK_ROOT / "work" / "reviewed_manifest.csv"


# Это кадры, где временной блок и ImageNet разошлись.
# Значения проверены по самим изображениям: 0 — домашние, 1 — дикие.
HUMAN_LABELS = {
    10: 0, 42: 0, 315: 0, 317: 1, 355: 0,
    465: 1, 471: 1, 631: 0, 907: 1, 976: 0,
    989: 1, 1152: 0, 1196: 1, 1207: 0, 1393: 1,
    1417: 1, 1523: 1, 1578: 1, 1581: 1, 1612: 0,
    1655: 1, 1711: 0, 1784: 1, 1847: 0, 1904: 0, 1917: 1, 1923: 0,
    1928: 1, 1972: 0, 2053: 1, 2294: 0, 2436: 0,
    2484: 1, 2548: 1, 2554: 0, 2585: 0, 2617: 1,
    2745: 1, 2992: 0, 3129: 1, 3170: 0, 3179: 0,
    3280: 0, 3492: 0, 3504: 0, 3509: 0, 3612: 0,
    3658: 0, 3721: 0, 3759: 1, 3900: 0, 4028: 0,
    4053: 0, 4119: 0, 4130: 0,
}


def main():
    table = prepare_table()
    logits = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["logits"]
    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    top = probabilities.argmax(1)
    top_is_canid = ((top >= 151) & (top < 276)) | ((top >= 277) & (top < 281))

    # OOD убираем, но метку canid-кадра берём из блока, а не из учителя.
    table = table[top_is_canid[table.index]].copy()
    for source_index, target in HUMAN_LABELS.items():
        if source_index in table.index:
            table.loc[source_index, "target"] = target

    table["source_index"] = table.index
    table.to_csv(OUTPUT, index=False)
    print("saved", OUTPUT)
    print("rows", len(table), "classes", table["target"].value_counts().sort_index().to_dict())
    print(pd.crosstab(table["split"], table["target"]))


if __name__ == "__main__":
    main()
