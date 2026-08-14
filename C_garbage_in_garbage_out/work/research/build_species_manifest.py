from pathlib import Path

import pandas as pd


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
OUTPUT = RESEARCH / "species_manifest.csv"


# Эти кадры удалось уверенно разнести по виду, а не по внешнему сходству.
# Например, dingo остаётся диким, а Great Pyrenees — домашней породой.
FIXED_LABELS = {
    3581: 1,
    907: 0,
}


# Несколько хороших кадров раньше выпали вместе с настоящим мусором.
CLEAR_ADDITIONS = {
    383: 1,
    989: 1,
    1369: 1,
    2880: 0,
    3179: 0,
    3280: 0,
}


# Здесь либо другой вид, либо по одному кадру нельзя честно отличить волка
# от волкособа. Для обучения лучше потерять десяток строк, чем внести шум.
DROP_INDEXES = {
    317,
    625,
    1074,
    1196,
    1581,
    1830,
    2443,
    2745,
    3759,
    3821,
    4062,
}


def main() -> None:
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    groups = pd.read_csv(RESEARCH / "all_copy_groups.csv")
    group_by_index = groups["copy_group"].to_dict()

    for source_index, target in FIXED_LABELS.items():
        table.loc[table["source_index"] == source_index, "target"] = target

    present = set(table["source_index"].astype(int))
    additions = []
    for source_index, target in CLEAR_ADDITIONS.items():
        if source_index in present:
            table.loc[table["source_index"] == source_index, "target"] = target
            continue
        row = original.iloc[source_index].to_dict()
        row.update(
            {
                "target": target,
                "source_index": source_index,
                "copy_group": group_by_index[source_index],
                "exact_copy": "added_after_species_review",
                "teacher": -1,
                "top": -1,
            }
        )
        additions.append(row)

    if additions:
        table = pd.concat([table, pd.DataFrame(additions)], ignore_index=True)

    table = table[~table["source_index"].isin(DROP_INDEXES)].copy()

    # Одна и та же картинка не должна получать дополнительный вес из-за копий.
    table["copy_group"] = [group_by_index[int(i)] for i in table["source_index"]]
    table = table.sort_values("source_index").drop_duplicates("copy_group")
    table = table[
        ["file_name", "split", "source_index", "copy_group", "target"]
    ]
    table.to_csv(OUTPUT, index=False)

    print("saved", OUTPUT)
    print("rows", len(table), "groups", table["copy_group"].nunique())
    print("classes", table["target"].value_counts().sort_index().to_dict())
    print(pd.crosstab(table["split"], table["target"]))


if __name__ == "__main__":
    main()
