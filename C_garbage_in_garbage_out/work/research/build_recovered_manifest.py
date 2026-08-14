from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from build_grouped_candidate import checked_labels


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
OUTPUT = RESEARCH / "recovered_manifest.csv"


# Здесь только просмотренные конфликты двух моделей. Кабан, олень и ягнёнок
# намеренно не перечислены: в обучение они не нужны.
MANUAL_LABELS = {
    748: 0,
    1763: 0,
    2414: 0,
    2508: 0,
    2789: 0,
    3267: 0,
    4013: 1,
    4062: 0,
}


def teacher_labels(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(1, keepdims=True)
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, 269:276].sum(1) + probabilities[:, 277:281].sum(1)
    return (wild > domestic).astype(np.int64)


def main():
    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    archive = pd.read_csv(RESEARCH / "archive_order.csv").rename(
        columns={"i": "source_index"}
    )
    archive = archive.set_index("source_index")
    indexes, targets = checked_labels()
    labels = {int(index): int(target) for index, target in zip(indexes, targets)}
    sources = {int(index): "human" for index in indexes}

    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    teacher = teacher_labels(bundle["logits"])
    current = np.load(TASK_ROOT / "work" / "grouped_final_candidate_probs.npy").argmax(1)

    for index in range(len(original)):
        if index in labels or not bool(archive.loc[index, "can"]):
            continue
        if teacher[index] == current[index]:
            labels[index] = int(teacher[index])
            sources[index] = "consensus"

    for index, target in MANUAL_LABELS.items():
        labels[index] = target
        sources[index] = "manual"

    recovered_indexes = np.array(sorted(labels), dtype=np.int64)
    table = original.iloc[recovered_indexes].copy()
    table["source_index"] = recovered_indexes
    table["target"] = [labels[int(index)] for index in recovered_indexes]
    table["label_source"] = [sources[int(index)] for index in recovered_indexes]
    table.to_csv(OUTPUT, index=False)

    print("rows", len(table))
    print("classes", table["target"].value_counts().sort_index().to_dict())
    print("sources", table["label_source"].value_counts().to_dict())
    print(pd.crosstab(table["split"], [table["target"], table["label_source"]]))
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
