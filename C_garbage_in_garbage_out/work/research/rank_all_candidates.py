from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"


def load_slice(path):
    table = pd.read_csv(path)
    return table["source_index"].to_numpy(), table["target"].to_numpy()


def main():
    raw = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")["raw_features"]
    curated = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    slices = {
        "curated": (curated["source_index"].to_numpy(), curated["target"].to_numpy()),
        "curated_train": load_slice(TASK_ROOT / "work" / "curated_manifest.csv"),
        "human": load_slice(RESEARCH / "human_clean_manifest.csv"),
        "reviewed": load_slice(TASK_ROOT / "work" / "reviewed_manifest.csv"),
        "source": load_slice(TASK_ROOT / "work" / "source_manifest.csv"),
    }
    train_mask = curated["split"].to_numpy() == "train"
    slices["curated_train"] = (
        curated.loc[train_mask, "source_index"].to_numpy(),
        curated.loc[train_mask, "target"].to_numpy(),
    )
    slices["curated_val"] = (
        curated.loc[~train_mask, "source_index"].to_numpy(),
        curated.loc[~train_mask, "target"].to_numpy(),
    )

    rows = []
    reference = torch.load(RESEARCH / "score_13_98_weights.pt", map_location="cpu", weights_only=True)
    for path in sorted(RESEARCH.glob("*weights.pt")):
        state = torch.load(path, map_location="cpu", weights_only=True)
        # Дообученные backbone здесь нельзя честно оценить сохранёнными baseline-признаками.
        if any(not torch.equal(state[key], reference[key]) for key in state if not key.startswith("fc.")):
            continue
        direction = (state["fc.weight"][1] - state["fc.weight"][0]).numpy()
        shift = float(state["fc.bias"][1] - state["fc.bias"][0])
        score = raw @ direction + shift
        row = {
            "candidate": path.stem,
            "wild_count": int((score > 0).sum()),
            "direction_norm": float(np.linalg.norm(direction)),
        }
        for name, (index, target) in slices.items():
            row[name] = f1_score(target, score[index] > 0, average="macro")
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values(
        ["curated", "human", "reviewed", "curated_val"], ascending=False
    )
    output = RESEARCH / "all_candidate_ranking.csv"
    frame.to_csv(output, index=False)
    print(frame.to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
