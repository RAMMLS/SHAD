from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
WILD = np.r_[np.arange(269, 276), np.arange(277, 281)]

MODELS = {
    "12.66": (RESEARCH / "score_12_66_weights.pt", 12.66),
    "13.63": (RESEARCH / "score_13_63_weights.pt", 13.63),
    "13.89": (RESEARCH / "score_13_89_weights.pt", 13.89),
    "13.75": (RESEARCH / "v4_final_full_weights.pt", 13.75),
    "13.98": (RESEARCH / "score_13_98_weights.pt", 13.98),
    "13.72": (RESEARCH / "score_13_72_weights.pt", 13.72),
}


def fixed_backbone_answers(raw):
    answer = {}
    for name, (path, _) in MODELS.items():
        if name == "13.75":
            answer[name] = np.load(TASK_ROOT / "work" / "v4_final_full_probs.npy").argmax(1)
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        direction = (state["fc.weight"][1] - state["fc.weight"][0]).numpy()
        shift = float(state["fc.bias"][1] - state["fc.bias"][0])
        answer[name] = (raw @ direction + shift > 0).astype(int)
    return answer


def add_table_slices(slices, path, prefix):
    table = pd.read_csv(path)
    if "target" not in table or "source_index" not in table:
        return
    index = table["source_index"].to_numpy()
    target = table["target"].to_numpy()
    slices[prefix] = (index, target)
    if "split" in table:
        for split in ("train", "val"):
            mask = table["split"].to_numpy() == split
            slices[f"{prefix}_{split}"] = (index[mask], target[mask])


def main():
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    raw = bundle["raw_features"]
    logits = bundle["logits"]
    answers = fixed_backbone_answers(raw)
    server = np.array([MODELS[name][1] for name in MODELS])

    slices = {}
    add_table_slices(slices, TASK_ROOT / "work" / "curated_manifest.csv", "curated")
    add_table_slices(slices, TASK_ROOT / "work" / "source_manifest.csv", "source")
    add_table_slices(slices, TASK_ROOT / "work" / "reviewed_manifest.csv", "reviewed")
    add_table_slices(slices, TASK_ROOT / "work" / "reviewed_manifest_v4.csv", "reviewed_v4")
    add_table_slices(slices, RESEARCH / "human_clean_manifest.csv", "human")
    add_table_slices(slices, RESEARCH / "clean_manifest.csv", "early_clean")
    add_table_slices(slices, TASK_ROOT / "work" / "semantic_clean_manifest.csv", "semantic")

    original = pd.read_csv(TASK_ROOT / "noisy_dogs" / "manifest.csv")
    old = original["label"].map({"domestic": 0, "wild": 1}).to_numpy()
    all_index = np.arange(len(original))
    slices["original"] = (all_index, old)
    slices["inverted_original"] = (all_index, 1 - old)

    probabilities = torch.from_numpy(logits).softmax(1).numpy()
    domestic = probabilities[:, 151:269].sum(1)
    wild = probabilities[:, WILD].sum(1)
    canine = domestic + wild
    confidence = np.maximum(domestic, wild) / np.maximum(canine, 1e-12)
    top = logits.argmax(1)
    top_canid = ((top >= 151) & (top < 276)) | ((top >= 277) & (top < 281))
    teacher = (wild > domestic).astype(int)
    for threshold in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5):
        mask = top_canid & (canine >= threshold)
        slices[f"center_canid_{threshold:g}"] = (all_index[mask], teacher[mask])
    for threshold in (0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
        mask = top_canid & (confidence >= threshold)
        slices[f"center_conf_{threshold:g}"] = (all_index[mask], teacher[mask])

    rows = []
    for slice_name, (index, target) in slices.items():
        if len(np.unique(target)) < 2:
            continue
        values = [f1_score(target, answers[name][index], average="macro") for name in MODELS]
        correlation = spearmanr(server, values).statistic
        best_local = list(MODELS)[int(np.argmax(values))]
        rows.append(
            {
                "slice": slice_name,
                "n": len(index),
                "spearman": correlation,
                "best_local": best_local,
                **{name: value for name, value in zip(MODELS, values)},
            }
        )

    frame = pd.DataFrame(rows).sort_values(["spearman", "n"], ascending=[False, False])
    output = RESEARCH / "server_model_ranking.csv"
    frame.to_csv(output, index=False)
    print(frame.to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
