from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"

MODELS = {
    "12.66": (TASK_ROOT / "work" / "score_12_66_exact_probs.npy", 12.66),
    "13.63": (TASK_ROOT / "work" / "score_13_63_exact_probs.npy", 13.63),
    "13.89": (TASK_ROOT / "work" / "score_13_89_exact_probs.npy", 13.89),
    "13.75": (TASK_ROOT / "work" / "v4_final_full_probs.npy", 13.75),
    "13.98_a": (TASK_ROOT / "work" / "curated_candidate_probs.npy", 13.98),
    "13.72": (TASK_ROOT / "work" / "multiview_candidate_checked_probs.npy", 13.72),
    "13.98_b": (TASK_ROOT / "work" / "attempt_7_probs.npy", 13.98),
    "13.88": (TASK_ROOT / "work" / "attempt_8_probs.npy", 13.88),
    "14.08": (TASK_ROOT / "work" / "grouped_candidate_probs.npy", 14.08),
    "14.16": (TASK_ROOT / "work" / "grouped_final_candidate_probs.npy", 14.16),
}


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    top_groups = bundle["logits"][indexes].argmax(1)
    answers = {
        name: np.load(path).argmax(1)[indexes] for name, (path, _) in MODELS.items()
    }
    server = np.array([score for _, score in MODELS.values()])

    rows = []
    for seed in range(40):
        folds = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=20260720 + seed
        ).split(indexes, targets, top_groups)
        for fold, (_, check_index) in enumerate(folds):
            local = np.array(
                [
                    f1_score(targets[check_index], answer[check_index], average="macro")
                    for answer in answers.values()
                ]
            )
            pearson = float(np.corrcoef(server, local)[0, 1])
            spearman = float(
                pd.Series(server).corr(pd.Series(local), method="spearman")
            )
            rows.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "n": len(check_index),
                    "wild": int(targets[check_index].sum()),
                    "groups": len(set(top_groups[check_index])),
                    "pearson": pearson,
                    "spearman": spearman,
                    **{name: score for name, score in zip(MODELS, local)},
                }
            )

    frame = pd.DataFrame(rows).sort_values(
        ["spearman", "pearson"], ascending=False
    )
    frame.to_csv(RESEARCH / "server_subtype_folds.csv", index=False)
    print(frame.head(30).to_string(index=False))
    print("mean correlations", frame[["pearson", "spearman"]].mean().to_dict())
    print("positive folds", int((frame["spearman"] >= 0.7).sum()), "of", len(frame))


if __name__ == "__main__":
    main()
