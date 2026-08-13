from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from search_semantic_blend import evaluate_scheme, honest_predictions, prepare_data_folds


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720
WILD_INDEX = np.r_[np.arange(269, 276), np.arange(277, 281)]


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    source = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    raw_all = bundle["raw_features"]
    logits_all = bundle["logits"]
    domestic = torch.logsumexp(torch.from_numpy(logits_all[:, 151:269]), dim=1).numpy()
    wild = torch.logsumexp(torch.from_numpy(logits_all[:, WILD_INDEX]), dim=1).numpy()
    soft_target = np.tanh((wild - domestic) / 2)
    source_index = source["source_index"].to_numpy()
    teacher_head = Ridge(alpha=100.0).fit(raw_all[source_index], soft_target[source_index])

    indexes = table["source_index"].to_numpy()
    raw = raw_all[indexes]
    logits = logits_all[indexes]
    targets = table["target"].to_numpy()
    semantic = teacher_head.predict(raw)
    top = logits.argmax(1)
    second = table["source_second"].to_numpy()
    is_train = table["split"].to_numpy() == "train"
    schemes = {
        "random": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw, targets)),
        "top": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(raw, targets, top)),
        "second": list(
            StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(raw, targets, second)
        ),
    }
    inner = list(
        StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw[is_train], targets[is_train])
    )

    rows = []
    for data_c in (0.0003, 0.001, 0.003, 0.01):
        for wild_weight in (0.5, 0.75, 1.0, 1.5, 2.0, 2.5):
            prepared = {
                name: prepare_data_folds(raw, targets, folds, data_c, wild_weight)
                for name, folds in schemes.items()
            }
            train_prepared = prepare_data_folds(
                raw[is_train], targets[is_train], inner, data_c, wild_weight
            )
            for semantic_weight in np.linspace(0.5, 1.0, 21):
                row = {
                    "data_c": data_c,
                    "wild_weight": wild_weight,
                    "semantic_weight": semantic_weight,
                }
                for name in schemes:
                    overall, worst, mean = evaluate_scheme(
                        targets, prepared[name], semantic, semantic_weight
                    )
                    row[f"{name}_f1"] = overall
                    row[f"{name}_worst"] = worst
                    row[f"{name}_mean"] = mean

                train_answers, _, train_cuts = honest_predictions(
                    targets[is_train], train_prepared, semantic[is_train], semantic_weight
                )
                # Здесь val используется только как дополнительный сигнал устойчивости.
                row["train_oof"] = f1_score(targets[is_train], train_answers, average="macro")
                row["cut_spread"] = float(np.ptp(train_cuts))
                rows.append(row)

    frame = pd.DataFrame(rows)
    frame["rank"] = (
        2 * frame["top_f1"] + frame["top_worst"] + frame["second_f1"]
        + frame["random_f1"] + frame["train_oof"] - 0.02 * frame["cut_spread"]
    )
    frame = frame.sort_values("rank", ascending=False)
    output = TASK_ROOT / "work" / "research" / "distilled_blend_sweep.csv"
    frame.to_csv(output, index=False)
    print(frame.head(60).to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
