from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720
WILD = np.r_[np.arange(269, 276), np.arange(277, 281)]


def best_cut(targets, scores):
    order = np.argsort(scores)[::-1]
    truth = targets[order]
    values = scores[order]
    total_0 = int((targets == 0).sum())
    total_1 = len(targets) - total_0
    tp_1 = fp_1 = 0
    best = (0.0, float(values[0] + 1))

    for place, target in enumerate(truth):
        if target == 1:
            tp_1 += 1
        else:
            fp_1 += 1
        if place + 1 < len(truth) and values[place + 1] == values[place]:
            continue
        fn_1 = total_1 - tp_1
        tp_0 = total_0 - fp_1
        f1_1 = 2 * tp_1 / max(2 * tp_1 + fp_1 + fn_1, 1)
        f1_0 = 2 * tp_0 / max(2 * tp_0 + fn_1 + fp_1, 1)
        score = (f1_0 + f1_1) / 2
        cut = values[place] - 1 if place + 1 == len(truth) else (values[place] + values[place + 1]) / 2
        if score > best[0]:
            best = score, float(cut)
    return best


def fit_head(all_x, soft_y, label_x, label_y, alpha, label_weight, label_scale):
    # ImageNet-смысл держит направление, а ручные метки только поправляют сложные случаи.
    joined_x = np.concatenate([all_x, label_x])
    joined_y = np.concatenate([soft_y, (label_y * 2 - 1) * label_scale])
    weights = np.concatenate(
        [np.ones(len(all_x)), np.full(len(label_x), label_weight)]
    )
    return Ridge(alpha=alpha).fit(joined_x, joined_y, sample_weight=weights)


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    source = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    all_x = bundle["raw_features"]
    logits = bundle["logits"]

    domestic = torch.logsumexp(torch.from_numpy(logits[:, 151:269]), dim=1).numpy()
    wild = torch.logsumexp(torch.from_numpy(logits[:, WILD]), dim=1).numpy()
    soft_y = np.tanh((wild - domestic) / 2)
    source_index = source["source_index"].to_numpy()
    teacher_x = all_x[source_index]
    teacher_y = soft_y[source_index]

    indexes = table["source_index"].to_numpy()
    x = all_x[indexes]
    y = table["target"].to_numpy()
    top = logits[indexes].argmax(1)
    second = table["source_second"].to_numpy()
    folds = {
        "random": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y)),
        "top": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(x, y, top)),
        "second": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(x, y, second)),
    }

    rows = []
    for alpha in (30.0, 100.0, 300.0):
        for label_weight in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
            for label_scale in (0.5, 1.0, 2.0):
                row = {
                    "alpha": alpha,
                    "label_weight": label_weight,
                    "label_scale": label_scale,
                }
                for name, parts in folds.items():
                    answers = np.zeros(len(y), dtype=int)
                    part_scores = []
                    for fit, check in parts:
                        head = fit_head(
                            teacher_x,
                            teacher_y,
                            x[fit],
                            y[fit],
                            alpha,
                            label_weight,
                            label_scale,
                        )
                        fit_scores = head.predict(x[fit])
                        check_scores = head.predict(x[check])
                        _, cut = best_cut(y[fit], fit_scores)
                        answers[check] = check_scores > cut
                        part_scores.append(f1_score(y[check], answers[check], average="macro"))
                    row[f"{name}_f1"] = f1_score(y, answers, average="macro")
                    row[f"{name}_worst"] = min(part_scores)
                rows.append(row)

    frame = pd.DataFrame(rows)
    frame["rank"] = (
        2 * frame["top_f1"]
        + frame["top_worst"]
        + frame["second_f1"]
        + frame["second_worst"]
        + frame["random_f1"]
    )
    frame = frame.sort_values("rank", ascending=False)
    output = TASK_ROOT / "work" / "research" / "semantic_correction_sweep.csv"
    frame.to_csv(output, index=False)
    print(frame.head(50).to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
