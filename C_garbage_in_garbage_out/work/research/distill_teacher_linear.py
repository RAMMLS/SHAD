from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720
WILD_INDEX = np.r_[np.arange(269, 276), np.arange(277, 281)]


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


def calibrated_score(targets, scores, folds):
    answers = np.zeros(len(targets), dtype=int)
    parts = []
    for fit, check in folds:
        _, cut = best_cut(targets[fit], scores[fit])
        answers[check] = scores[check] > cut
        parts.append(f1_score(targets[check], answers[check], average="macro"))
    return f1_score(targets, answers, average="macro"), min(parts), np.mean(parts)


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    raw_all = bundle["raw_features"]
    logits_all = bundle["logits"]
    domestic = torch.logsumexp(torch.from_numpy(logits_all[:, 151:269]), dim=1).numpy()
    wild = torch.logsumexp(torch.from_numpy(logits_all[:, WILD_INDEX]), dim=1).numpy()
    teacher = wild - domestic

    indexes = table["source_index"].to_numpy()
    raw = raw_all[indexes]
    targets = table["target"].to_numpy()
    top = logits_all[indexes].argmax(1)
    second = table["source_second"].to_numpy()
    is_train = table["split"].to_numpy() == "train"
    top_is_canid = ((logits_all.argmax(1) >= 151) & (logits_all.argmax(1) < 276)) | (
        (logits_all.argmax(1) >= 277) & (logits_all.argmax(1) < 281)
    )

    schemes = {
        "random": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw, targets)),
        "top": list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(raw, targets, top)),
        "second": list(
            StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(raw, targets, second)
        ),
    }

    sources = {
        "all": np.ones(len(raw_all), dtype=bool),
        "canid": top_is_canid,
        "source": np.zeros(len(raw_all), dtype=bool),
    }
    sources["source"][pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv")["source_index"]] = True

    rows = []
    for source_name, fit_mask in sources.items():
        for target_name in ("raw", "clip3", "clip5", "tanh"):
            fit_target = teacher.copy()
            if target_name == "clip3":
                fit_target = np.clip(fit_target, -3, 3)
            elif target_name == "clip5":
                fit_target = np.clip(fit_target, -5, 5)
            elif target_name == "tanh":
                fit_target = np.tanh(fit_target / 2)
            for alpha in (0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10_000.0):
                model = Ridge(alpha=alpha).fit(raw_all[fit_mask], fit_target[fit_mask])
                scores = model.predict(raw)
                row = {
                    "source": source_name,
                    "target": target_name,
                    "alpha": alpha,
                    "teacher_r2": model.score(raw_all[fit_mask], fit_target[fit_mask]),
                }
                for name, folds in schemes.items():
                    overall, worst, mean = calibrated_score(targets, scores, folds)
                    row[f"{name}_f1"] = overall
                    row[f"{name}_worst"] = worst
                    row[f"{name}_mean"] = mean
                _, cut = best_cut(targets[is_train], scores[is_train])
                row["val_f1"] = f1_score(targets[~is_train], scores[~is_train] > cut, average="macro")
                rows.append(row)

    frame = pd.DataFrame(rows)
    frame["rank"] = (
        2 * frame["top_f1"] + frame["top_worst"] + frame["second_f1"]
        + frame["random_f1"] + frame["val_f1"]
    )
    frame = frame.sort_values("rank", ascending=False)
    output = TASK_ROOT / "work" / "research" / "teacher_distillation.csv"
    frame.to_csv(output, index=False)
    print(frame.head(50).to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
