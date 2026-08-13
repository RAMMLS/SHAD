from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC
from torchvision import models
from torchvision.models import ResNet18_Weights


TASK_ROOT = Path(__file__).resolve().parents[2]
SEED = 20260720
CANID = np.r_[np.arange(151, 276), np.arange(277, 281)]
CANID_TARGET = np.r_[np.zeros(118, dtype=int), np.ones(11, dtype=int)]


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


def make_model(kind, strength, wild_weight):
    weights = {0: 1.0, 1: wild_weight}
    if kind == "svm":
        return LinearSVC(
            C=strength,
            class_weight=weights,
            dual=False,
            max_iter=20_000,
            random_state=SEED,
        )
    if kind == "logistic":
        return LogisticRegression(
            C=strength,
            class_weight=weights,
            solver="liblinear",
            max_iter=10_000,
            random_state=SEED,
        )
    return RidgeClassifier(alpha=strength, class_weight=weights)


def splitters(targets, top_groups, second_groups):
    return {
        "random": list(
            StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                np.zeros(len(targets)), targets
            )
        ),
        "top": list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                np.zeros(len(targets)), targets, top_groups
            )
        ),
        "second": list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                np.zeros(len(targets)), targets, second_groups
            )
        ),
    }


def oof_scores(features, targets, folds, recipe):
    scores = np.zeros(len(targets), dtype=np.float64)
    fold_id = np.zeros(len(targets), dtype=int)
    for number, (fit_index, check_index) in enumerate(folds):
        model = make_model(*recipe).fit(features[fit_index], targets[fit_index])
        scores[check_index] = model.decision_function(features[check_index])
        fold_id[check_index] = number
    score, cut = best_cut(targets, scores)
    fold_f1 = [
        f1_score(targets[fold_id == number], scores[fold_id == number] > cut, average="macro")
        for number in range(5)
    ]
    return scores, score, cut, fold_f1


def fixed_val(features, targets, is_train, recipe):
    x_train = features[is_train]
    y_train = targets[is_train]
    inner = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(x_train, y_train)
    )
    inner_scores, _, cut, _ = oof_scores(x_train, y_train, inner, recipe)
    model = make_model(*recipe).fit(x_train, y_train)
    val_scores = model.decision_function(features[~is_train])
    return f1_score(targets[~is_train], val_scores > cut, average="macro"), cut


def prototype_directions():
    imagenet = models.resnet18(weights=ResNet18_Weights.DEFAULT).fc
    weight = imagenet.weight.detach().numpy()[CANID]
    bias = imagenet.bias.detach().numpy()[CANID]
    rows = []

    mean_direction = weight[CANID_TARGET == 1].mean(0) - weight[CANID_TARGET == 0].mean(0)
    mean_shift = bias[CANID_TARGET == 1].mean() - bias[CANID_TARGET == 0].mean()
    rows.append(("proto_mean", mean_direction, mean_shift))

    for kind in ("svm", "logistic"):
        for strength in (0.001, 0.01, 0.1, 1.0):
            model = make_model(kind, strength, 118 / 11).fit(weight, CANID_TARGET)
            rows.append((f"proto_{kind}_{strength:g}", model.coef_[0], model.intercept_[0]))
    return rows


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    all_raw = bundle["raw_features"]
    all_logits = bundle["logits"]
    indexes = table["source_index"].to_numpy()
    raw = all_raw[indexes]
    logits = all_logits[indexes][:, CANID]
    targets = table["target"].to_numpy()
    top_groups = all_logits[indexes].argmax(1)
    second_groups = table["source_second"].to_numpy()
    is_train = table["split"].to_numpy() == "train"
    folds = splitters(targets, top_groups, second_groups)

    recipes = []
    for kind in ("svm", "logistic"):
        for strength in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1):
            for wild_weight in (0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0):
                recipes.append((kind, strength, wild_weight))
    for strength in (0.1, 1.0, 10.0, 100.0, 1000.0):
        for wild_weight in (0.75, 1.0, 1.5, 2.0, 2.5):
            recipes.append(("ridge", strength, wild_weight))

    results = []
    cache = {}
    for space_name, features in (("raw", raw), ("logits", logits)):
        for recipe in recipes:
            key = (space_name, *recipe)
            row = {"space": space_name, "kind": recipe[0], "strength": recipe[1], "wild_weight": recipe[2]}
            for split_name, split in folds.items():
                scores, score, cut, fold_f1 = oof_scores(features, targets, split, recipe)
                cache[(key, split_name)] = scores
                row[f"{split_name}_f1"] = score
                row[f"{split_name}_worst"] = min(fold_f1)
                row[f"{split_name}_cut"] = cut
            row["val_f1"], row["val_cut"] = fixed_val(features, targets, is_train, recipe)
            results.append(row)

    frame = pd.DataFrame(results)
    frame["rank_score"] = (
        frame["val_f1"]
        + frame["random_f1"]
        + frame["top_f1"]
        + frame["second_f1"]
        + frame["top_worst"]
        + frame["second_worst"]
    )
    frame = frame.sort_values("rank_score", ascending=False)
    frame.to_csv(TASK_ROOT / "work" / "research" / "subtype_head_sweep.csv", index=False)
    print("best learned heads")
    print(frame.head(30).to_string(index=False))

    print("\nprototype heads")
    for name, direction, shift in prototype_directions():
        scores = raw @ direction + shift
        row = [name]
        for split_name, split in folds.items():
            # Прототип не обучается на картинках, но порог выбираем только по fit части каждого фолда.
            answers = np.zeros(len(targets), dtype=int)
            fold_values = []
            for fit_index, check_index in split:
                _, cut = best_cut(targets[fit_index], scores[fit_index])
                answers[check_index] = scores[check_index] > cut
                fold_values.append(f1_score(targets[check_index], answers[check_index], average="macro"))
            row.extend([f1_score(targets, answers, average="macro"), min(fold_values)])
        _, cut = best_cut(targets[is_train], scores[is_train])
        val_f1 = f1_score(targets[~is_train], scores[~is_train] > cut, average="macro")
        print(row, "val", val_f1)


if __name__ == "__main__":
    main()
