from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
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
        row = (score, -abs(cut), float(cut))
        if row[:2] > best[:2]:
            best = row
    return best[0], best[2]


def data_model(features, targets, c=0.001, wild_weight=0.5):
    return LinearSVC(
        C=c,
        class_weight={0: 1.0, 1: wild_weight},
        dual=False,
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)


def prototype_model(strength):
    imagenet = models.resnet18(weights=ResNet18_Weights.DEFAULT).fc
    weight = imagenet.weight.detach().numpy()[CANID]
    model = LinearSVC(
        C=strength,
        class_weight="balanced",
        dual=False,
        max_iter=20_000,
        random_state=SEED,
    ).fit(weight, CANID_TARGET)
    return model.coef_[0], model.intercept_[0]


def teacher_scores(logits):
    domestic = torch.logsumexp(torch.from_numpy(logits[:, 151:269]), dim=1).numpy()
    wild_index = np.r_[np.arange(269, 276), np.arange(277, 281)]
    wild = torch.logsumexp(torch.from_numpy(logits[:, wild_index]), dim=1).numpy()
    return wild - domestic


def prepare_data_folds(raw, targets, folds, c, wild_weight):
    prepared = []
    for fit_index, check_index in folds:
        model = data_model(raw[fit_index], targets[fit_index], c, wild_weight)
        prepared.append(
            (
                fit_index,
                check_index,
                model.decision_function(raw[fit_index]),
                model.decision_function(raw[check_index]),
            )
        )
    return prepared


def honest_predictions(targets, prepared, proto_scores, alpha):
    answers = np.zeros(len(targets), dtype=int)
    scores_out = np.zeros(len(targets), dtype=np.float64)
    cuts = []
    for fit_index, check_index, data_fit, data_check in prepared:
        data_scale = max(data_fit.std(), 1e-8)
        proto_scale = max(proto_scores[fit_index].std(), 1e-8)
        fit_scores = (1 - alpha) * data_fit / data_scale + alpha * proto_scores[fit_index] / proto_scale
        check_scores = (1 - alpha) * data_check / data_scale + alpha * proto_scores[check_index] / proto_scale
        _, cut = best_cut(targets[fit_index], fit_scores)
        answers[check_index] = check_scores > cut
        scores_out[check_index] = check_scores
        cuts.append(cut)
    return answers, scores_out, cuts


def evaluate_scheme(targets, prepared, proto_scores, alpha):
    answers, _, _ = honest_predictions(targets, prepared, proto_scores, alpha)
    values = [
        f1_score(targets[check], answers[check], average="macro")
        for _, check, _, _ in prepared
    ]
    return f1_score(targets, answers, average="macro"), min(values), np.mean(values)


def main():
    table = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    bundle = np.load(TASK_ROOT / "work" / "baseline_semantics.npz")
    indexes = table["source_index"].to_numpy()
    raw = bundle["raw_features"][indexes]
    logits = bundle["logits"][indexes]
    targets = table["target"].to_numpy()
    top = logits.argmax(1)
    second = table["source_second"].to_numpy()
    is_train = table["split"].to_numpy() == "train"

    schemes = {
        "random": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw, targets)),
        "top": list(
            StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(raw, targets, top)
        ),
        "second": list(
            StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(raw, targets, second)
        ),
    }

    # Нелинейный ImageNet-учитель нужен только как верхняя оценка: в один fc его не упаковать.
    teacher = teacher_scores(logits)
    print("teacher upper bound")
    for name, folds in schemes.items():
        answers = np.zeros(len(targets), dtype=int)
        parts = []
        for fit, check in folds:
            _, cut = best_cut(targets[fit], teacher[fit])
            answers[check] = teacher[check] > cut
            parts.append(f1_score(targets[check], answers[check], average="macro"))
        print(name, f1_score(targets, answers, average="macro"), min(parts), parts)

    rows = []
    prepared_cache = {}
    val_cache = {}
    inner_train_folds = list(
        StratifiedKFold(5, shuffle=True, random_state=SEED).split(
            raw[is_train], targets[is_train]
        )
    )
    for data_c in (0.0003, 0.001, 0.003):
        for wild_weight in (0.5, 1.0, 2.5):
            recipe = (data_c, wild_weight)
            for name, fold_set in schemes.items():
                prepared_cache[(recipe, name)] = prepare_data_folds(
                    raw, targets, fold_set, data_c, wild_weight
                )
            train_prepared = prepare_data_folds(
                raw[is_train], targets[is_train], inner_train_folds, data_c, wild_weight
            )
            final_model = data_model(raw[is_train], targets[is_train], data_c, wild_weight)
            val_cache[recipe] = (
                train_prepared,
                final_model.decision_function(raw[is_train]),
                final_model.decision_function(raw[~is_train]),
            )

    for proto_c in (0.1, 0.3, 1.0, 3.0):
        direction, shift = prototype_model(proto_c)
        proto = raw @ direction + shift
        for data_c in (0.0003, 0.001, 0.003):
            for wild_weight in (0.5, 1.0, 2.5):
                for alpha in np.linspace(0, 1, 11):
                    row = {
                        "proto_c": proto_c,
                        "data_c": data_c,
                        "wild_weight": wild_weight,
                        "alpha": alpha,
                    }
                    recipe = (data_c, wild_weight)
                    for name in schemes:
                        overall, worst, mean = evaluate_scheme(
                            targets, prepared_cache[(recipe, name)], proto, alpha
                        )
                        row[f"{name}_f1"] = overall
                        row[f"{name}_worst"] = worst
                        row[f"{name}_mean"] = mean

                    # Старый фиксированный val тоже считаем без подбора порога на нём.
                    train_prepared, data_fit, data_val = val_cache[recipe]
                    _, train_scores, _ = honest_predictions(
                        targets[is_train], train_prepared, proto[is_train], alpha
                    )
                    data_scale = max(data_fit.std(), 1e-8)
                    proto_scale = max(proto[is_train].std(), 1e-8)
                    val_score = (1 - alpha) * data_val / data_scale + alpha * proto[~is_train] / proto_scale
                    _, cut = best_cut(targets[is_train], train_scores)
                    row["val_f1"] = f1_score(targets[~is_train], val_score > cut, average="macro")
                    rows.append(row)

    frame = pd.DataFrame(rows)
    frame["rank"] = (
        2 * frame["top_f1"]
        + frame["top_worst"]
        + frame["second_f1"]
        + frame["random_f1"]
        + frame["val_f1"]
    )
    frame = frame.sort_values("rank", ascending=False)
    output = TASK_ROOT / "work" / "research" / "semantic_blend_sweep.csv"
    frame.to_csv(output, index=False)
    print("\nbest blends")
    print(frame.head(50).to_string(index=False))
    print("saved", output)


if __name__ == "__main__":
    main()
