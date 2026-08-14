from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
SEED = 20260720


def put_head(state, head):
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0]).float()
    state["fc.weight"] = torch.stack([-direction / 2, direction / 2])
    state["fc.bias"] = torch.stack([-shift / 2, shift / 2])


def f1_on(table, answers):
    indexes = table["source_index"].to_numpy()
    return f1_score(table["target"], answers[indexes], average="macro")


def main():
    views = np.load(RESEARCH / "base_14_16_views.npz")["features"]
    state = torch.load(
        RESEARCH / "score_14_16_weights.pt",
        map_location="cpu",
        weights_only=True,
    )
    direction = (state["fc.weight"][1] - state["fc.weight"][0]).numpy()
    shift = float(state["fc.bias"][1] - state["fc.bias"][0])
    base = (views[0] @ direction + shift > 0).astype(np.int64)

    source = pd.read_csv(TASK_ROOT / "work" / "source_manifest.csv")
    curated = pd.read_csv(TASK_ROOT / "work" / "curated_manifest.csv")
    source_val = source[source["split"] == "val"]
    curated_val = curated[curated["split"] == "val"]

    rows = []
    candidates = {}
    # Центр получает больший вес, остальные виды лишь выпрямляют границу.
    for c_value in (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01):
        for view_weight in (0.10, 0.20, 0.35, 0.50):
            for source_weight in (0.0, 0.05, 0.10, 0.20):
                x = np.concatenate([views[0], *views[1:]])
                y = np.tile(base, len(views))
                sample_weight = np.r_[
                    np.ones(len(base)),
                    np.full((len(views) - 1) * len(base), view_weight),
                ]

                if source_weight:
                    indexes = source["source_index"].to_numpy()
                    x = np.concatenate([x, views[0, indexes]])
                    y = np.r_[y, source["target"].to_numpy()]
                    sample_weight = np.r_[
                        sample_weight,
                        np.full(len(source), source_weight),
                    ]

                head = LinearSVC(
                    C=c_value,
                    class_weight={0: 1.0, 1: 1.0},
                    dual="auto",
                    max_iter=30_000,
                    random_state=SEED,
                ).fit(x, y, sample_weight=sample_weight)

                center_scores = head.decision_function(views[0])
                center = center_scores > 0
                view_agreement = np.mean(
                    [
                        (head.decision_function(features) > 0) == base
                        for features in views[1:]
                    ]
                )
                row = {
                    "c": c_value,
                    "view_weight": view_weight,
                    "source_weight": source_weight,
                    "changes": int((center != base).sum()),
                    "view_agreement": float(view_agreement),
                    "source_val": f1_on(source_val, center),
                    "curated_val": f1_on(curated_val, center),
                    "wild_count": int(center.sum()),
                    "margin_q01": float(np.quantile(np.abs(center_scores), 0.01)),
                }
                # Не покупаем устойчивость ценой десятков новых center-ответов.
                row["rank"] = (
                    row["view_agreement"]
                    + row["source_val"]
                    + row["curated_val"]
                    - row["changes"] * 0.0005
                )
                rows.append(row)
                candidates[(c_value, view_weight, source_weight)] = head

    frame = pd.DataFrame(rows).sort_values(
        ["rank", "changes", "margin_q01"], ascending=[False, True, False]
    )
    frame.to_csv(RESEARCH / "invariant_head_sweep.csv", index=False)
    print(frame.head(30).to_string(index=False), flush=True)

    safe = frame[(frame["changes"] <= 8) & (frame["curated_val"] >= 0.996)]
    if safe.empty:
        raise RuntimeError("no safe invariant head found")
    best = safe.iloc[0]
    key = (best["c"], best["view_weight"], best["source_weight"])
    head = candidates[key]
    ready = {name: value.detach().cpu().clone() for name, value in state.items()}
    put_head(ready, head)
    output = RESEARCH / "invariant_head_weights.pt"
    torch.save(ready, output)

    scores = head.decision_function(views[0])
    probabilities = np.empty((len(scores), 2), dtype=np.float32)
    probabilities[:, 1] = 1 / (1 + np.exp(-scores))
    probabilities[:, 0] = 1 - probabilities[:, 1]
    np.save(TASK_ROOT / "work" / "invariant_head_probs.npy", probabilities)
    print("selected", best.to_dict(), flush=True)
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
