from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.svm import LinearSVC


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
OUTPUT = RESEARCH / "grouped_final_candidate_weights.pt"
SEED = 20260720

# К старой стабильной модели добавляем только 40% запуска на восстановленных
# кадрах. Эта доля лучше всего держит незнакомые визуальные подгруппы.
BACKBONE = RESEARCH / "recovered_final_soup_0.40.pt"
FEATURES = RESEARCH / "recovered_final_soup_0.40_features.npy"
C_VALUE = 0.003
WILD_WEIGHT = 0.75
CUTOFF = -0.14259307603405645


def main():
    table = pd.read_csv(RESEARCH / "recovered_manifest.csv")
    indexes = table["source_index"].to_numpy()
    targets = table["target"].to_numpy()
    features = np.load(FEATURES)
    head = LinearSVC(
        C=C_VALUE,
        class_weight={0: 1.0, 1: WILD_WEIGHT},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features[indexes], targets)

    state = torch.load(BACKBONE, map_location="cpu", weights_only=True)
    state = {name: value.detach().cpu().clone() for name, value in state.items()}
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - CUTOFF).float()
    state["fc.weight"][0].copy_(-direction / 2)
    state["fc.weight"][1].copy_(direction / 2)
    state["fc.bias"][0].copy_(-shift / 2)
    state["fc.bias"][1].copy_(shift / 2)
    torch.save(state, OUTPUT)

    answers = head.decision_function(features[indexes]) > CUTOFF
    print("recovered rows:", len(indexes))
    print("recovered prediction counts:", np.bincount(answers, minlength=2).tolist())
    print("saved:", OUTPUT)


if __name__ == "__main__":
    main()
