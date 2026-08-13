from pathlib import Path

import numpy as np
import torch
from sklearn.svm import LinearSVC

from build_grouped_candidate import checked_labels


TASK_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = TASK_ROOT / "work" / "research"
OUTPUT = RESEARCH / "grouped_final_candidate_weights.pt"
SEED = 20260720

# Alpha=0.5 был лучшим и по среднему качеству, и по худшим групповым фолдам.
BACKBONE = RESEARCH / "grouped_final_soup_0.50.pt"
FEATURES = RESEARCH / "grouped_final_soup_0.50_features.npy"
C_VALUE = 0.001
WILD_WEIGHT = 0.75
CUTOFF = -0.1548317256187772


def main():
    indexes, targets = checked_labels()
    features = np.load(FEATURES)
    head = LinearSVC(
        C=C_VALUE,
        class_weight={0: 1.0, 1: WILD_WEIGHT},
        dual="auto",
        max_iter=20_000,
        random_state=SEED,
    ).fit(features, targets)

    state = torch.load(BACKBONE, map_location="cpu", weights_only=True)
    state = {name: value.detach().cpu().clone() for name, value in state.items()}
    direction = torch.from_numpy(head.coef_[0]).float()
    shift = torch.tensor(head.intercept_[0] - CUTOFF).float()
    state["fc.weight"][0].copy_(-direction / 2)
    state["fc.weight"][1].copy_(direction / 2)
    state["fc.bias"][0].copy_(-shift / 2)
    state["fc.bias"][1].copy_(shift / 2)
    torch.save(state, OUTPUT)

    answers = head.decision_function(features) > CUTOFF
    print("checked rows:", len(indexes))
    print("checked prediction counts:", np.bincount(answers, minlength=2).tolist())
    print("saved:", OUTPUT)


if __name__ == "__main__":
    main()
