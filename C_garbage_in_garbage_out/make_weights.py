from pathlib import Path
import shutil
import sys

import torch
from torch import nn
from torchvision import models


HERE = Path(__file__).resolve().parent
RESEARCH = HERE / "work" / "research"
OUTPUT = HERE / "weights.pt"

# Основная логика лежит рядом с результатами исследований. Так её проще
# запускать отдельно и не держать две разные версии сборки.
sys.path.insert(0, str(RESEARCH))
from build_grouped_final_candidate import main as build_candidate  # noqa: E402


def check_saved_weights():
    # Сервер создаёт точно такую же модель и загружает state_dict со strict=True.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    state = torch.load(OUTPUT, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    with torch.no_grad():
        answer = model(torch.zeros(1, 3, 224, 224))
    if answer.shape != (1, 2) or not torch.isfinite(answer).all():
        raise RuntimeError("Финальные веса не прошли проверку")


def main():
    # Backbone собран как усреднение мягких fine-tune запусков. Здесь
    # пересобираем регуляризованную голову по всей проверенной разметке.
    build_candidate()
    ready = RESEARCH / "grouped_final_candidate_weights.pt"
    shutil.copyfile(ready, OUTPUT)

    check_saved_weights()
    print(f"saved: {OUTPUT} ({OUTPUT.stat().st_size / 1024 / 1024:.1f} MiB)")


if __name__ == "__main__":
    main()
