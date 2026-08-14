from pathlib import Path
import shutil

import torch
from torch import nn
from torchvision import models


HERE = Path(__file__).resolve().parent
RESEARCH = HERE / "work" / "research"
OUTPUT = HERE / "weights.pt"
READY = RESEARCH / "contrastive_refit_weights.pt"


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
    # Исследовательские скрипты уже выбрали contrastive backbone и новую голову.
    # Здесь только готовим ровно тот файл, который нужно отправить.
    shutil.copyfile(READY, OUTPUT)

    check_saved_weights()
    print(f"saved: {OUTPUT} ({OUTPUT.stat().st_size / 1024 / 1024:.1f} MiB)")


if __name__ == "__main__":
    main()
