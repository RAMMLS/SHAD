# Offline Intent Classification

This repository contains a compact PyTorch text classifier for a student debugging contest. It recognizes three support intents from `data/intents.csv`:

- `ask_deadline` (label `0`)
- `report_bug` (label `1`)
- `request_mentor` (label `2`)

The pipeline uses a standard-library regex tokenizer, a vocabulary built from the training split, dynamic per-batch padding, and a one-layer bidirectional GRU:

`Embedding(64) -> BiGRU(hidden=64) -> Linear(128, 3)`

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

The data is bundled with the repository and no downloads, network calls, or external tokenizer packages are used. Training is CPU-only and configured for five epochs.

## Project layout

- `dataset/`: tokenization, vocabulary, CSV parsing, splitting, and dynamic batching.
- `models/`: base model abstractions and the bidirectional GRU.
- `engine/`: training and validation loops.
- `utils/`: reporting metrics and console logging.

The validation metric is macro F1 because the labels are intentionally imbalanced.
