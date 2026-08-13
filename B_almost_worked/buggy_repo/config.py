"""Runtime configuration for the intent-classification experiment."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "intents.csv"
SEED = 42
BATCH_SIZE = 64
EPOCHS = 5
LR = 0.003
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
NUM_CLASSES = 3
VALIDATION_FRACTION = 0.2
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
