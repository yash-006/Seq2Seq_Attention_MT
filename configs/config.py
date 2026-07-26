from pathlib import Path
import torch

# ==========================
# Project Directories
# ==========================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TOKENIZER_DIR = DATA_DIR / "tokenizer"

CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
SAVED_MODEL_DIR = ROOT_DIR / "saved_models"
RESULT_DIR = ROOT_DIR / "results"
LOG_DIR = ROOT_DIR / "logs"

# ==========================
# Device
# ==========================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# Dataset
# ==========================

SOURCE_LANGUAGE = "en"
TARGET_LANGUAGE = "fr"

MAX_LENGTH = 30

DATASET_NAME = "tatoeba"
DATASET_CONFIG = None

TRAIN_SPLIT = 0.80
VALID_SPLIT = 0.10
TEST_SPLIT = 0.10

# ==========================
# Model
# ==========================

EMBEDDING_DIM = 256

ENCODER_HIDDEN_DIM = 512
DECODER_HIDDEN_DIM = 512

NUM_LAYERS = 2
DROPOUT = 0.3

# ==========================
# Training
# ==========================

BATCH_SIZE = 64

NUM_EPOCHS = 15

LEARNING_RATE = 0.001

TEACHER_FORCING_RATIO = 0.5

CLIP = 1.0

SEED = 42

# ==========================
# Tokenizer
# ==========================

VOCAB_SIZE = 8000

CHARACTER_COVERAGE = 1.0

MODEL_TYPE = "bpe"

SOURCE_TOKENIZER_PREFIX = TOKENIZER_DIR / "source"
TARGET_TOKENIZER_PREFIX = TOKENIZER_DIR / "target"

# ==========================
# File Paths
# ==========================

TRAIN_FILE = PROCESSED_DATA_DIR / "train.csv"
VALID_FILE = PROCESSED_DATA_DIR / "valid.csv"
TEST_FILE = PROCESSED_DATA_DIR / "test.csv"

BEST_MODEL_PATH = SAVED_MODEL_DIR / "best_model.pt"
LAST_CHECKPOINT_PATH = CHECKPOINT_DIR / "last_checkpoint.pt"
HISTORY_PATH = LOG_DIR / "history.json"

# ==========================
# Beam Search
# ==========================

BEAM_SIZE = 3

# ==========================
# Create Required Directories
# ==========================

for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    TOKENIZER_DIR,
    CHECKPOINT_DIR,
    SAVED_MODEL_DIR,
    RESULT_DIR,
    LOG_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)