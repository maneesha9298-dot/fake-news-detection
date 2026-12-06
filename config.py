"""Central configuration for the Fake News Detection project."""
from pathlib import Path

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT
OUTPUT_DIR = ROOT / "outputs"

# Default dataset. Replace with your own CSV (see data/README.md).
DATA_PATH = DATA_DIR / "news.csv"

# Column names expected in the CSV
TEXT_COLUMNS = ["title", "text"]   # combined into one document
LABEL_COLUMN = "label"             # 1 = FAKE, 0 = REAL

TEST_SIZE = 0.2
RANDOM_STATE = 42

# TF-IDF settings
MAX_FEATURES = 20000
NGRAM_RANGE = (1, 2)
MIN_DF = 2

MODEL_PATH = MODEL_DIR / "best_model.joblib"
LABEL_NAMES = {0: "REAL", 1: "FAKE"}
