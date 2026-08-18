from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "sample_accidents.csv"
MODEL_DIR = ROOT / "models" / "diagbert"

BASE_MODEL = "klue/bert-base"
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
SEED = 42
VAL_RATIO = 0.2


def build_input_text(accident_type_code: str, description: str) -> str:
    code = str(accident_type_code).strip()
    text = str(description).strip()
    return f"[사고유형:{code}] {text}"
