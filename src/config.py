from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.resolve()
DATA_DIR = ROOT_DIR / "data/food-101"
SAVE_MODEL_DIR = ROOT_DIR / "models"

BATCH_SIZE = 32
IMAGE_SIZE = 224