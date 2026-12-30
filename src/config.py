from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
for _d in (DATA_DIR, MODEL_DIR, OUT_DIR):
    _d.mkdir(exist_ok=True)
DEFAULT_SEASON = "2025-26"
CURRENT_SEASON = "2026-27"
TEST_FRAC = 0.2
