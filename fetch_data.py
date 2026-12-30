"""Run on your own computer (not GitHub): downloads NBA game logs into nba_data/ so the cloud run can read them."""
import shutil
from src.config import DATA_DIR, CURRENT_SEASON, DEFAULT_SEASON
from src.data import load_gamelogs, SHARED_DIR

SHARED_DIR.mkdir(exist_ok=True)
for i, season in enumerate([CURRENT_SEASON, DEFAULT_SEASON]):
    name = f"gamelogs_{season}.csv"
    refresh = i == 0 or not (SHARED_DIR / name).exists()
    df = load_gamelogs(season, refresh=refresh, retries=5)
    if (DATA_DIR / name).exists():
        shutil.copy(DATA_DIR / name, SHARED_DIR / name)
    print(season, len(df), "rows, latest game", df.GAME_DATE.max().date())
