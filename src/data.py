import time
import pandas as pd
from .config import ROOT, DATA_DIR

SHARED_DIR = ROOT / "nba_data"

def load_gamelogs(season, refresh=False, retries=3):
    name = f"gamelogs_{season}.csv"
    path = DATA_DIR / name
    if not refresh and not path.exists() and (SHARED_DIR / name).exists():
        path = SHARED_DIR / name
    if path.exists() and not refresh:
        df = pd.read_csv(path, parse_dates=["GAME_DATE"])
    else:
        from nba_api.stats.endpoints import leaguegamelog
        last = None
        for i in range(retries):
            try:
                df = leaguegamelog.LeagueGameLog(
                    season=season, player_or_team_abbreviation="P", timeout=60
                ).get_data_frames()[0]
                break
            except Exception as e:
                last = e
                time.sleep(3 * (i + 1))
        else:
            raise RuntimeError(f"NBA data download failed: {last}")
        df.to_csv(DATA_DIR / name, index=False)
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["HOME"] = (~df["MATCHUP"].str.contains("@")).astype(int)
    df["OPP"] = df["MATCHUP"].str[-3:]
    return df
