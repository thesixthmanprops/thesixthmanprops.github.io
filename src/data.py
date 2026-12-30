import time
import pandas as pd
from .config import DATA_DIR

def load_gamelogs(season, refresh=False, retries=3):
    path = DATA_DIR / f"gamelogs_{season}.csv"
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
        df.to_csv(path, index=False)
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["HOME"] = (~df["MATCHUP"].str.contains("@")).astype(int)
    df["OPP"] = df["MATCHUP"].str[-3:]
    return df
