"""Converts a downloaded odds file into data/odds_<season>.csv.
Usage: python prepare_odds.py path/to/raw.csv --season 2025-26
Edit COLMAP below if the script says it cannot find your columns."""
import argparse, sys
import pandas as pd
from src.config import DATA_DIR

COLMAP = {
    "game_date": ["game_date", "date", "commence_time", "start_time"],
    "home_team": ["home_team", "home", "team_home"],
    "away_team": ["away_team", "away", "visitor", "team_away"],
    "spread_home": ["spread_home", "home_spread", "spread", "closing_spread"],
    "total": ["total", "over_under", "totals", "closing_total", "ou"],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--season", default="2025-26")
    a = ap.parse_args()
    raw = pd.read_csv(a.raw)
    lower = {c.lower(): c for c in raw.columns}
    pick, missing = {}, []
    for k, opts in COLMAP.items():
        hit = next((lower[o] for o in opts if o in lower), None)
        (pick.__setitem__(k, hit) if hit else missing.append(k))
    if missing:
        print("Could not find columns for:", missing)
        print("Your file has these columns:", list(raw.columns))
        sys.exit(1)
    out = raw[[pick[k] for k in COLMAP]].copy()
    out.columns = list(COLMAP)
    out["game_date"] = pd.to_datetime(out.game_date, utc=True, errors="coerce").dt.tz_convert("US/Eastern").dt.tz_localize(None).dt.normalize()
    out = out.dropna()
    out.to_csv(DATA_DIR / f"odds_{a.season}.csv", index=False)
    print(f"Saved {len(out)} games to data/odds_{a.season}.csv")
    print(out.head())
