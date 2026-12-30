import argparse
import pandas as pd
from src.config import DEFAULT_SEASON
from src.data import load_gamelogs
from src.features import build_features
from src.odds import load_odds, add_odds
from src.model import train_eval

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", nargs="+", default=[DEFAULT_SEASON])
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    raw = pd.concat([load_gamelogs(s, refresh=a.refresh) for s in a.season], ignore_index=True)
    raw["GAME_ID"] = raw.GAME_ID.astype(str)
    print(f"Loaded {len(raw):,} player-games, {raw.PLAYER_ID.nunique()} players")
    odds = [o for o in (load_odds(s) for s in a.season) if o is not None]
    odds = pd.concat(odds) if odds else None
    feats = add_odds(build_features(raw), odds)
    print(f"Rows with betting lines: {feats.GAME_TOTAL.notna().mean():.1%}")
    _, m = train_eval(feats)
    for k, v in m.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
    ok = m["model_rotation_mae"] < m["baseline_rotation_mae"]
    print("Model beats baseline on rotation players" if ok else "Model does NOT beat baseline on rotation players")
