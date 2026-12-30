import os
import numpy as np
import pandas as pd
import requests
from .config import DATA_DIR
from .edge import norm_name

BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba"

def fetch_json(path, **params):
    params["apiKey"] = os.environ["ODDS_API_KEY"]
    r = requests.get(BASE + path, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def eastern_date(ts):
    return pd.Timestamp(ts).tz_convert("US/Eastern").tz_localize(None).normalize()

def get_events_and_lines(date):
    games = fetch_json("/odds", regions="us", markets="spreads,totals", oddsFormat="american")
    events, rows = [], []
    for g in games:
        if eastern_date(g["commence_time"]) != date:
            continue
        sp, tot = [], []
        for b in g.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m["outcomes"]:
                    if m["key"] == "spreads" and o["name"] == g["home_team"]:
                        sp.append(o["point"])
                    if m["key"] == "totals" and o["name"] == "Over":
                        tot.append(o["point"])
        events.append({"id": g["id"], "home": g["home_team"], "away": g["away_team"]})
        if sp and tot:
            rows.append(dict(game_date=date, home_team=g["home_team"], away_team=g["away_team"],
                             spread_home=float(np.median(sp)), total=float(np.median(tot))))
    pd.DataFrame(rows).to_csv(DATA_DIR / "odds_today.csv", index=False)
    return events

def fetch_props(events, markets):
    rows = []
    for e in events:
        data = fetch_json(f"/events/{e['id']}/odds", regions="us", markets=",".join(markets.values()), oddsFormat="american")
        for b in data.get("bookmakers", []):
            for m in b.get("markets", []):
                stat = next((k for k, v in markets.items() if v == m["key"]), None)
                for o in m["outcomes"]:
                    rows.append(dict(event_id=e["id"], book=b["key"], stat=stat, player=o["description"],
                                     player_key=norm_name(o["description"]), side=o["name"],
                                     line=o["point"], price=o["price"]))
    return pd.DataFrame(rows)
