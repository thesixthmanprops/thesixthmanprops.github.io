import pandas as pd
from .config import DATA_DIR

TEAM_ABBR = {
    "atlanta hawks": "ATL", "boston celtics": "BOS", "brooklyn nets": "BKN", "charlotte hornets": "CHA",
    "chicago bulls": "CHI", "cleveland cavaliers": "CLE", "dallas mavericks": "DAL", "denver nuggets": "DEN",
    "detroit pistons": "DET", "golden state warriors": "GSW", "houston rockets": "HOU", "indiana pacers": "IND",
    "la clippers": "LAC", "los angeles clippers": "LAC", "los angeles lakers": "LAL", "la lakers": "LAL",
    "memphis grizzlies": "MEM", "miami heat": "MIA", "milwaukee bucks": "MIL", "minnesota timberwolves": "MIN",
    "new orleans pelicans": "NOP", "new york knicks": "NYK", "oklahoma city thunder": "OKC",
    "orlando magic": "ORL", "philadelphia 76ers": "PHI", "phoenix suns": "PHX", "portland trail blazers": "POR",
    "sacramento kings": "SAC", "san antonio spurs": "SAS", "toronto raptors": "TOR", "utah jazz": "UTA",
    "washington wizards": "WAS",
}
ALIASES = {"BRK": "BKN", "CHO": "CHA", "PHO": "PHX", "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
ODDS_FEATS = ["TEAM_SPREAD", "GAME_TOTAL", "TEAM_IMPLIED", "ABS_SPREAD"]

def to_abbr(x):
    s = str(x).strip()
    if s.lower() in TEAM_ABBR:
        return TEAM_ABBR[s.lower()]
    s = s.upper()
    return ALIASES.get(s, s)

def load_odds(season):
    """Reads data/odds_<season>.csv with columns: game_date, home_team, away_team, spread_home, total.
    spread_home is negative when the home team is favored. Returns None if the file does not exist."""
    path = DATA_DIR / f"odds_{season}.csv"
    if not path.exists():
        return None
    o = pd.read_csv(path, parse_dates=["game_date"])
    o["home"] = o.home_team.map(to_abbr)
    o["away"] = o.away_team.map(to_abbr)
    h = pd.DataFrame({"GAME_DATE": o.game_date, "TEAM_ABBREVIATION": o.home,
                      "TEAM_SPREAD": o.spread_home, "GAME_TOTAL": o.total})
    a = pd.DataFrame({"GAME_DATE": o.game_date, "TEAM_ABBREVIATION": o.away,
                      "TEAM_SPREAD": -o.spread_home, "GAME_TOTAL": o.total})
    long = pd.concat([h, a]).drop_duplicates(["GAME_DATE", "TEAM_ABBREVIATION"])
    return long

def add_odds(df, odds):
    df = df.copy()
    if odds is None:
        for c in ODDS_FEATS:
            df[c] = float("nan")
        return df
    df = df.merge(odds, on=["GAME_DATE", "TEAM_ABBREVIATION"], how="left")
    df["TEAM_IMPLIED"] = df.GAME_TOTAL / 2 - df.TEAM_SPREAD / 2
    df["ABS_SPREAD"] = df.TEAM_SPREAD.abs()
    return df
