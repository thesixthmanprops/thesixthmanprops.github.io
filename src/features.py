import pandas as pd

BASE_FEATS = ["FP_r5", "FP_r10", "FP_ewm", "FP_season", "MIN_r5", "MIN_r10", "MIN_ewm",
              "MIN_season", "FGA_r5", "FGA_ewm", "PTS_ewm", "FP_std10", "GP_prior",
              "REST", "B2B", "HOME", "OPP_FP_ALLOWED", "ABS_MIN", "ABS_FP", "ABS_N"]
ODDS_FEATS = ["TEAM_SPREAD", "GAME_TOTAL", "TEAM_IMPLIED", "ABS_SPREAD"]
FEATS = BASE_FEATS + ODDS_FEATS

def dk_points(d):
    base = d.PTS + 1.25 * d.REB + 1.5 * d.AST + 2 * d.STL + 2 * d.BLK - 0.5 * d.TOV + 0.5 * d.FG3M
    cats = (d[["PTS", "REB", "AST", "STL", "BLK"]] >= 10).sum(axis=1)
    return base + 1.5 * (cats >= 2) + 3.0 * (cats >= 3)

def add_absences(df, min_cutoff=15, stale_days=60):
    """For each team-game, sum the typical minutes/fantasy points of rotation players
    who were on the team before but did not play. Uses only information from earlier games."""
    df = df.copy()
    g = df.groupby("PLAYER_ID")
    df["_min_incl"] = g["MIN"].transform(lambda x: x.ewm(span=8, min_periods=1).mean())
    df["_fp_incl"] = g["FP"].transform(lambda x: x.ewm(span=8, min_periods=1).mean())
    out = {}
    state = {}
    games = (df[["GAME_ID", "TEAM_ABBREVIATION", "GAME_DATE"]].drop_duplicates()
             .sort_values("GAME_DATE"))
    by_game = {k: v for k, v in df.groupby(["GAME_ID", "TEAM_ABBREVIATION"])}
    for gid, team, date in games.itertuples(index=False):
        rows = by_game[(gid, team)]
        present = set(rows.PLAYER_ID)
        roster = state.setdefault(team, {})
        am = af = an = 0
        for pid, (last_date, m, f) in roster.items():
            if pid in present or m < min_cutoff or (date - last_date).days > stale_days:
                continue
            am += m; af += f; an += 1
        out[(gid, team)] = (am, af, an)
        for r in rows.itertuples():
            for t, ros in state.items():
                if t != team:
                    ros.pop(r.PLAYER_ID, None)
            roster[r.PLAYER_ID] = (date, r._min_incl if hasattr(r, "_min_incl") else rows.loc[r.Index, "_min_incl"],
                                   rows.loc[r.Index, "_fp_incl"])
    keys = list(zip(df.GAME_ID, df.TEAM_ABBREVIATION))
    df["ABS_MIN"] = [out[k][0] for k in keys]
    df["ABS_FP"] = [out[k][1] for k in keys]
    df["ABS_N"] = [out[k][2] for k in keys]
    return df.drop(columns=["_min_incl", "_fp_incl"])

def build_features(df):
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).copy()
    df["FP"] = dk_points(df)
    g = df.groupby("PLAYER_ID")
    for col in ["FP", "MIN", "FGA", "PTS"]:
        sg = g[col].shift(1).groupby(df.PLAYER_ID)
        df[f"{col}_r5"] = sg.transform(lambda x: x.rolling(5, min_periods=2).mean())
        df[f"{col}_r10"] = sg.transform(lambda x: x.rolling(10, min_periods=3).mean())
        df[f"{col}_ewm"] = sg.transform(lambda x: x.ewm(span=8, min_periods=2).mean())
    for col in ["FP", "MIN"]:
        df[f"{col}_season"] = g[col].shift(1).groupby(df.PLAYER_ID).transform(lambda x: x.expanding(min_periods=3).mean())
    df["FP_std10"] = g["FP"].shift(1).groupby(df.PLAYER_ID).transform(lambda x: x.rolling(10, min_periods=3).std())
    df["GP_prior"] = g.cumcount()
    df["REST"] = g["GAME_DATE"].diff().dt.days.clip(upper=7).fillna(7)
    df["B2B"] = (df.REST <= 1).astype(int)
    opp = df.groupby(["OPP", "GAME_DATE"], as_index=False)["FP"].sum().sort_values(["OPP", "GAME_DATE"])
    opp["OPP_FP_ALLOWED"] = opp.groupby("OPP")["FP"].transform(lambda x: x.shift(1).rolling(10, min_periods=3).mean())
    df = df.merge(opp[["OPP", "GAME_DATE", "OPP_FP_ALLOWED"]], on=["OPP", "GAME_DATE"], how="left")
    return add_absences(df)
