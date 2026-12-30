import argparse, datetime as dt
import joblib, numpy as np, pandas as pd
from src.config import DATA_DIR, MODEL_DIR, OUT_DIR, CURRENT_SEASON, DEFAULT_SEASON
from src.data import load_gamelogs
from src.features import build_features
from src.odds import load_odds, add_odds
from src.explain import predict, drivers, why_text

def get_slate(date, slate_path):
    if slate_path:
        s = pd.read_csv(slate_path)
        return s[["team", "opp", "home"]]
    from nba_api.stats.endpoints import scoreboardv2
    from nba_api.stats.static import teams
    ab = {t["id"]: t["abbreviation"] for t in teams.get_teams()}
    gh = scoreboardv2.ScoreboardV2(game_date=date.strftime("%m/%d/%Y")).game_header.get_data_frame()
    rows = []
    for r in gh.itertuples():
        h, a = ab[r.HOME_TEAM_ID], ab[r.VISITOR_TEAM_ID]
        rows += [dict(team=h, opp=a, home=1), dict(team=a, opp=h, home=0)]
    return pd.DataFrame(rows)

def candidates(logs, slate, date, injuries):
    last = logs.sort_values("GAME_DATE").groupby("PLAYER_ID").tail(10)
    stats = last.groupby("PLAYER_ID").agg(PLAYER_NAME=("PLAYER_NAME", "last"), TEAM=("TEAM_ABBREVIATION", "last"),
                                          LAST=("GAME_DATE", "max"), AVG_MIN=("MIN", "mean")).reset_index()
    stats = stats[((date - stats.LAST).dt.days <= 21) & (stats.AVG_MIN >= 10)]
    out, flags = [], {}
    for s in slate.itertuples():
        t = stats[stats.TEAM == s.team].copy()
        t["OPP_T"], t["HOME_T"] = s.opp, s.home
        out.append(t)
    c = pd.concat(out)
    status = {}
    if injuries is not None:
        injuries["k"] = injuries.player.str.lower().str.strip()
        status = dict(zip(injuries.k, injuries.status.str.lower().str.strip()))
    c["STATUS"] = c.PLAYER_NAME.str.lower().map(status).fillna("active")
    removed = c[c.STATUS.isin(["out", "doubtful"])]
    return c[~c.STATUS.isin(["out", "doubtful"])], removed

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", default=[CURRENT_SEASON, DEFAULT_SEASON])
    ap.add_argument("--date", default=None)
    ap.add_argument("--slate", default=None)
    ap.add_argument("--no-refresh", action="store_true")
    a = ap.parse_args()
    date = pd.Timestamp(a.date) if a.date else pd.Timestamp.now(tz="US/Eastern").normalize().tz_localize(None)

    bundle = joblib.load(MODEL_DIR / "dfs_models.joblib")
    if "medians" not in bundle:
        raise SystemExit("Saved model is old. Run python run_train.py again first.")

    logs = pd.concat([load_gamelogs(s, refresh=(i == 0 and not a.no_refresh)) for i, s in enumerate(a.seasons)])
    logs["GAME_ID"] = logs.GAME_ID.astype(str)
    slate = get_slate(date, a.slate)
    if slate.empty:
        raise SystemExit(f"No games found for {date.date()}.")
    inj_p = DATA_DIR / "injuries.csv"
    injuries = pd.read_csv(inj_p) if inj_p.exists() else None
    cand, removed = candidates(logs, slate, date, injuries)
    print(f"{len(slate)//2} games, {len(cand)} players projected, {len(removed)} ruled out")

    ph = pd.DataFrame({"GAME_ID": "TONIGHT_" + cand.apply(lambda r: "_".join(sorted([r.TEAM, r.OPP_T])), axis=1),
                       "TEAM_ABBREVIATION": cand.TEAM, "PLAYER_ID": cand.PLAYER_ID, "PLAYER_NAME": cand.PLAYER_NAME,
                       "GAME_DATE": date,
                       "MATCHUP": np.where(cand.HOME_T == 1, cand.TEAM + " vs. " + cand.OPP_T, cand.TEAM + " @ " + cand.OPP_T)})
    ph["HOME"] = (~ph.MATCHUP.str.contains("@")).astype(int)
    ph["OPP"] = ph.MATCHUP.str[-3:]
    logs["IS_TONIGHT"] = False
    ph["IS_TONIGHT"] = True
    allrows = pd.concat([logs, ph], ignore_index=True)

    feats = build_features(allrows)
    odds = [o for o in [load_odds(s) for s in a.seasons + ["today"]] if o is not None]
    odds = pd.concat(odds).drop_duplicates(["GAME_DATE", "TEAM_ABBREVIATION"], keep="last") if odds else None
    feats = add_odds(feats, odds)
    X = feats[feats.IS_TONIGHT].copy()
    core = [f for f in bundle["feats"] if f not in ["TEAM_SPREAD", "GAME_TOTAL", "TEAM_IMPLIED", "ABS_SPREAD"]]
    bad = X[core].isna().any(axis=1)
    if bad.any():
        print("Skipped (not enough history):", ", ".join(X[bad].PLAYER_NAME))
    X = X[~bad].reset_index(drop=True)
    print(f"Betting lines found for {X.GAME_TOTAL.notna().mean():.0%} of players")

    proj, lo, hi, pmin = predict(bundle, X)
    X["PROJ"], X["FLOOR"], X["CEIL"], X["PRED_MIN"] = proj, lo, hi, pmin
    drv = drivers(bundle, X, proj)
    X = X.join(drv.add_prefix("d_"))

    sal_p = DATA_DIR / "salaries.csv"
    if sal_p.exists():
        s = pd.read_csv(sal_p)
        s = s.rename(columns={"Name": "PLAYER_NAME", "Salary": "SALARY"})
        s["k"] = s.PLAYER_NAME.str.lower().str.strip()
        X["k"] = X.PLAYER_NAME.str.lower().str.strip()
        X = X.merge(s[["k", "SALARY"]].drop_duplicates("k"), on="k", how="left")
        ok = X.SALARY.notna()
        print(f"Salaries matched for {ok.sum()} of {len(X)} players")
        X["VALUE"] = X.PROJ / (X.SALARY / 1000)
        fit = np.polyfit(X.SALARY[ok], X.PROJ[ok], 1)
        X["EDGE"] = X.PROJ - np.polyval(fit, X.SALARY)
    else:
        X["SALARY"] = np.nan; X["VALUE"] = np.nan; X["EDGE"] = np.nan
        print("No data/salaries.csv found - ranking by projection only.")

    def why(r):
        t = why_text(r, pd.Series({g: r["d_" + g] for g in drv.columns}))
        t += " Range {:.0f}-{:.0f}.".format(r.FLOOR, r.CEIL)
        if pd.notna(r.SALARY):
            t += " ${:,.0f}: {:.1f} pts per $1k, {:+.1f} vs a typical player at this salary.".format(r.SALARY, r.VALUE, r.EDGE)
        if r.STATUS != "active":
            t += " Status: " + r.STATUS + "."
        return t
    X = X.merge(cand[["PLAYER_ID", "STATUS"]], on="PLAYER_ID", how="left")
    X["WHY"] = X.apply(why, axis=1)
    sortcol = "EDGE" if X.EDGE.notna().any() else "PROJ"
    X = X.sort_values(sortcol, ascending=False)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    keep = ["PLAYER_NAME", "TEAM_ABBREVIATION", "OPP", "HOME", "PRED_MIN", "PROJ", "FLOOR", "CEIL", "SALARY", "VALUE", "EDGE", "STATUS"] + \
           [c for c in X.columns if c.startswith("d_")] + ["WHY"]
    out = X[keep].round(2)
    csv_p = OUT_DIR / f"projections_{date.date()}_{stamp}.csv"
    out.to_csv(csv_p, index=False)
    md = [f"# Top plays for {date.date()} (generated {stamp})\n"]
    for r in out.head(15).itertuples():
        md.append(f"**{r.PLAYER_NAME}** ({r.TEAM_ABBREVIATION} {'vs' if r.HOME else '@'} {r.OPP}) - {r.WHY}\n")
    (OUT_DIR / f"picks_{date.date()}_{stamp}.md").write_text("\n".join(md))
    print(f"\nSaved {csv_p.name}\n")
    for r in out.head(10).itertuples():
        print(f"{r.PLAYER_NAME}: {r.WHY}\n")
