"""Fully automated daily run: data -> lines -> props model -> edges -> outputs -> grading."""
import argparse, json, os, time
import joblib, numpy as np, pandas as pd
from src.config import DATA_DIR, MODEL_DIR, OUT_DIR, CURRENT_SEASON, DEFAULT_SEASON
from src.data import load_gamelogs
from src.features import build_features
from src.odds import load_odds, add_odds, to_abbr
from src.props import (STATS, QS, feats_for, add_stat_features, train_props, quantile_matrix,
                       prob_over_fn, prop_drivers, THRESH)
from src.explain import _phrase
from src import oddsapi
from src.edge import norm_name, pair_prices, evaluate
from src.grade import grade
from daily import candidates

MODEL_PATH = MODEL_DIR / "props_models.joblib"
MAX_MODEL_AGE_DAYS = 7

def training_frame(logs, seasons):
    odds = [o for o in (load_odds(s) for s in seasons) if o is not None]
    odds = pd.concat(odds) if odds else None
    return add_stat_features(add_odds(build_features(logs), odds))

def ensure_model(logs, seasons, force):
    old = (not MODEL_PATH.exists()) or (time.time() - MODEL_PATH.stat().st_mtime > MAX_MODEL_AGE_DAYS * 86400)
    if force or old:
        print("Training props models...")
        bundle, metrics = train_props(training_frame(logs, seasons))
        joblib.dump(bundle, MODEL_PATH)
        (OUT_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
        for s, m in metrics.items():
            print(s, {k: round(v, 3) for k, v in m.items()})
    return joblib.load(MODEL_PATH)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", default=[CURRENT_SEASON, DEFAULT_SEASON])
    ap.add_argument("--date", default=None)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--min-ev", type=float, default=0.04)
    ap.add_argument("--blend", type=float, default=0.5)
    a = ap.parse_args()
    date = pd.Timestamp(a.date) if a.date else pd.Timestamp.now(tz="US/Eastern").normalize().tz_localize(None)

    logs = pd.concat([load_gamelogs(s, refresh=(i == 0 and not a.no_refresh)) for i, s in enumerate(a.seasons)],
                     ignore_index=True)
    logs["GAME_ID"] = logs.GAME_ID.astype(str)
    (OUT_DIR / "history").mkdir(exist_ok=True)
    summ = grade(logs, OUT_DIR / "history", OUT_DIR)
    if summ:
        print("Tracker:", summ)

    bundle = ensure_model(logs, a.seasons, a.retrain)

    events = oddsapi.get_events_and_lines(date)
    if not events:
        print(f"No games found for {date.date()}."); return
    slate = pd.DataFrame([r for e in events for r in (
        dict(team=to_abbr(e["home"]), opp=to_abbr(e["away"]), home=1),
        dict(team=to_abbr(e["away"]), opp=to_abbr(e["home"]), home=0))])
    props = oddsapi.fetch_props(events, STATS)
    if props.empty:
        print("No player props posted yet."); return
    has_line = set(props.player_key)

    cand, _ = candidates(logs, slate, date, None)
    cand["player_key"] = cand.PLAYER_NAME.map(norm_name)
    posted_team = cand.groupby("TEAM").player_key.apply(lambda s: s.isin(has_line).sum())
    inferred_out = cand[(cand.AVG_MIN >= 15) & (~cand.player_key.isin(has_line)) & (cand.TEAM.map(posted_team) >= 5)]
    cand = cand.drop(inferred_out.index)
    print(f"{len(events)} games, {len(cand)} players in pool, {len(inferred_out)} rotation players inferred out (no props posted)")

    ph = pd.DataFrame({"GAME_ID": "TONIGHT_" + cand.apply(lambda r: "_".join(sorted([r.TEAM, r.OPP_T])), axis=1),
                       "TEAM_ABBREVIATION": cand.TEAM, "PLAYER_ID": cand.PLAYER_ID, "PLAYER_NAME": cand.PLAYER_NAME,
                       "GAME_DATE": date,
                       "MATCHUP": np.where(cand.HOME_T == 1, cand.TEAM + " vs. " + cand.OPP_T, cand.TEAM + " @ " + cand.OPP_T)})
    ph["HOME"] = (~ph.MATCHUP.str.contains("@")).astype(int)
    ph["OPP"] = ph.MATCHUP.str[-3:]
    logs["IS_TONIGHT"] = False
    ph["IS_TONIGHT"] = True
    allrows = pd.concat([logs, ph], ignore_index=True)
    odds = [o for o in (load_odds(s) for s in a.seasons + ["today"]) if o is not None]
    odds = pd.concat(odds).drop_duplicates(["GAME_DATE", "TEAM_ABBREVIATION"], keep="last")
    feats = add_stat_features(add_odds(build_features(allrows), odds))
    X = feats[feats.IS_TONIGHT].copy().reset_index(drop=True)
    X["player_key"] = X.PLAYER_NAME.map(norm_name)

    pred, drv = {}, {}
    for s in STATS:
        cols = feats_for(s)
        ok = X[cols].drop(columns=[c for c in cols if c in ["TEAM_SPREAD", "GAME_TOTAL", "TEAM_IMPLIED", "ABS_SPREAD"]]).notna().all(axis=1)
        Xs = X[ok]
        Q = quantile_matrix(bundle["stats"][s]["models"], Xs[cols])
        D = prop_drivers(bundle, s, Xs)
        for i, idx in enumerate(Xs.index):
            pred[(X.player_key[idx], s)] = Q[i]
            drv[(X.player_key[idx], s)] = D.loc[idx]

    pairs = pair_prices(props)
    ev = evaluate(pairs, prob_over_fn(pred), blend=a.blend)
    ev = ev.sort_values("ev", ascending=False).drop_duplicates(["player_key", "stat"])
    ev = ev[ev.ev >= a.min_ev].copy()
    info = X.set_index("player_key")[["PLAYER_NAME", "TEAM_ABBREVIATION", "OPP", "HOME", "GAME_TOTAL", "TEAM_SPREAD", "ABS_N", "ABS_MIN"]]
    info = info[~info.index.duplicated()]

    def why(r):
        q = pred[(r.player_key, r.stat)]
        row = info.loc[r.player_key].copy()
        d = drv[(r.player_key, r.stat)]
        bits = []
        sign = 1 if r.side == "Over" else -1
        for g, v in sorted(d.items(), key=lambda t: -abs(t[1])):
            if abs(v) >= THRESH[r.stat]:
                row["d"] = v
                bits.append("{} ({:+.1f})".format(_phrase(g, row), v))
        bits = bits[:2]
        t = "{} {} {}: model median {:.1f} (80% range {:.0f}-{:.0f}) vs line {}. ".format(
            r.player, r.side, r.stat, q[5], q[1], q[9], r.line)
        t += "Model {:.0%}, market no-vig {:.0%}, blended {:.0%}; EV {:+.1%} at {:+.0f} ({}). ".format(
            r.p_model_side, r.p_fair_side, r.p_blend_side, r.ev, r.price, r.book)
        t += ("Key factors: " + "; ".join(bits) + ".") if bits else "No strong situational factor."
        return t
    ev["why"] = ev.apply(why, axis=1)
    ev["game_date"] = date
    ev["team"] = ev.player_key.map(info.TEAM_ABBREVIATION)
    ev["opp"] = ev.player_key.map(info.OPP)
    keep = ["game_date", "player", "player_key", "team", "opp", "stat", "side", "line", "price", "book",
            "p_model_side", "p_fair_side", "p_blend_side", "ev", "why"]
    out = ev[keep].round(3)
    out.to_csv(OUT_DIR / "props_latest.csv", index=False)
    out.to_csv(OUT_DIR / "history" / f"props_{date.date()}.csv", index=False)
    out.to_json(OUT_DIR / "props_latest.json", orient="records", indent=2, date_format="iso")
    md = [f"# Prop leans for {date.date()}\n", "_For information and entertainment only. Not betting advice._\n"]
    md += [f"**{r.player}** ({r.team} vs {r.opp}) - {r.why}\n" for r in out.head(15).itertuples()]
    (OUT_DIR / "props_latest.md").write_text("\n".join(md))
    print(f"{len(out)} leans saved. Top:")
    for r in out.head(5).itertuples():
        print(" -", r.why)

if __name__ == "__main__":
    main()
