import numpy as np
import pandas as pd

FORM_MAP = {"FP_r5": "FP_season", "FP_r10": "FP_season", "FP_ewm": "FP_season",
            "MIN_r5": "MIN_season", "MIN_r10": "MIN_season", "MIN_ewm": "MIN_season"}
SITUATION = {
    "game environment": ["TEAM_SPREAD", "GAME_TOTAL", "TEAM_IMPLIED", "ABS_SPREAD"],
    "teammate absences": ["ABS_MIN", "ABS_FP", "ABS_N"],
    "matchup": ["OPP_FP_ALLOWED"],
    "rest and venue": ["REST", "B2B", "HOME"],
}
ZERO_NEUTRAL = {"ABS_MIN", "ABS_FP", "ABS_N", "B2B"}

def predict(bundle, X):
    X = X[bundle["feats"]].copy()
    X["PRED_MIN"] = bundle["min"].predict(X[bundle["feats"]])
    cols = bundle["cols"]
    return (bundle["mid"].predict(X[cols]), bundle["lo"].predict(X[cols]),
            bundle["hi"].predict(X[cols]), X["PRED_MIN"].values)

def _neutral(bundle, X, group):
    Z = X[bundle["feats"]].copy()
    if group == "recent form":
        for c, s in FORM_MAP.items():
            Z[c] = X[s]
        return Z
    for c in SITUATION[group]:
        if c in ZERO_NEUTRAL:
            Z[c] = 0.0
        else:
            med = bundle["medians"].get(c, np.nan)
            Z[c] = np.where(X[c].isna() | np.isnan(med), X[c], med)
    return Z

def drivers(bundle, X, base_proj):
    out = {}
    for g in ["recent form"] + list(SITUATION):
        out[g] = base_proj - predict(bundle, _neutral(bundle, X, g))[0]
    return pd.DataFrame(out, index=X.index)

def _phrase(g, r):
    if g == "recent form":
        return "recent form is running {} his season average".format("above" if r.d > 0 else "below")
    if g == "game environment":
        return "game environment (total {:.0f}, spread {:+.1f})".format(r.GAME_TOTAL, r.TEAM_SPREAD)
    if g == "teammate absences":
        return "{} rotation teammate(s) out (about {:.0f} typical minutes to absorb)".format(int(r.ABS_N), r.ABS_MIN)
    if g == "matchup":
        return "opponent has been giving up {} fantasy points".format("a lot of" if r.d > 0 else "few")
    return "rest and venue"

def why_text(row, drv, thresh=0.75):
    pos = [(g, v) for g, v in drv.items() if v >= thresh]
    neg = [(g, v) for g, v in drv.items() if v <= -thresh]
    pos = sorted(pos, key=lambda t: -t[1])[:2]
    neg = sorted(neg, key=lambda t: t[1])[:1]
    def mk(lst):
        parts = []
        for g, v in lst:
            r = row.copy(); r["d"] = v
            parts.append("{} ({:+.1f})".format(_phrase(g, r), v))
        return parts
    up = "; ".join(mk(pos)) or "no strong situational boost"
    txt = "Projected {:.1f} fantasy pts in ~{:.0f} min. Boosts: {}.".format(row.PROJ, row.PRED_MIN, up)
    if neg:
        txt += " Drags: " + "; ".join(mk(neg)) + "."
    return txt
