import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from .config import TEST_FRAC
from .features import ODDS_FEATS
from .explain import SITUATION, ZERO_NEUTRAL

STATS = {"PTS": "player_points", "REB": "player_rebounds", "AST": "player_assists", "FG3M": "player_threes"}
QS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SHARED = ["MIN_r5", "MIN_r10", "MIN_ewm", "MIN_season", "GP_prior", "REST", "B2B", "HOME", "OPP_FP_ALLOWED",
          "ABS_MIN", "ABS_FP", "ABS_N"] + ODDS_FEATS
THRESH = {"PTS": 0.75, "REB": 0.4, "AST": 0.4, "FG3M": 0.2}

def stat_cols(s):
    return [f"S_{s}_{k}" for k in ["r5", "r10", "ewm", "season", "std10"]]

def feats_for(s):
    return SHARED + stat_cols(s)

def add_stat_features(df):
    df = df.copy()
    pid = df.PLAYER_ID
    for s in STATS:
        sh = df.groupby("PLAYER_ID")[s].shift(1).groupby(pid)
        df[f"S_{s}_r5"] = sh.transform(lambda x: x.rolling(5, min_periods=2).mean())
        df[f"S_{s}_r10"] = sh.transform(lambda x: x.rolling(10, min_periods=3).mean())
        df[f"S_{s}_ewm"] = sh.transform(lambda x: x.ewm(span=8, min_periods=2).mean())
        df[f"S_{s}_season"] = sh.transform(lambda x: x.expanding(min_periods=3).mean())
        df[f"S_{s}_std10"] = sh.transform(lambda x: x.rolling(10, min_periods=3).std())
    return df

def _model(q):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=150, learning_rate=0.06,
                                         max_depth=4, random_state=0)

def quantile_matrix(models, X):
    return np.sort(np.column_stack([models[q].predict(X) for q in QS]), axis=1)

def p_over(qrow, line):
    """P(stat > line) from the quantile curve, clipped so the model never claims more than 85% confidence."""
    cdf = np.interp(line, qrow, QS, left=0.0, right=1.0)
    return float(np.clip(1 - cdf, 0.15, 0.85))

def train_props(df):
    bundle, metrics = {"stats": {}}, {}
    core = [f for f in SHARED if f not in ODDS_FEATS]
    for s in STATS:
        cols = feats_for(s)
        d = df.dropna(subset=core + stat_cols(s) + [s]).sort_values("GAME_DATE")
        cut = d.GAME_DATE.quantile(1 - TEST_FRAC)
        tr, te = d[d.GAME_DATE < cut], d[d.GAME_DATE >= cut]
        models = {q: _model(q).fit(tr[cols], tr[s]) for q in QS}
        Q = quantile_matrix(models, te[cols])
        rot = (te.MIN_r10 >= 15).values
        pseudo = np.floor(te[f"S_{s}_r10"].values) + 0.5
        y_over = (te[s].values > pseudo).astype(float)
        p = np.array([p_over(Q[i], pseudo[i]) for i in range(len(te))])
        metrics[s] = {
            "median_mae_rot": mean_absolute_error(te[s][rot], Q[rot, 5]),
            "baseline_mae_rot": mean_absolute_error(te[s][rot], te[f"S_{s}_r10"][rot]),
            "coverage_80": float(((te[s].values >= Q[:, 1]) & (te[s].values <= Q[:, 9])).mean()),
            "brier_model": float(np.mean((p - y_over) ** 2)),
            "brier_coinflip": 0.25,
        }
        bundle["stats"][s] = {"models": models, "cols": cols, "medians": tr[cols].median().to_dict()}
    return bundle, metrics

def prob_over_fn(pred):
    """pred: dict[(player_key, stat)] -> quantile row."""
    def f(pk, s, line):
        if (pk, s) not in pred:
            return np.nan
        q = pred[(pk, s)]
        if line <= 0 or line < q[0] or line > q[-1]:
            return np.nan
        return p_over(q, line)
    return f

def prop_drivers(bundle, s, X):
    b = bundle["stats"][s]
    cols, med = b["cols"], b["medians"]
    base = b["models"][0.5].predict(X[cols])
    out = {}
    form = X[cols].copy()
    for k in ["r5", "r10", "ewm"]:
        form[f"S_{s}_{k}"] = X[f"S_{s}_season"]
        if k != "ewm":
            form[f"MIN_{k}"] = X["MIN_season"]
    form["MIN_ewm"] = X["MIN_season"]
    out["recent form"] = base - b["models"][0.5].predict(form[cols])
    for g, gc in SITUATION.items():
        Z = X[cols].copy()
        for c in gc:
            if c in cols:
                if c in ZERO_NEUTRAL:
                    Z[c] = 0.0
                else:
                    m = med.get(c, np.nan)
                    Z[c] = np.where(X[c].isna() | np.isnan(m), X[c], m)
        out[g] = base - b["models"][0.5].predict(Z[cols])
    return pd.DataFrame(out, index=X.index)
