import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from .config import MODEL_DIR, TEST_FRAC
from .features import FEATS, ODDS_FEATS

ROTATION_MIN = 15

def _gbr(**kw):
    return HistGradientBoostingRegressor(learning_rate=0.05, max_depth=4, random_state=0, **kw)

def _report(name, te, pred):
    rot = te.MIN_r10 >= ROTATION_MIN
    return {
        f"{name}_all_mae": mean_absolute_error(te.FP, pred),
        f"{name}_rotation_mae": mean_absolute_error(te.FP[rot], pred[rot.values]),
    }

def train_eval(df, save=True):
    d = df.dropna(subset=[f for f in FEATS if f not in ODDS_FEATS] + ["FP"]).sort_values("GAME_DATE").reset_index(drop=True)
    cut = d.GAME_DATE.quantile(1 - TEST_FRAC)
    tr, te = d[d.GAME_DATE < cut].copy(), d[d.GAME_DATE >= cut].copy()

    min_model = _gbr(max_iter=200).fit(tr[FEATS], tr.MIN)
    tr["PRED_MIN"] = cross_val_predict(_gbr(max_iter=200), tr[FEATS], tr.MIN, cv=KFold(4))
    te["PRED_MIN"] = min_model.predict(te[FEATS])
    cols = FEATS + ["PRED_MIN"]

    mid = _gbr(max_iter=300).fit(tr[cols], tr.FP)
    lo = _gbr(loss="quantile", quantile=0.15, max_iter=200).fit(tr[cols], tr.FP)
    hi = _gbr(loss="quantile", quantile=0.85, max_iter=200).fit(tr[cols], tr.FP)

    pred = mid.predict(te[cols])
    m = {"train_rows": len(tr), "test_rows": len(te),
         "rotation_rows": int((te.MIN_r10 >= ROTATION_MIN).sum()),
         "minutes_mae": mean_absolute_error(te.MIN, te.PRED_MIN),
         "minutes_baseline_mae": mean_absolute_error(te.MIN, te.MIN_r10)}
    m.update(_report("model", te, pred))
    m.update(_report("baseline", te, te.FP_r10.values))
    m["coverage_70"] = float(((te.FP >= lo.predict(te[cols])) & (te.FP <= hi.predict(te[cols]))).mean())
    if save:
        joblib.dump({"min": min_model, "mid": mid, "lo": lo, "hi": hi, "feats": FEATS, "cols": cols,
                    "medians": tr[FEATS].median().to_dict()},
                    MODEL_DIR / "dfs_models.joblib")
    return (min_model, mid, lo, hi), m
