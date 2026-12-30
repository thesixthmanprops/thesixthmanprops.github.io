import re, unicodedata
import numpy as np
import pandas as pd

def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.\'\-]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()

def dec(a):
    a = np.asarray(a, dtype=float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))

def implied(a):
    return 1 / dec(a)

def pair_prices(props):
    """One row per book/player/stat/line with over and under prices."""
    k = ["event_id", "book", "player", "player_key", "stat", "line"]
    o = props[props.side == "Over"].rename(columns={"price": "over_price"})[k + ["over_price"]]
    u = props[props.side == "Under"].rename(columns={"price": "under_price"})[k + ["under_price"]]
    return o.merge(u, on=k, how="inner")

def evaluate(pairs, p_model_fn, blend=0.5):
    """Blend model probability with the market's no-vig probability, then compute EV per $1 for each side."""
    p = pairs.copy()
    io, iu = implied(p.over_price), implied(p.under_price)
    p["fair_over"] = io / (io + iu)
    p["model_over"] = [p_model_fn(r.player_key, r.stat, r.line) for r in p.itertuples()]
    p = p.dropna(subset=["model_over"])
    p["blend_over"] = blend * p.model_over + (1 - blend) * p.fair_over
    d_o, d_u = dec(p.over_price), dec(p.under_price)
    p["ev_over"] = p.blend_over * (d_o - 1) - (1 - p.blend_over)
    p["ev_under"] = (1 - p.blend_over) * (d_u - 1) - p.blend_over
    over = p.ev_over >= p.ev_under
    p["side"] = np.where(over, "Over", "Under")
    p["price"] = np.where(over, p.over_price, p.under_price)
    p["ev"] = np.where(over, p.ev_over, p.ev_under)
    p["p_model_side"] = np.where(over, p.model_over, 1 - p.model_over)
    p["p_fair_side"] = np.where(over, p.fair_over, 1 - p.fair_over)
    p["p_blend_side"] = np.where(over, p.blend_over, 1 - p.blend_over)
    return p
