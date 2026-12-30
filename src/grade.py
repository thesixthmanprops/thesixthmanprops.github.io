import json, re
import numpy as np
import pandas as pd
from .edge import norm_name, dec

def grade(logs, hist_dir, out_dir):
    logs = logs.copy()
    logs["player_key"] = logs.PLAYER_NAME.map(norm_name)
    frames = []
    for f in sorted(hist_dir.glob("props_*.csv")):
        d = pd.read_csv(f, parse_dates=["game_date"])
        frames.append(d)
    if not frames:
        return None
    h = pd.concat(frames, ignore_index=True)
    res = []
    for s in ["PTS", "REB", "AST", "FG3M"]:
        hs = h[h.stat == s]
        m = hs.merge(logs[["player_key", "GAME_DATE", s]].rename(columns={s: "actual", "GAME_DATE": "game_date"}),
                     on=["player_key", "game_date"], how="inner")
        res.append(m)
    r = pd.concat(res, ignore_index=True)
    if r.empty:
        return None
    win = ((r.side == "Over") & (r.actual > r.line)) | ((r.side == "Under") & (r.actual < r.line))
    push = r.actual == r.line
    r["result"] = np.where(push, "push", np.where(win, "win", "loss"))
    r["units"] = np.where(push, 0.0, np.where(win, dec(r.price) - 1, -1.0))
    r.to_csv(out_dir / "results.csv", index=False)
    played = r[r.result != "push"]
    summ = {"graded_picks": int(len(r)), "wins": int((r.result == "win").sum()), "losses": int((r.result == "loss").sum()),
            "pushes": int((r.result == "push").sum()),
            "win_rate": float((played.result == "win").mean()) if len(played) else None,
            "units": float(r.units.sum()), "roi_per_pick": float(r.units.mean())}
    (out_dir / "results_summary.json").write_text(json.dumps(summ, indent=2))
    return summ
