"""Builds the static website (site/) from outputs/. No extra packages needed."""
import html, json, os
from datetime import datetime, timezone
import pandas as pd
from src.config import OUT_DIR, ROOT

SITE = ROOT / "site"
NAME = os.environ.get("SITE_NAME", "Props Daily")
URL = os.environ.get("SITE_URL", "https://example.com").rstrip("/")
AFFILIATE_NOTE = os.environ.get("AFFILIATE_NOTE", "")
STAT_LABEL = {"PTS": "Points", "REB": "Rebounds", "AST": "Assists", "FG3M": "3-Pointers Made"}
STAT_EMOJI = {"PTS": "Buckets", "REB": "Glass", "AST": "Dimes", "FG3M": "Splash Zone"}
DISCLAIMER = ("For information and entertainment only. This is not betting advice, and nothing here is a guarantee. "
              "Projections come from a statistical model and can be wrong. You must be 21+ (or the legal age where you live) "
              "to bet, and sports betting is not legal everywhere. If gambling is a problem for you or someone you know, "
              "call 1-800-GAMBLER.")

CSS = """
:root{--bg:#0f1115;--card:#171a21;--text:#e8eaed;--mute:#9aa0a6;--acc:#ff7a1a;--ok:#2ecc71;--bad:#e74c3c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
a{color:var(--acc)}header,main,footer{max-width:860px;margin:0 auto;padding:16px}
header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #262a33}
header a.brand{font-weight:800;font-size:1.3rem;text-decoration:none;color:var(--text)}nav a{margin-left:14px;text-decoration:none}
h1{font-size:1.7rem;margin:.4em 0}h2{margin-top:1.6em;border-left:4px solid var(--acc);padding-left:10px}
.card{background:var(--card);border-radius:12px;padding:14px 16px;margin:12px 0}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;background:#262a33;font-size:.85rem;margin-right:6px}
.mute{color:var(--mute);font-size:.9rem}.win{color:var(--ok)}.loss{color:var(--bad)}
table{width:100%;border-collapse:collapse;font-size:.92rem}th,td{padding:6px 8px;border-bottom:1px solid #262a33;text-align:left}
.disc{font-size:.8rem;color:var(--mute);border-top:1px solid #262a33;margin-top:30px;padding-top:12px}
"""

def esc(x):
    return html.escape(str(x))

def page(title, body, desc=""):
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)} | {esc(NAME)}</title>
<meta name="description" content="{esc(desc)}"><link rel="stylesheet" href="/style.css">
<link rel="alternate" type="application/rss+xml" title="{esc(NAME)}" href="/feed.xml"></head><body>
<header><a class="brand" href="/">{esc(NAME)}</a><nav><a href="/">Latest</a><a href="/record.html">Record</a><a href="/about.html">About</a></nav></header>
<main>{body}<p class="disc">{esc(DISCLAIMER)} {esc(AFFILIATE_NOTE)}</p></main></body></html>"""

def fmt_price(p):
    p = float(p)
    return f"+{p:.0f}" if p > 0 else f"{p:.0f}"

def intro(df, d):
    n = len(df)
    top = df.sort_values("ev", ascending=False).iloc[0]
    stats = df.stat.value_counts()
    busiest = STAT_LABEL.get(stats.index[0], stats.index[0])
    return (f"Here are today's model-driven leans for {d:%A, %B %d}. The model flagged {n} spots where its numbers "
            f"disagree with the market, and most of them are in {busiest.lower()}. "
            f"The biggest gap is {top.player} {top.side.lower()} {top.line:g} {STAT_LABEL[top.stat].lower()}. "
            f"Every lean below shows the model's number, the market's no-vig number, and the reason in plain English.")

def lean_table(g, res):
    rows = []
    for r in g.itertuples():
        out = ""
        if res is not None:
            m = res[(res.player_key == r.player_key) & (res.stat == r.stat)]
            if len(m):
                m = m.iloc[0]
                cls = {"win": "win", "loss": "loss"}.get(m.result, "")
                out = f'<span class="{cls}">{esc(m.result.upper())} (actual {m.actual:g})</span>'
        rows.append(f"<tr><td><b>{esc(r.player)}</b><br><span class='mute'>{esc(r.team)} vs {esc(r.opp)}</span></td>"
                    f"<td>{esc(r.side)} {r.line:g}</td><td>{fmt_price(r.price)}<br><span class='mute'>{esc(r.book)}</span></td>"
                    f"<td>{r.p_model_side:.0%} / {r.p_fair_side:.0%}</td><td>{r.ev:+.1%}</td><td>{out}</td></tr>")
    return ("<table><tr><th>Player</th><th>Lean</th><th>Price</th><th>Model / market</th><th>EV</th><th>Result</th></tr>"
            + "".join(rows) + "</table>")

def post_body(df, d, res):
    parts = [f"<h1>{d:%A, %B %d}: Today's Prop Leans</h1>", f"<p>{esc(intro(df, d))}</p>"]
    if res is not None and len(res):
        w, l = (res.result == "win").sum(), (res.result == "loss").sum()
        parts.append(f"<div class='card'><b>Final results for this day:</b> {w}-{l}"
                     f"{'-' + str((res.result == 'push').sum()) if (res.result == 'push').any() else ''} "
                     f"| {res.units.sum():+.2f} units at the listed prices.</div>")
    for s in ["PTS", "REB", "AST", "FG3M"]:
        g = df[df.stat == s].sort_values("ev", ascending=False).head(4)
        if g.empty:
            continue
        parts.append(f"<h2>{STAT_EMOJI[s]}: {STAT_LABEL[s]}</h2>")
        parts.append(lean_table(g, res))
        for r in g.itertuples():
            parts.append(f"<div class='card'><span class='pill'>{esc(r.player)}</span>{esc(r.why)}</div>")
    parts.append("<p class='mute'>Lines move. Prices and lines above were captured before tip-off on the date shown.</p>")
    return "\n".join(parts)

def main():
    SITE.mkdir(exist_ok=True)
    (SITE / "posts").mkdir(exist_ok=True)
    (SITE / "style.css").write_text(CSS)
    hist = sorted((OUT_DIR / "history").glob("props_*.csv"), reverse=True)
    results = pd.read_csv(OUT_DIR / "results.csv", parse_dates=["game_date"]) if (OUT_DIR / "results.csv").exists() else None
    posts = []
    for f in hist:
        df = pd.read_csv(f, parse_dates=["game_date"])
        if df.empty:
            continue
        d = df.game_date.iloc[0]
        res = results[results.game_date == d] if results is not None else None
        slug = f"{d:%Y-%m-%d}"
        title = f"{d:%b %d}: {len(df)} NBA prop leans"
        (SITE / "posts" / f"{slug}.html").write_text(page(title, post_body(df, d, res), intro(df, d)))
        posts.append((d, slug, title, intro(df, d)))
    items = "".join(f"<div class='card'><a href='/posts/{s}.html'><b>{esc(t)}</b></a><br><span class='mute'>{esc(i[:160])}...</span></div>"
                    for d, s, t, i in posts[:30]) or "<p>First post coming soon.</p>"
    (SITE / "index.html").write_text(page("Daily NBA player prop leans", f"<h1>{esc(NAME)}</h1>"
        "<p>A statistical model compares its projections with sportsbook lines every day and explains each lean in plain English. "
        "Every pick is saved before tip-off and graded afterward, wins and losses included.</p>" + items))
    sj = OUT_DIR / "results_summary.json"
    if sj.exists():
        s = json.loads(sj.read_text())
        wr = f"{s['win_rate']:.1%}" if s.get("win_rate") is not None else "n/a"
        rec = (f"<div class='card'><b>All-time record:</b> {s['wins']}-{s['losses']}-{s['pushes']} | win rate {wr} | "
               f"{s['units']:+.1f} units | {s['roi_per_pick']:+.1%} per pick</div>")
        last = results.sort_values("game_date", ascending=False).head(40) if results is not None else None
        tbl = ""
        if last is not None:
            tbl = "<table><tr><th>Date</th><th>Pick</th><th>Result</th><th>Units</th></tr>" + "".join(
                f"<tr><td>{r.game_date:%b %d}</td><td>{esc(r.player)} {esc(r.side)} {r.line:g} {esc(STAT_LABEL.get(r.stat, r.stat))}</td>"
                f"<td class='{ {'win':'win','loss':'loss'}.get(r.result,'') }'>{esc(r.result)} ({r.actual:g})</td><td>{r.units:+.2f}</td></tr>"
                for r in last.itertuples()) + "</table>"
        body = "<h1>Public record</h1>" + rec + tbl
    else:
        body = "<h1>Public record</h1><p>The record appears after the first day of results.</p>"
    (SITE / "record.html").write_text(page("Record", body))
    (SITE / "about.html").write_text(page("About", f"<h1>About {esc(NAME)}</h1>"
        "<p>Each day, a model projects points, rebounds, assists, and threes for every player with a posted line. "
        "It compares those projections to the sportsbook's no-vig probability, blends the two, and flags spots with positive expected value.</p>"
        "<p>All leans are saved before games start and graded afterward, so the record on this site includes every miss.</p>"))
    now = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S +0000")
    rss_items = "".join(f"<item><title>{esc(t)}</title><link>{URL}/posts/{s}.html</link><guid>{URL}/posts/{s}.html</guid>"
                        f"<pubDate>{d:%a, %d %b %Y} 20:00:00 +0000</pubDate><description>{esc(i)}</description></item>"
                        for d, s, t, i in posts[:20])
    (SITE / "feed.xml").write_text(f'<?xml version="1.0"?><rss version="2.0"><channel><title>{esc(NAME)}</title>'
        f"<link>{URL}</link><description>Daily NBA prop leans</description><lastBuildDate>{now}</lastBuildDate>{rss_items}</channel></rss>")
    (SITE / ".nojekyll").write_text("")
    print(f"Built {len(posts)} post(s) in {SITE}")

if __name__ == "__main__":
    main()
