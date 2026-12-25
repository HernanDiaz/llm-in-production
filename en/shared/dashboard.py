"""The assistant's dashboard (chapter 12): an HTML page generated from what is
in the day's database, without a server or plotting libraries.

It reads two tables: “messages”, with one row per message (when it arrived, how it
ended, how long it took, whether it went up to the large model...), and “spans”, the
traces of chapter 8. From them come the figures at the top, three charts per minute,
the alerts, the canary and the time of each step. The charts are SVG written by hand:
rectangles and lines.
"""
import html
import json
import math
import sqlite3
from collections import Counter, defaultdict

TARGET = 30              # seconds: any later and the customer has left
COLORS = {"right": "#2e6f9e", "wrong": "#d1495b", "fallback": "#edae49",
          "rejected": "#9e9e9e", "late": "#6a4c93", "error": "#000000",
          "cut off": "#8c564b"}
WIDTH, HEIGHT, MARGIN = 760, 170, 40


def rows(db):
    cursor = db.execute("SELECT * FROM messages")
    names = [c[0] for c in cursor.description]
    return [dict(zip(names, r)) for r in cursor.fetchall()]


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p / 100 * len(values)))] if values else 0


def per_minute(messages):
    minutes = defaultdict(list)
    for m in messages:
        minutes[int(m["arrival"] // 60)].append(m)
    return [minutes[i] for i in range(max(minutes) + 1)]


# --- The charts ------------------------------------------------------------------

def canvas(content, minutes, maximum, bands, axis):
    """An SVG with the axis of the minutes, the bands of the incidents and the vertical
    axis up to “maximum”."""
    col = (WIDTH - MARGIN) / minutes
    parts = []
    for name, (since, until) in bands.items():
        x = MARGIN + since / 60 * col
        parts.append(f'<rect x="{x:.1f}" y="0" height="{HEIGHT}" fill="#f2eee3" '
                     f'width="{(until - since) / 60 * col:.1f}"/>'
                     f'<text x="{x + 3:.1f}" y="11" font-size="9" '
                     f'fill="#7a7a7a">{html.escape(name)}</text>')
    for v in (0, maximum / 2, maximum):
        y = HEIGHT - 15 - v / maximum * (HEIGHT - 40)
        parts.append(f'<text x="{MARGIN - 4}" y="{y + 3:.1f}" font-size="9" '
                     f'text-anchor="end" fill="#555">{v:g}</text>'
                     f'<line x1="{MARGIN}" x2="{WIDTH}" y1="{y:.1f}" y2="{y:.1f}" '
                     f'stroke="#e5e5e5"/>')
    for m in range(0, minutes + 1, 3):
        parts.append(f'<text x="{MARGIN + m * col:.1f}" y="{HEIGHT - 2}" '
                     f'font-size="9" text-anchor="middle" fill="#555">{m}</text>')
    parts.append(f'<text x="4" y="12" font-size="9" fill="#555">{axis}</text>')
    return (f'<svg viewBox="0 0 {WIDTH + 12} {HEIGHT}" width="100%">'
            + "".join(parts) + content + "</svg>")


def bars(minutes, bands):
    """Messages that arrive each minute, stacked by how they end."""
    maximum = 10 * math.ceil(max(len(m) for m in minutes) / 10)   # a round number
    col, parts = (WIDTH - MARGIN) / len(minutes), []
    for i, own in enumerate(minutes):
        y = HEIGHT - 15
        count = Counter(m["outcome"] for m in own)
        for outcome, color in COLORS.items():
            size = count[outcome] / maximum * (HEIGHT - 40)
            if size:
                y -= size
                parts.append(f'<rect x="{MARGIN + i * col + 1:.1f}" y="{y:.1f}" '
                             f'width="{col - 2:.1f}" height="{size:.1f}" '
                             f'fill="{color}"><title>minute {i}: {count[outcome]}'
                             f' {outcome}</title></rect>')
    return canvas("".join(parts), len(minutes), maximum, bands, "messages")


def lines(series, minutes, maximum, bands, axis, target=None):
    """One line per series (name -> (color, values per minute))."""
    col, parts = (WIDTH - MARGIN) / minutes, []
    def y(v):
        return HEIGHT - 15 - min(v, maximum) / maximum * (HEIGHT - 40)
    if target is not None:
        parts.append(f'<line x1="{MARGIN}" x2="{WIDTH}" y1="{y(target):.1f}" '
                     f'y2="{y(target):.1f}" stroke="#d1495b" '
                     f'stroke-dasharray="4 3"/>')
    for name, (color, values) in series.items():
        points = " ".join(f"{MARGIN + (i + 0.5) * col:.1f},{y(v):.1f}"
                          for i, v in enumerate(values) if v is not None)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                     f'stroke-width="1.6"><title>{name}</title></polyline>')
    return canvas("".join(parts), minutes, maximum, bands, axis)


# --- The alerts ------------------------------------------------------------------

def alerts(minutes, db):
    """Simple rules, minute by minute, like those of chapter 8."""
    notices = []
    for i, own in enumerate(minutes):
        reasons = Counter(m["path"] for m in own if m["outcome"] == "fallback")
        for reason, n in reasons.items():
            if n >= 2:
                notices.append((i, "fallbacks", f"{n} fallbacks from “{reason}”"))
        rejected = sum(m["outcome"] == "rejected" for m in own)
        if rejected >= 5:
            notices.append((i, "door", f"{rejected} messages rejected"))
        slow = [m["seconds"] for m in own if m["outcome"] != "rejected"]
        if slow and percentile(slow, 95) > TARGET:
            notices.append((i, "time", f"p95 of {percentile(slow, 95):.0f} s"))
    start = db.execute("SELECT MIN(start_time) FROM spans").fetchone()[0]
    seen = set()
    for instant, attributes in db.execute("SELECT start_time, attributes FROM "
                                          "spans WHERE name = 'large' "
                                          "ORDER BY start_time"):
        error = json.loads(attributes).get("error")
        if error and error not in seen:      # the first one of each kind
            seen.add(error)
            notices.append((int((instant - start) // 60), "platform",
                            f"the large model fails: {error}"))
    return sorted(notices)


# --- The page --------------------------------------------------------------------

def table(header, rows_):
    th = "".join(f"<th>{html.escape(str(c))}</th>" for c in header)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in f)
                 + "</tr>" for f in rows_)
    return f"<table><tr>{th}</tr>{tr}</table>"


def generate(db_file, html_file, results, bands):
    """results: the figures of the runs (“production” and “chapter 1”);
    bands: name -> (since, until) in seconds, the incidents of the day."""
    db = sqlite3.connect(db_file)
    messages = rows(db)
    minutes = per_minute(messages)
    today, before = results["production"], results.get("chapter 1")
    p50 = [percentile([m["seconds"] for m in x if m["outcome"] != "rejected"], 50)
           if x else None for x in minutes]
    p95 = [percentile([m["seconds"] for m in x if m["outcome"] != "rejected"], 95)
           if x else None for x in minutes]
    cached = [100 * sum(m["path"] == "cache" for m in x) / len(x) if x else None
             for x in minutes]
    large, so_far = [], 0
    for x in minutes:
        so_far += sum(m["large"] for m in x)
        large.append(so_far)

    figures = [("messages", today["messages"]),
               ("on time", f'{100 * today["on time"] / today["messages"]:.1f}%'),
               ("right among those served",
                f'{100 * today["right among served"]:.0f}%'),
               ("p95", f'{today["p95"]:.1f} s'),
               ("from the cache", today["cache"]),
               ("calls to the large model", today.get("large calls", 0)),
               ("cost per thousand messages",
                f'${today["cost"]["per thousand messages"]:.2f}')]
    cards = "".join(f'<div class="card"><div class="value">{v}</div>'
                    f'<div class="name">{n}</div></div>' for n, v in figures)
    legend = " ".join(f'<span style="color:{c}">■</span> {d}'
                      for d, c in COLORS.items())
    steps = db.execute("SELECT name, COUNT(*), AVG(end_time - start_time), "
                       "SUM(status = 'error') FROM spans GROUP BY name "
                       "ORDER BY AVG(end_time - start_time) DESC").fetchall()
    canary = [(v, d["messages"], d["right"],
               f'{100 * d["right"] / max(1, d["messages"]):.0f}%',
               d["off topic"], d["sent to large"])
              for v, d in today["canary"].items()]
    notices = alerts(minutes, db)
    notices = (table(["minute", "kind", "detail"], notices) if notices
               else "<p>None.</p>")
    comparison = ""
    if before:
        keys = ["messages", "on time", "p50", "p95", "maximum", "minutes"]
        comparison = "<h2>Against the server of chapter 1</h2>" + table(
            ["", "chapter 1", "production"],
            [(k, before[k], today[k]) for k in keys]
            + [(d, before["outcomes"].get(d, 0), today["outcomes"].get(d, 0))
               for d in COLORS]
            + [("cost per thousand messages ($)",
                before["cost"]["per thousand messages"],
                today["cost"]["per thousand messages"])])
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>North Cycles · the assistant</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px auto; max-width: 800px;
       color: #222; }}
h1 {{ font-size: 20px; }} h2 {{ font-size: 15px; margin-top: 28px; }}
.cards {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.card {{ border: 1px solid #ddd; border-radius: 6px; padding: 8px 12px; }}
.value {{ font-size: 18px; font-weight: 600; }}
.name {{ font-size: 11px; color: #666; }}
table {{ border-collapse: collapse; font-size: 12px; }}
td, th {{ border-bottom: 1px solid #eee; padding: 3px 10px; text-align: left; }}
.legend {{ font-size: 11px; }}
</style></head><body>
<h1>North Cycles · the assistant, today</h1>
<div class="cards">{cards}</div>
<h2>Messages per minute, by how they end</h2>
<div class="legend">{legend}</div>
{bars(minutes, bands)}
<h2>Seconds until the answer: p50 (blue), p95 (purple) and target</h2>
{lines({"p50": ("#2e6f9e", p50), "p95": ("#6a4c93", p95)}, len(minutes), 60,
        bands, "seconds", TARGET)}
<h2>Answers from the cache (%, blue) and from the large model (cumulative, orange)</h2>
{lines({"cache (%)": ("#2e6f9e", cached), "large": ("#edae49", large)},
        len(minutes), 100, bands, "")}
<h2>Alerts</h2>
{notices}
<h2>Canary</h2>
{table(["version", "messages", "right", "% right", "off topic", "sent to large"],
       canary)}
<h2>Steps (traces)</h2>
{table(["step", "times", "average seconds", "errors"],
       [(n, v, f"{s:.2f}", e) for n, v, s, e in steps])}
{comparison}
</body></html>"""
    with open(html_file, "w", encoding="utf-8") as f:
        f.write(page)
    db.close()
