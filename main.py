"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from /input/<id>.in
and writes {"ranked": [...]} to /output/<id>.out: at most 10 eligible games
(visits < 25,000) most likely to reach 100,000 visits within 30 days.

Method (fitted offline on the 12 public practice snapshots):
  1. For each eligible game, predict log future 30-day visits with a small
     linear model on trend/level/quality features of its 14-day history.
  2. Turn the prediction into a breakout probability with a normal residual.
  3. Adjust for the week's overall mood (median growth slope of eligible
     games): hot weeks lift every game, cold weeks drag them down.
  4. Output every game whose probability clears 0.18, best first (max 10).
     A very cold week (median slope < -0.010 and established games drifting
     down) outputs an empty list: in such a week nothing breaks out, and
     any pick scores 0.
Deterministic: no randomness, ties break by game id. Stdlib only.
"""

import json
import math
import os
import sys

# --- fitted model (ordinary least squares on log future 30-day visits,
#     12 public practice snapshots, 2325 eligible games) ---
FEATURES = ("log_last", "slope", "rec", "spike", "fav", "sess",
            "log_days", "log_last7", "log_last3", "wlslope", "growth")
BETA0 = 8.00947
BETA = (1.47392, 2.345724, -0.485461, -0.191332, 0.067893, 0.066008,
        -0.169123, -3.048417, 3.189893, -2.105864, -0.146543)
MU = (4.727516, 0.015252, 0.279549, 0.811057, 0.052467, 13.89871,
      3.572775, 4.624823, 4.712229, 0.016902, 0.756532)
SD = (1.571009, 0.086941, 0.846601, 0.63426, 0.029847, 7.748136,
      1.581743, 1.50224, 1.546112, 0.092846, 1.218028)
SIGMA = 0.64701

TAU = 0.18        # minimum breakout probability to list a game
WEEK_K = 7.0      # week-mood lift per unit of median eligible slope
GATE_MED = -0.010  # cold-week gate: median eligible slope below this ...
GATE_DRIFT = 1.0   # ... and established games drifting down -> empty list
ELIGIBLE = 25000
TARGET = 100000


def _log_slope(pts):
    """OLS slope of log visits vs day index over nonzero days (0 if <3)."""
    if len(pts) < 3:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    num = sum((x - mx) * (y - my) for x, y in pts)
    den = sum((x - mx) ** 2 for x, y in pts)
    return num / den if den else 0.0


def _wlog_slope(pts):
    """Recency-weighted log slope: recent days count more (weight = day+1)."""
    if len(pts) < 3:
        return 0.0
    ws = [i + 1 for i, _ in pts]
    sw = sum(ws)
    mx = sum(w * x for w, (x, _) in zip(ws, pts)) / sw
    my = sum(w * y for w, (_, y) in zip(ws, pts)) / sw
    num = sum(w * (x - mx) * (y - my) for w, (x, y) in zip(ws, pts))
    den = sum(w * (x - mx) ** 2 for w, (x, _) in zip(ws, pts))
    return num / den if den else 0.0


def features(g):
    dv = g["daily_visits"]
    n = len(dv)
    last7 = sum(dv[-7:]) / 7
    last3 = sum(dv[-3:]) / 3
    prev3 = sum(dv[-6:-3]) / 3 if n >= 6 else 0.0
    first7 = sum(dv[:7]) / 7 if n >= 7 else sum(dv) / max(1, n)
    pts = [(i, math.log(v)) for i, v in enumerate(dv) if v > 0]
    total = sum(dv)
    return {
        "log_last": math.log1p(dv[-1]),
        "slope": _log_slope(pts),
        "rec": (math.log(last3 / prev3) if prev3 > 0
                else (2.0 if last3 > 0 else 0.0)),
        "spike": math.log(max(dv) / (total / n)) if total > 0 else 0.0,
        "fav": g["favorites"] / g["visits"] if g["visits"] > 0 else 0.0,
        "sess": g["avg_session_min"],
        "log_days": math.log(g["days_since_release"]),
        "log_last7": math.log1p(last7),
        "log_last3": math.log1p(last3),
        "wlslope": _wlog_slope(pts),
        "growth": (math.log(last7 / first7) if first7 > 0
                   else (3.0 if last7 > 0 else 0.0)),
    }


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def rank(snapshot):
    games = snapshot["games"]
    elig = [g for g in games if g["visits"] < ELIGIBLE]
    if not elig:
        return []
    # Week mood: median growth slope of eligible games, and drift of the
    # established games (total visits, last 7 days vs first 7).
    slopes = sorted(features(g)["slope"] for g in elig)
    med = slopes[len(slopes) // 2]
    estab = [g for g in games if g["visits"] >= ELIGIBLE]
    first = sum(sum(g["daily_visits"][:7]) for g in estab)
    last = sum(sum(g["daily_visits"][7:]) for g in estab)
    drift = last / max(1, first)
    if med < GATE_MED and drift < GATE_DRIFT:
        return []  # cold week: nothing breaks out; any pick scores 0
    scored = []
    for g in elig:
        f = features(g)
        pred = BETA0 + sum(
            b * (f[k] - m) / s
            for b, k, m, s in zip(BETA, FEATURES, MU, SD)
        ) + WEEK_K * med
        need = math.log1p(TARGET - g["visits"])
        p = 1.0 - _phi((need - pred) / SIGMA)
        if p >= TAU:
            scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:10]]


def find_cases():
    """(input_path, output_path) pairs. argv overrides, else every .in in /input."""
    if len(sys.argv) >= 3:
        return [(sys.argv[1], sys.argv[2])]
    if len(sys.argv) == 2:
        src = sys.argv[1]
        dst = os.path.join("/output", os.path.basename(src)[:-3] + ".out")
        return [(src, dst)]
    if os.path.isdir("/input"):
        in_dir, out_dir = "/input", "/output"
    else:  # local run: ./input -> ./output
        in_dir, out_dir = "input", "output"
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    return [(os.path.join(in_dir, f),
             os.path.join(out_dir, f[:-3] + ".out")) for f in names]


def main():
    for src, dst in find_cases():
        with open(src, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank(snapshot)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
