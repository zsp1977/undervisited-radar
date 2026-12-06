#!/usr/bin/env python3
"""Undervisited Radar forecaster (make.fun).

Ranks eligible Roblox games (visits < 25,000) by breakout probability
(P of reaching 100,000 visits within 30 days) using a logistic model fit on
the 12 public practice snapshots. Key signals: steady exponential growth
(R^2 of log daily visits), last-day-at-peak, staying power (favorites share,
session length), and the growth multiple still needed. Week type is read off
the whole platform's day-14/day-1 total visits, which sets how many to pick:
nothing -> empty, quiet -> 4, normal -> 5, viral -> 10.
Pure stdlib; deterministic; reads /input/<id>.in, writes /output/<id>.out.
"""
import json, math, os, statistics, sys

# Logistic weights (fit on the 12 practice snapshots, L2=1.0).
# Feature order:
#  0 log(last3+1)  1 log(mult_needed)  2 log(mult_needed)^2
#  3 log(last3/first7)  4 log(last3/last7)  5 fav  6 sess/20
#  7 log(age)  8 slope  9 totRatio  10 log(visits)
#  11 r2  12 conc  13 peak  14 nup/13  15 lastmax  16 nz/14
W = [0.56026, -0.492323, -0.269245, 0.153381, 0.167526, 0.396765, 0.232509,
     -0.5136, -0.347814, 0.587653, 0.194964, 0.141359, -0.428507, 0.038228,
     0.486307, 0.659364, -0.388194]
BIAS = -5.44488
MU = [4.712229, 3.364013, 13.947149, 1.170775, 0.088478, 0.052467, 0.694935,
      3.572775, 0.123526, 1.433299, 8.059432, 0.409214, 0.684633, 0.640609,
      0.409529, 0.677333, 0.852258]
SD = [1.546112, 1.621902, 12.069205, 2.173186, 0.403347, 0.029847, 0.387407,
      1.581743, 0.204319, 0.460345, 1.316321, 0.299962, 0.260846, 0.217632,
      0.173186, 0.269529, 0.287697]

def features(g, tot_ratio):
    dv = g['daily_visits']; n = len(dv); visits = g['visits']
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    first7 = sum(dv[:7]) / 7.0
    need = 100000.0 - visits
    mult_needed = need / max(1.0, last3 * 30.0)
    xs = list(range(n)); ys = [math.log(v + 1) for v in dv]
    mx = statistics.mean(xs); my = statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / max(1e-9, sxx)
    r2 = (sxy * sxy / (sxx * syy)) if sxx > 0 and syy > 0 else 0.0
    nz = sum(1 for v in dv if v > 0)
    diffs = [dv[i] - dv[i - 1] for i in range(1, n)]
    maxjump = max(diffs) if diffs else 0
    rng = max(dv) - min(dv)
    conc = maxjump / max(1, rng)
    peak = last3 / max(1, max(dv))
    nup = sum(1 for i in range(1, n) if dv[i] > dv[i - 1])
    lastmax = dv[-1] / max(1, max(dv))
    fav = g['favorites'] / max(1, visits)
    lm = math.log(max(0.05, mult_needed))
    return [
        math.log(last3 + 1),
        lm,
        lm * lm,
        math.log(max(0.05, last3 / max(1.0, first7))),
        math.log(max(0.05, last3 / max(1.0, last7))),
        fav,
        g['avg_session_min'] / 20.0,
        math.log(max(1, g['days_since_release'])),
        slope,
        tot_ratio,
        math.log(max(1, visits)),
        r2, conc, peak, nup / 13.0, lastmax, nz / 14.0,
    ]

def score_game(g, tot_ratio):
    x = features(g, tot_ratio)
    z = BIAS
    for wi, xi, mu, sd in zip(W, x, MU, SD):
        z += wi * (xi - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 30 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez) if z > -30 else 0.0

def pick_count(tot_ratio, n_games):
    # A tiny snapshot (the sponsor example) has no reliable platform trend;
    # never answer empty there, just take the single best eligible game.
    if n_games < 50:
        return 1
    if tot_ratio < 1.05:
        return 0
    if tot_ratio < 1.30:
        return 4
    if tot_ratio < 1.70:
        return 5
    return 10

def solve(snapshot):
    games = snapshot['games']
    tot_d1 = sum(g['daily_visits'][0] for g in games)
    tot_d14 = sum(g['daily_visits'][-1] for g in games)
    tot_ratio = tot_d14 / max(1, tot_d1)
    elig = [g for g in games if g['visits'] < 25000]
    if not elig:
        return []
    k = pick_count(tot_ratio, len(games))
    if k == 0:
        return []
    scored = sorted(elig, key=lambda g: score_game(g, tot_ratio), reverse=True)
    return [g['id'] for g in scored[:min(k, len(scored))]]

def main():
    if len(sys.argv) >= 3:
        in_dir, out_dir = sys.argv[1], sys.argv[2]
    else:
        in_dir, out_dir = '/input', '/output'
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith('.in'))
    for name in names:
        cid = name[:-3]
        with open(os.path.join(in_dir, name), 'r', encoding='utf-8') as fh:
            snapshot = json.load(fh)
        ranked = solve(snapshot)
        with open(os.path.join(out_dir, cid + '.out'), 'w', encoding='utf-8') as fh:
            json.dump({'ranked': ranked}, fh)

if __name__ == '__main__':
    main()
