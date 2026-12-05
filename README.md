# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yhb1688168-beep/undervisited-radar-20261206/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yhb1688168-beep/undervisited-radar-20261206/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks the under-25,000-visit Roblox games in a snapshot most likely to pass
100,000 visits within 30 days.

## How it works

1. **Forecast each game.** A small linear model predicts each eligible game's
   log visits over the next 30 days from its 14-day history: how high its
   recent daily visits are, how steadily they grow (plain and recency-weighted
   log-linear slopes), whether the last days keep rising or the peak already
   passed (one-day spikes fade), its favorites ratio, session length, and age.
   The model was fitted on the 12 public practice snapshots (2,325 eligible
   games, 68 breakouts).
2. **Turn the forecast into a probability** with a normal residual, then list
   every game whose breakout probability is at least 0.18, likeliest first
   (at most 10).
3. **Read the week's mood.** The median growth slope of all eligible games
   and the drift of established games shift every forecast up or down: hot
   weeks lift all games, cold weeks drag them down. In a very cold week
   (median slope below -0.010 and established games drifting down) it outputs
   an empty list — in such a week nothing breaks out, and any pick scores 0.

## Practice results (kit checker)

- Forecaster: total score 8.38 / 13, passes 11 of 13 cases
  (ex1 1.00; p02–p04, p06–p09 pass; p10–p12 pass with empty lists;
  p01 0.23 and p05 0.32 miss the 0.4 bar).
- Trivial baseline (rank by recent daily-visits growth, top 10):
  total 1.58 / 13, passes 1 of 13. The growth ranking mostly picks
  one-day spikes that fade.

## Run

`python3 main.py` reads every `*.in` in `/input` and writes the matching
`*.out` in `/output`. It is deterministic, stdlib-only, and takes about
50 ms per snapshot (cap: 2 s).
