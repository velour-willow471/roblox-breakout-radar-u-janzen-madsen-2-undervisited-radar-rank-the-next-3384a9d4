#!/usr/bin/env python3
"""Roblox Breakout Radar.

Reads one snapshot of Roblox game records from MAKEFUN_INPUT_DIR
(default /input) and writes a ranked shortlist of at most ten game ids
to MAKEFUN_OUTPUT_DIR (default /output): the eligible games (under
25,000 total visits) most likely to pass 100,000 visits within the 30
days after the snapshot.

Two small logistic-regression scorers, fitted on the competition kit's
twelve public practice snapshots:

* established games (7+ days of non-zero history) are scored on their
  recent level, their recent log-linear growth slope (and the
  full-window slope relative to the platform's drift), the consistency
  of day-to-day increases, favorites share, session length, and a
  log-capped spike feature that penalises one-day spikes;
* new launches (fewer than 7 non-zero days) are scored on launch
  level, favorites share, fade, how many days of history they have,
  session length (capped at 30 minutes), and two drift interactions
  that boost fresh launches in viral weeks and discount them in
  quiet ones.

The week itself is classified from the platform drift -- the median
growth slope of the snapshot's long-history games. When the drift is
below -0.0135 the answer is an empty list, because in a no-breakout
week any pick scores zero. The number of picks follows the drift:
3 in a quiet week, 6 in a normal week, 10 in a viral week, and every
pick must clear a 0.03 probability floor.

One more guard, for established games: a spike that is already fading
-- the last day far above the game's own history, yet down hard from
the day before -- is a one-day wonder that already peaked, not a
breakout. Across the kit's twelve practice weeks no breakout at all
has that signature, while 69 eligible non-breakouts (105 counting
ineligible ones) do, so such a game's probability is cut to a quarter
before ranking. The same pattern in milder form (a moderate spike
that is already fading) also holds no breakout at all, so it takes a
milder halving instead.

Python 3 standard library only, no network, fully deterministic:
fixed weights, no randomness, ties broken by game id.
"""

import json
import math
import os
import statistics

# ---------------------------------------------------------------------------
# Fitted weights (logistic regression on the kit's 12 practice snapshots).
# Each model standardises its features with MU/SD, then applies W and B.
# ---------------------------------------------------------------------------

EST_MU = [4.486428, 0.018735, 0.017821, 0.517254, 0.05251, 14.015978, 0.162508]
EST_SD = [1.515405, 0.148091, 0.076563, 0.151563, 0.029727, 7.78354, 0.636644]
EST_W = [1.972578, -0.85116, 0.520171, 1.150694, 0.49838, 0.19327, 0.549892]
EST_B = -6.151837

NEW_MU = [5.838459, 0.052239, -0.019534, 3.172131, 0.105883, -0.00202, 13.104918]
NEW_SD = [1.029959, 0.030478, 0.25762, 1.469318, 5.437048, 0.307719, 7.063879]
NEW_W = [0.885336, 0.63392, 0.221378, -0.107341, 0.986838, 0.43901, 0.618645]
NEW_B = -4.457114

GATE_DRIFT = -0.0135   # below this: no-breakout week, answer empty
QUIET_BOUNDARY = 0.0   # below this: quiet week, 3 picks
VIRAL_BOUNDARY = 0.017  # at or above this: viral week, 10 picks
FLOOR = 0.03            # minimum probability for a pick
ELIGIBLE_VISITS = 25000
ESTABLISHED_DAYS = 7    # non-zero days needed to count as established

# Fading-spike rule (established games only): a game whose last day sits
# far above its own history yet already fell hard from the day before is
# a one-day wonder that already peaked. Across the kit's twelve practice
# weeks no established breakout has spike > 1.0 with a last-day log-change
# below -0.3, while 69 eligible non-breakouts (105 counting ineligible
# ones) do, so such a game's probability is cut to a quarter. The same
# pattern in milder form -- a moderate spike (above 0.5) that is already
# fading -- also holds no breakout at all (21 eligible non-breakouts,
# 37 counting ineligible ones), so it takes a milder halving instead.
FADE_SPIKE = 1.0        # log(last day / median of prior days) above this
FADE_SPIKE_MILD = 0.5   # moderate spike: above this, below FADE_SPIKE
FADE_DROP = -0.3        # log(last day / day before) below this
FADE_FACTOR = 0.25      # probability multiplier for a fading spike
FADE_FACTOR_MILD = 0.5  # probability multiplier for a mildly fading spike


def _fading_spike_factor(game):
    """Multiplier for an established game whose spike is already fading.

    Returns FADE_FACTOR when the game's last day is far above its own
    history yet fell hard from the day before, FADE_FACTOR_MILD for the
    same pattern in milder form, and 1.0 otherwise.
    """
    daily = game.get("daily_visits") or []
    vals = [v for v in daily if v > 0]
    if len(vals) < 2:
        return 1.0
    prior = vals[:-1]
    spike = math.log(vals[-1] / max(_median(prior), 1))
    spike = max(-2.0, min(2.0, spike))
    last_change = math.log(vals[-1] / max(vals[-2], 1))
    if spike > FADE_SPIKE and last_change < FADE_DROP:
        return FADE_FACTOR
    if spike > FADE_SPIKE_MILD and last_change < FADE_DROP:
        return FADE_FACTOR_MILD
    return 1.0


def _median(values):
    return statistics.median(values) if values else 0.0


def _log_slope(pairs):
    """OLS slope of log(value) on day index, over (index, value) pairs."""
    n = len(pairs)
    if n < 2:
        return 0.0
    xs = [t for t, _ in pairs]
    ys = [math.log(v) for _, v in pairs]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _score(model, feats):
    mu, sd, w, b = model
    z = b
    for wj, xj, mj, sj in zip(w, feats, mu, sd):
        z += wj * (xj - mj) / sj
    return _sigmoid(z)


def _features(game, drift):
    """Return (kind, feature vector) for one game record."""
    daily = game.get("daily_visits") or []
    nz = [(i, v) for i, v in enumerate(daily) if v > 0]
    vals = [v for _, v in nz]
    nnz = len(vals)
    visits = game.get("visits", 0)
    fav_share = game.get("favorites", 0) / visits if visits else 0.0
    session = game.get("avg_session_min", 0.0)
    level = _median(vals[-3:]) if vals else 0.0
    log_level = math.log1p(level)

    if nnz >= ESTABLISHED_DAYS:
        slope_full = _log_slope(nz)
        recent = [(i, v) for i, v in nz if i >= len(daily) - 7]
        slope_recent = _log_slope(recent) if len(recent) >= 2 else slope_full
        rel_slope = slope_full - drift
        up = 0
        total = 0
        for a, b in zip(vals, vals[1:]):
            total += 1
            if b >= a:
                up += 1
        consistency = up / total if total else 0.0
        prior = vals[:-1]
        spike = 0.0
        if prior:
            spike = math.log(vals[-1] / max(_median(prior), 1))
            spike = max(-2.0, min(2.0, spike))
        return "est", [log_level, slope_recent, rel_slope, consistency,
                       fav_share, session, spike]

    fade = 0.0
    if len(vals) >= 2:
        fade = math.log(vals[-1] / max(vals[-2], 1))
        fade = max(-2.0, min(2.0, fade))
    drift_n = drift / 0.02
    return "new", [log_level, fav_share, fade, float(nnz),
                   log_level * drift_n,
                   (1.0 if nnz == 1 else 0.0) * drift_n,
                   min(session, 30.0)]


def rank(snapshot):
    games = snapshot.get("games") or []

    # Platform drift: median full-window growth slope of the
    # long-history games (7+ non-zero days).
    slopes = []
    for game in games:
        daily = game.get("daily_visits") or []
        nz = [(i, v) for i, v in enumerate(daily) if v > 0]
        if len(nz) >= ESTABLISHED_DAYS:
            slopes.append(_log_slope(nz))
    drift = _median(slopes)

    if drift < GATE_DRIFT:
        return []

    if drift < QUIET_BOUNDARY:
        count = 3
    elif drift < VIRAL_BOUNDARY:
        count = 6
    else:
        count = 10

    scored = []
    for game in games:
        visits = game.get("visits", 0)
        if visits >= ELIGIBLE_VISITS:
            continue
        kind, feats = _features(game, drift)
        model = (EST_MU, EST_SD, EST_W, EST_B) if kind == "est" \
            else (NEW_MU, NEW_SD, NEW_W, NEW_B)
        prob = _score(model, feats)
        if kind == "est":
            # A spike that is already fading is a one-day wonder, not a
            # breakout: demote it so it cannot outrank a steady grower.
            prob *= _fading_spike_factor(game)
        scored.append((prob, str(game.get("id"))))

    # Highest probability first; ties broken by game id for determinism.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for prob, gid in scored[:count] if prob >= FLOOR]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
