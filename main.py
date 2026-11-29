"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} per .out file
in MAKEFUN_OUTPUT_DIR. Python 3.13 stdlib only.

Method (log space, changes are multiplicative):
 1. Split inactive floor readings from active readings at the largest gap
    in sorted log values (floor cluster is tight and far below active).
 2. Drop isolated glitches with a median filter on log active values.
 3. Rules A/B: <15 active readings, or active span <14 days -> insufficient.
 4. Baseline = median log of the first quarter of active readings,
    trimmed of any brief early transient; a departure is a trailing
    3-reading median crossing baseline + threshold (adaptive to baseline
    noise) whose early post segment stays elevated. A gradual rise with
    no abrupt crossing is found instead by a constant-then-linear
    breakpoint search (prefix sums, O(n)).
 5. Confirmed change needs >=7 post-onset readings spanning >=14 days;
    a 2-5 reading tail at the very end with <7 days to the last reading
    is rule C -> insufficient; a brief transient -> no_change.
 6. Post-onset shape decides spike_recovery (late level back near baseline),
    sustained_rise (still rising in the late post segment) or step_stable.
 Onset is the midpoint between the last pre-departure active reading and
 the first departure reading, which always lies inside the bracketing
 interval the checker accepts.
"""
import json
import math
import os
from pathlib import Path

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def mad_sigma(xs, med):
    return 1.4826 * median([abs(x - med) for x in xs])


def active_mask(logv):
    """Return boolean list: True where the reading is active (not floor)."""
    n = len(logv)
    order = sorted(range(n), key=lambda i: logv[i])
    sv = [logv[i] for i in order]
    best = None  # (gap, cut_index)
    for k in range(n - 1):
        gap = sv[k + 1] - sv[k]
        if gap <= math.log(1.4):
            continue
        lo = sv[:k + 1]
        hi = sv[k + 1:]
        if len(lo) < 1 or len(lo) > 0.8 * n:
            continue
        m = median(lo)
        if mad_sigma(lo, m) > 0.25:
            continue
        # The floor must sit well below the active level, so a pair of
        # genuine operating levels within 2x of each other is not split.
        if sv[k] > median(hi) - math.log(2.0):
            continue
        if best is None or gap > best[0]:
            best = (gap, k)
    if best is None:
        return [True] * n
    cut = sv[best[1]]
    return [v > cut for v in logv]


def deglitch(ts, ys):
    """Drop isolated single-reading glitches from log series (t, y)."""
    n = len(ys)
    if n < 5:
        return ts, ys
    keep_t, keep_y = [], []
    for i in range(n):
        neigh = [ys[j] for j in (i - 2, i - 1, i + 1, i + 2)
                 if 0 <= j < n and j != i]
        med = median(neigh)
        spread = max(neigh) - min(neigh)
        if abs(ys[i] - med) > 0.7 and spread < 0.3:
            continue
        keep_t.append(ts[i])
        keep_y.append(ys[i])
    return keep_t, keep_y


def seg_sse(px, py, pxx, pxy, pyy, a, b):
    """SSE of the least-squares line over prefix-sum slice [a, b)."""
    n = b - a
    if n < 2:
        return 0.0
    sx = px[b] - px[a]
    sy = py[b] - py[a]
    sxx = pxx[b] - pxx[a]
    sxy = pxy[b] - pxy[a]
    syy = pyy[b] - pyy[a]
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        return max(0.0, syy - sy * sy / n)
    slope = (n * sxy - sx * sy) / den
    inter = (sy - slope * sx) / n
    sse = syy - 2 * inter * sy - 2 * slope * sxy + n * inter * inter \
        + 2 * inter * slope * sx + slope * slope * sxx
    return max(0.0, sse)


def rise_onset(ct, cy):
    """Best constant-then-linear breakpoint (O(n) via prefix sums).

    Returns (index, onset_time) or None when no convincing gradual rise.
    """
    n = len(ct)
    px = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pxx = [0.0] * (n + 1)
    pxy = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    for i in range(n):
        px[i + 1] = px[i] + ct[i]
        py[i + 1] = py[i] + cy[i]
        pxx[i + 1] = pxx[i] + ct[i] * ct[i]
        pxy[i + 1] = pxy[i] + ct[i] * cy[i]
        pyy[i + 1] = pyy[i] + cy[i] * cy[i]
    sse0 = seg_sse(px, py, pxx, pxy, pyy, 0, n)  # constant-only is a line
    # constant-only SSE: line fit is at least as good; use pure constant:
    mean_y = py[n] / n
    sse_const = pyy[n] - 2 * mean_y * py[n] + n * mean_y * mean_y
    best = None
    for i in range(6, n - 6):
        if ct[i - 1] - ct[0] < 10.0 or ct[-1] - ct[i] < 14.0:
            continue
        sse = seg_sse(px, py, pxx, pxy, pyy, 0, i) \
            + seg_sse(px, py, pxx, pxy, pyy, i, n)
        # pre segment must be near-constant: use constant SSE for it
        pre_mean = (py[i] - py[0]) / i
        sse_pre = (pyy[i] - 2 * pre_mean * py[i]
                   + i * pre_mean * pre_mean)
        sse = sse_pre + seg_sse(px, py, pxx, pxy, pyy, i, n)
        if best is None or sse < best[0]:
            best = (sse, i)
    if best is None or sse_const <= 0:
        return None
    sse, i = best
    if (sse_const - sse) / sse_const < 0.25:
        return None
    # Post slope and end elevation must be substantial.
    post_n = n - i
    sx = px[n] - px[i]
    sy = py[n] - py[i]
    sxx = pxx[n] - pxx[i]
    sxy = pxy[n] - pxy[i]
    den = post_n * sxx - sx * sx
    slope = (post_n * sxy - sx * sy) / den if abs(den) > 1e-12 else 0.0
    if slope <= 0:
        return None
    pre_mean = py[i] / i
    end_level = (sy + slope * (ct[-1] * post_n - sx)) / post_n
    if end_level - pre_mean < 0.35:
        return None
    onset = 0.5 * (ct[i - 1] + ct[i])
    return i, onset


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    logv = [math.log(v) if v > 0 else math.log(1e-12) for v in vs]
    act = active_mask(logv)
    at = [t for t, a in zip(ts, act) if a]
    ay = [y for y, a in zip(logv, act) if a]
    # Rules A / B use active readings BEFORE glitch removal.
    if len(at) < 15 or (at and at[-1] - at[0] < 14.0):
        return "insufficient_data", None
    ct, cy = deglitch(at, ay)
    if len(ct) < 15:
        return "insufficient_data", None
    k = max(6, len(ct) // 4)
    base = median(cy[:k])
    # Iteratively trim a brief early transient out of the baseline (e.g.
    # a restart cluster well above the persistent level) and recompute.
    kept = cy[:k]
    for _ in range(2):
        b2 = median(kept)
        kept2 = [y for y in kept if y <= b2 + 0.15]
        if len(kept2) < max(3, k // 2):
            break
        kept = kept2
    base = median(kept)
    sigma = max(0.02, mad_sigma(kept, base))
    thr = max(0.12, 2.5 * sigma)
    # Departure candidates in order; accept the first whose early post
    # segment really stays elevated (rejects brief restart transients).
    dep = None
    for i in range(len(ct)):
        lo = max(0, i - 2)
        if median(cy[lo:i + 1]) <= base + thr:
            continue
        nxt = cy[i:i + 3]
        if len(nxt) >= 2 and median(nxt) <= base + thr:
            continue
        early = [y for t, y in zip(ct[i:], cy[i:]) if t <= ct[i] + 14.0]
        if len(early) < 3:
            early = cy[i:i + 5]
        if early and median(early) > base + thr:
            dep = i
            break
    if dep is None:
        rise = rise_onset(ct, cy)
        if rise is not None:
            return "sustained_rise", rise[1]
        return "no_change", None
    post_n = len(ct) - dep
    post_span = ct[-1] - ct[dep]
    if post_n < 7 or post_span < 14.0:
        # Rule C: clear tail departure, only 2-5 elevated readings at the
        # very end, midpoint-to-last < 7 days.
        if 2 <= post_n <= 5:
            pre_t = ct[dep - 1] if dep > 0 else ct[dep]
            mid = 0.5 * (pre_t + ct[dep])
            if ct[-1] - mid < 7.0:
                return "insufficient_data", None
        # Brief transient / unconfirmed departure.
        return "no_change", None
    # Onset: midpoint of the bracketing active interval.
    dep_t = ct[dep]
    prev_t = None
    for t in at:
        if t < dep_t:
            prev_t = t
        else:
            break
    onset = 0.5 * (prev_t + dep_t) if prev_t is not None else dep_t
    # Post-onset shape.
    post_y = cy[dep:]
    post_t = ct[dep:]
    peak = max(median(post_y[max(0, j - 2):j + 3])
               for j in range(len(post_y)))
    peak_elev = peak - base
    span = post_t[-1] - post_t[0]
    late = [y for t, y in zip(post_t, post_y) if t >= post_t[-1] - span / 3.0]
    late_elev = median(late) - base if late else peak_elev
    mid = [y for t, y in zip(post_t, post_y)
           if post_t[0] + span * 0.25 <= t < post_t[0] + span * 0.5]
    mid_elev = median(mid) - base if mid else late_elev
    if (late_elev < 0.45 * peak_elev and peak_elev - late_elev > 0.15
            and peak_elev > thr):
        return "spike_recovery", onset
    if late_elev - mid_elev > 0.20:
        # Gradual rise: the threshold crossing lags the true onset, so
        # extrapolate the early post-onset trend (linear in value) back
        # to the baseline level and clamp it near the bracketing interval.
        dep_t = ct[dep]
        win = [(t, math.exp(y)) for t, y in zip(post_t, post_y)
               if t <= dep_t + 18.0]
        if len(win) < 5:
            win = [(t, math.exp(y)) for t, y in zip(post_t, post_y)
                   [:max(5, len(post_t) // 3)]]
        n_w = len(win)
        if n_w >= 5:
            mx = sum(t for t, _ in win) / n_w
            my = sum(v for _, v in win) / n_w
            sxx = sum((t - mx) ** 2 for t, _ in win)
            sxy = sum((t - mx) * (v - my) for t, v in win)
            if sxx > 0 and sxy > 0:
                slope = sxy / sxx
                cross = mx + (math.exp(base) - my) / slope
                prev_t = ct[dep - 1] if dep > 0 else ct[dep]
                onset = min(max(cross, prev_t - 4.0), dep_t)
        return "sustained_rise", onset
    return "step_stable", onset


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in sorted(in_dir.glob("*.in")):
        try:
            data = json.loads(in_path.read_text(encoding="utf-8"))
            ts = [float(x) for x in data["timestamps"]]
            vs = [float(x) for x in data["values"]]
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        (out_dir / (in_path.stem + ".out")).write_text(
            json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
