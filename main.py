"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line {"timestamps": [...], "values": [...]} from each
.in file in MAKEFUN_INPUT_DIR (default /input) and writes one UTF-8 JSON
line {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output), using the same stem.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  onset_time is a finite number inside the input time
range for a change, otherwise null.

Approach, in brief: inactive floor readings (a low plateau logged while
the sensor is idle) are separated from the active series by the largest
log-scale gap in the sorted values.  The active series is summarised by
7-reading rolling medians; a baseline and a noise-aware threshold are
derived from the low quantiles of those window levels.  The first window
run that stays clearly above the threshold marks a candidate departure,
whose onset is placed midway between the bracketing readings.  The
candidate is then judged against the pre-change scatter, the amount of
post-change evidence, and the shape of the post-change windows, which
separates a lasting rise, a step to a plateau, and a spike that recovers.
A short trailing elevation with too little follow-up is insufficient_data
rather than a change.  Isolated glitches never decide anything on their
own: every decision needs several readings over several days.

Python 3.13 standard library only.  Deterministic: the same input bytes
always produce the same output bytes.  Never crashes on odd input: any
unreadable case still yields a valid answer and exit code 0.
"""

import json
import math
import os
import statistics

WINDOW = 7            # readings per rolling-median window
WINDOW_MAX_SPAN = 30.0  # days; a window may not stretch further than this
MIN_ACTIVE = 15       # rule A: fewer active readings -> insufficient_data
MIN_SPAN = 14.0       # rule B: active span under this -> insufficient_data
MIN_PRE = 6           # readings strictly before onset a change needs
MIN_PRE_SPAN = 10.0   # days those pre-onset readings must span
MIN_POST = 7          # readings at/after onset a change needs
MIN_POST_SPAN = 14.0  # days the post-onset group must span


def _median(xs):
    return statistics.median(xs)


def _quantile(sorted_xs, q):
    """Linear-interpolated quantile of an already sorted list."""
    n = len(sorted_xs)
    if n == 1:
        return sorted_xs[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def _active_indices(times, values):
    """Drop low floor readings logged during inactive periods.

    The sorted values are scanned for the widest log10 gap.  When the
    gap is wide enough and both sides are sizeable, the low side is an
    inactive floor -- unless the low readings form the opening block of
    the series and the high side already spans a fortnight, in which
    case the low start is a genuine early regime and everything stays.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    ordered = [values[i] for i in order]
    widest = 0.0
    cut = None
    for a, b in zip(ordered, ordered[1:]):
        if a <= 0 or b <= 0:
            continue
        gap = math.log10(b) - math.log10(a)
        if gap > widest:
            widest, cut = gap, (a, b)
    if cut is None or widest < 0.15:
        return list(range(len(values)))
    low = [i for i, x in enumerate(values) if x < cut[1]]
    high = [i for i, x in enumerate(values) if x >= cut[1]]
    if len(low) < 3 or len(high) < 10:
        return list(range(len(values)))
    low_med = _median([values[i] for i in low])
    high_med = _median([values[i] for i in high])
    high_times = [times[i] for i in high]
    opening_block = low == list(range(len(low)))
    genuine_start = (
        opening_block
        and len(high) >= 7
        and max(high_times) - min(high_times) >= 14.0
        and high_med > 0
        and low_med / high_med >= 0.15
    )
    if genuine_start:
        return list(range(len(values)))
    return high


def _windows(times, values):
    """Rolling 7-reading medians: (centre time, level, start index)."""
    out = []
    n = len(times)
    for i in range(0, n - WINDOW + 1):
        if times[i + WINDOW - 1] - times[i] > WINDOW_MAX_SPAN:
            continue
        centre = (times[i] + times[i + WINDOW - 1]) / 2.0
        out.append((centre, _median(values[i:i + WINDOW]), i))
    return out


def _linfit(xs, ys):
    """Least-squares line; returns (intercept, slope, r2, median |resid|)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    inter = my - slope * mx
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    med_res = _median([abs(y - (inter + slope * x)) for x, y in zip(xs, ys)])
    return inter, slope, r2, med_res


def _peak_exceeds_pre(pre_levels, post_levels):
    """True when the post-change peak is clearly above pre-change scatter."""
    if len(pre_levels) < 5 or len(post_levels) < 3:
        return True
    base = _median(pre_levels)
    p90 = _quantile(sorted(pre_levels), 0.90)
    peak = _median(sorted(post_levels)[-3:])
    if base <= 0:
        return True
    return peak > max(1.08 * p90, 1.15 * base)


def _classify(times, values):
    keep = _active_indices(times, values)
    at = [times[i] for i in keep]
    av = [values[i] for i in keep]
    n = len(at)
    if n < MIN_ACTIVE:
        return "insufficient_data", None
    if at[-1] - at[0] < MIN_SPAN:
        return "insufficient_data", None

    wins = _windows(at, av)
    if not wins:
        return "no_change", None
    levels = [lv for _, lv, _ in wins]
    base = _quantile(sorted(levels), 0.20)
    med_lv = _median(levels)
    lower = [x for x in levels if x <= med_lv]
    mad = _median([abs(x - base) for x in lower]) if lower else 0.0
    rel = mad / base if base > 0 else 0.0
    thr = max(0.18, 2.5 * rel)
    lim = base * (1.0 + thr)

    search_from = 0
    while True:
        # First window run that stays above the threshold.
        j = None
        for jj in range(len(wins)):
            if wins[jj][2] < search_from:
                continue
            if wins[jj][1] > lim and _median(
                [w[1] for w in wins[jj:jj + 5]]
            ) > lim:
                j = jj
                break
        if j is None:
            break
        # First reading past the window start that is itself elevated
        # and confirmed by the readings after it.
        start = max(0, wins[j][2] - 3)
        kk = None
        for k2 in range(start, n):
            if av[k2] > lim:
                nxt = av[k2 + 1:k2 + 4]
                if sum(1 for x in nxt if x > lim) >= 2:
                    kk = k2
                    break
        if kk is None:
            kk = wins[j][2]
        # Step back over at most two immediately preceding elevated
        # readings so the onset brackets the true departure.
        first = kk
        steps = 0
        while first > 0 and steps < 2 and av[first - 1] > lim:
            first -= 1
            steps += 1
        onset = (at[first - 1] + at[first]) / 2.0 if first > 0 else at[0]

        pre = [tt for tt in at if tt < onset]
        if len(pre) < MIN_PRE or (
            len(pre) >= 2 and pre[-1] - pre[0] < MIN_PRE_SPAN
        ):
            # Too little history: only a solid block of later elevated
            # readings makes this insufficient_data rather than noise.
            post_elev = [tt for tt, vv in zip(at, av)
                         if tt >= onset and vv > base * 1.3]
            if len(post_elev) >= 6:
                return "insufficient_data", None
            search_from = kk + 1
            continue

        post = [(tt, vv) for tt, vv in zip(at, av) if tt >= onset]
        post_span = at[-1] - onset
        post_wins = [(ct, lv) for ct, lv, _ in wins if ct >= onset]
        pre_wins = [(ct, lv) for ct, lv, _ in wins if ct < onset]
        if not _peak_exceeds_pre(
            [lv for _, lv in pre_wins], [lv for _, lv in post_wins]
        ):
            search_from = kk + 1
            continue
        if len(post) < MIN_POST or post_span < MIN_POST_SPAN:
            tail = [vv for _, vv in post]
            elev = [(tt, vv) for tt, vv in post if vv > base * 1.3]
            espan = elev[-1][0] - elev[0][0] if len(elev) >= 2 else 0.0
            if tail and tail[-1] > lim:
                return "insufficient_data", None
            if len(elev) >= 4 and espan >= 2.0:
                return "insufficient_data", None
            search_from = kk + 1
            continue
        if len(post_wins) < 3:
            return "insufficient_data", None

        base2 = base
        if len(pre_wins) >= 5:
            b2 = _median([lv for _, lv in pre_wins])
            if b2 > 0:
                base2 = b2
        plevels = [lv for _, lv in post_wins]
        peak = _median(sorted(plevels)[-3:])
        end = _median([lv for _, lv in post_wins[-5:]])
        m0 = len(post_wins) // 3
        m1 = (2 * len(post_wins)) // 3
        post_mid = (
            _median([lv for _, lv in post_wins[m0:m1]])
            if m1 > m0 else end
        )
        elev = [(tt, vv) for tt, vv in post if vv > base2 * 1.3]
        elev_span = elev[-1][0] - elev[0][0] if len(elev) >= 2 else 0.0
        hi_wins = [(ct, lv) for ct, lv in post_wins if lv > end * 1.25]
        hi_span = (
            hi_wins[-1][0] - hi_wins[0][0] if len(hi_wins) >= 2 else 0.0
        )

        # Spike that recovers: the end level is back near baseline
        # after a clear multi-day elevation.
        if (
            end / base2 <= 1.15
            and peak / base2 >= 1.3
            and len(elev) >= 4
            and elev_span >= 2.0
        ):
            return "spike_recovery", round(onset, 4)
        if end / base2 <= 1.15:
            search_from = kk + 1
            continue
        # Spike on top of a modest lasting lift: a tall early peak
        # that falls back toward a lower plateau.
        if (
            peak / end >= 1.30
            and end / base2 <= 1.6
            and peak / base2 >= 1.4
            and len(hi_wins) >= 3
            and hi_span >= 2.0
        ):
            return "spike_recovery", round(onset, 4)

        if end / post_mid >= 1.25:
            label = "sustained_rise"
        else:
            # How fast the post-change readings reach 90% of the end
            # level: a quick arrival is a step, a slow one a rise.
            target = base2 + 0.9 * (end - base2)
            post_idx = [i for i, tt in enumerate(at) if tt >= onset]
            m = None
            for ii, ri in enumerate(post_idx):
                if av[ri] >= target:
                    m = ii
                    break
            if m is None:
                m = len(post_idx) - 1
            frac = m / max(1, len(post_idx))
            label = "step_stable" if frac < 0.35 else "sustained_rise"

        if label == "sustained_rise":
            # A steady linear climb starts earlier than the first
            # clearly elevated reading: extrapolate the fitted line
            # back to the baseline, but never more than 3 weeks.
            best = None
            for fw in (post_wins[:15], post_wins):
                if len(fw) < 5:
                    continue
                fit = _linfit([ct for ct, _ in fw], [lv for _, lv in fw])
                if fit is not None and (best is None or fit[2] > best[2]):
                    best = fit
            if best is not None:
                inter, slope, r2, med_res = best
                slope_rel = slope / base2 if base2 > 0 else 0.0
                if (
                    0 < slope_rel < 0.06
                    and r2 > 0.6
                    and med_res <= 0.12 * (end - base2)
                ):
                    t_star = (base2 - inter) / slope
                    if onset - 21 <= t_star < onset and t_star >= at[0]:
                        onset = t_star
        if label == "step_stable":
            # A step can arrive as a fast ramp: the first clearly
            # elevated reading is then still mid-transition, so the
            # bracket midpoint predates the departure.  When the
            # rising edge crosses the midpoint between the pre-change
            # baseline and the post-change level shortly after the
            # bracket onset, place the onset at that crossing.
            mid = (base2 + end) / 2.0
            cross = None
            for i in range(1, len(at)):
                if at[i] <= onset:
                    continue
                if av[i - 1] < mid <= av[i]:
                    frac = (mid - av[i - 1]) / (av[i] - av[i - 1])
                    cross = at[i - 1] + frac * (at[i] - at[i - 1])
                    break
            if cross is not None and onset < cross <= onset + 2.0:
                onset = cross
        return label, round(onset, 4)

    # No window run confirmed a change.  A short, sharp run of elevated
    # readings that then recovers can still be a genuine spike.
    for s in range(n - 2):
        if av[s] <= lim:
            continue
        e = s
        while e + 1 < n and av[e + 1] > lim:
            e += 1
        if e - s + 1 < 3 or at[e] - at[s] < 2.0:
            continue
        recovered = False
        for r in range(e + 1, min(n - 1, e + 9)):
            if av[r] <= lim and av[r + 1] <= lim:
                recovered = True
                break
        if not recovered:
            continue
        onset = (at[s - 1] + at[s]) / 2.0 if s > 0 else at[0]
        pre = [tt for tt in at if tt < onset]
        if len(pre) < MIN_PRE or (
            len(pre) >= 2 and pre[-1] - pre[0] < MIN_PRE_SPAN
        ):
            continue
        post = [(tt, vv) for tt, vv in zip(at, av) if tt >= onset]
        if len(post) < MIN_POST or at[-1] - onset < MIN_POST_SPAN:
            continue
        pre_wins = [(ct, lv) for ct, lv, _ in wins if ct < onset]
        run_med = _median(av[s:e + 1])
        if len(pre_wins) >= 5:
            b1 = _median([lv for _, lv in pre_wins])
            p90 = _quantile(sorted([lv for _, lv in pre_wins]), 0.90)
            if b1 > 0 and run_med <= max(1.08 * p90, 1.15 * b1):
                continue
        return "spike_recovery", round(onset, 4)

    # Rule C: a clear upward departure only at the very end, with too
    # little follow-up to judge, is insufficient_data, not a change.
    m = 0
    for vv in reversed(av):
        if vv > lim:
            m += 1
        else:
            break
    if m >= 2:
        tail = av[n - m:]
        preceded_by_low = (n - m == 0) or (av[n - m - 1] <= lim)
        if _median(tail) > base * 1.35 and preceded_by_low:
            return "insufficient_data", None
    return "no_change", None


def _solve(payload):
    """Classify one parsed input object; never raises."""
    try:
        times = payload["timestamps"]
        values = payload["values"]
        if (
            not isinstance(times, list)
            or not isinstance(values, list)
            or len(times) != len(values)
            or len(times) == 0
        ):
            return "insufficient_data", None
        pairs = [
            (float(t), float(v))
            for t, v in zip(times, values)
            if math.isfinite(float(t)) and math.isfinite(float(v))
        ]
        if len(pairs) < len(times):
            return "insufficient_data", None
        ts = [p[0] for p in pairs]
        vs = [p[1] for p in pairs]
        label, onset = _classify(ts, vs)
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None:
                return label, ts[0]
            onset = min(max(onset, ts[0]), ts[-1])
            return label, onset
        return label, None
    except Exception:
        return "insufficient_data", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                payload = json.loads(fh.read())
            label, onset = _solve(payload)
        except Exception:
            label, onset = "insufficient_data", None
        line = json.dumps({"label": label, "onset_time": onset}) + "\n"
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
