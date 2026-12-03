"""Vibration trend classification and onset estimation (make.fun program/v1).

Reads each .in JSON file ({timestamps, values}) in MAKEFUN_INPUT_DIR and writes
{label, onset_time} to the matching .out file in MAKEFUN_OUTPUT_DIR.
Pure Python standard library, fully deterministic.
"""
import json
import math
import os
from statistics import median

LOG = math.log


def active_mask(vals):
    """Split off the low 'floor' readings logged while the machine is inactive.

    Floor readings form a tight low cluster separated from the active readings
    by a clear multiplicative gap. Returns a list of booleans (True = active).
    """
    n = len(vals)
    if n < 4:
        return [True] * n
    srt = sorted(vals)
    def _med_sorted(a, lo, hi):
        # median of srt[lo:hi] in O(1) (srt already sorted)
        ln = hi - lo
        mid = lo + ln // 2
        if ln % 2:
            return a[mid]
        return (a[mid - 1] + a[mid]) / 2.0
    best = None
    maxk = n - 5
    for k in range(3, maxk + 1):
        if srt[k - 1] <= 0:
            continue
        gap = srt[k] / srt[k - 1]
        if gap < 1.45:
            continue
        spread = srt[k - 1] / srt[0]
        if not ((spread <= 3.2 and gap >= 1.45) or (spread <= 4.6 and gap >= 1.6)):
            continue
        if _med_sorted(srt, k, n) / _med_sorted(srt, 0, k) < 2.2:
            continue
        if best is None or gap > best[0]:
            best = (gap, k)
    if best is None:
        return [True] * n
    thr = srt[best[1] - 1]
    return [x > thr for x in vals]


def deglitch(ys):
    """Mark isolated sensor glitches in a log-value series.

    A reading is a glitch when it sits far from the local median while its two
    immediate neighbours agree with each other (so step edges and multi-reading
    spikes are never marked). Edge readings need a larger deviation.
    """
    m = len(ys)
    keep = [True] * m
    if m < 5:
        return keep
    dev = LOG(3.2)
    agree = LOG(1.6)
    near = LOG(1.8)
    for i in range(m):
        lo = max(0, i - 3)
        hi = min(m, i + 4)
        nb = [ys[j] for j in range(lo, hi) if j != i]
        med = median(nb)
        if abs(ys[i] - med) <= dev:
            continue
        if 0 < i < m - 1:
            if (abs(ys[i - 1] - ys[i + 1]) < agree
                    and abs(ys[i - 1] - med) < near
                    and abs(ys[i + 1] - med) < near):
                keep[i] = False
        else:
            # Edge reading: a glitch only when it also disagrees with its
            # single neighbour (a multi-reading tail departure agrees).
            nb1 = ys[1] if i == 0 else ys[m - 2]
            if abs(ys[i] - med) > LOG(4.0) and abs(ys[i] - nb1) > near:
                keep[i] = False
    return keep


def rolling_median(ys, w=5):
    m = len(ys)
    if m < w:
        return list(ys)
    half = w // 2
    out = []
    for i in range(m):
        lo = max(0, i - half)
        hi = min(m, i + half + 1)
        out.append(median(ys[lo:hi]))
    return out


def make_blocks(ts, ys, maxb=300):
    """Compress the series into <= maxb blocks of near-equal counts.

    Each block: (median time, median log value, count, first index, last index).
    """
    m = len(ts)
    nb = min(m, maxb)
    out = []
    for b in range(nb):
        a = int(b * m / nb)
        c = int((b + 1) * m / nb)
        if c <= a:
            c = a + 1
        out.append((median(ts[a:c]), median(ys[a:c]), c - a, a, c - 1))
    return out


def _gates(ta, onset):
    """Brief confirmation gates on the full active timestamps, with a small
    tolerance for onset estimation error (the brief's gates bind the true
    onset; the estimate can shave a day or two off a span)."""
    pre = [x for x in ta if x < onset]
    post = [x for x in ta if x >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 9.0:
        return False
    if post[-1] - post[0] < 12.5:
        return False
    return True


def _rule_c(ta, ts, ys, dep):
    """Rule C: a clear upward departure only at the very end, 2-5 elevated
    active readings after excluding glitches, C time-span under 7 days.
    Time calculations use the full active timestamps."""
    m = len(ys)
    for k in range(2, 6):
        if m - k < 8:
            continue
        suffix = ys[m - k:]
        rest = ys[:m - k]
        base_med = median(rest)
        if min(suffix) <= base_med + dep:
            continue
        # not a return to an earlier high regime: the suffix must clear the
        # rest of the series almost entirely (second-largest reading as the
        # robust ceiling, so one glitch in the rest cannot block it)
        srt = sorted(rest)
        if min(suffix) <= srt[-2] + 0.2 * dep:
            continue
        first_elev_t = ts[m - k]
        idx = None
        for i in range(len(ta)):
            if ta[i] == first_elev_t:
                idx = i
                break
        if idx is None or idx == 0:
            continue
        last_pre_t = ta[idx - 1]
        cspan = ta[-1] - (last_pre_t + first_elev_t) / 2.0
        if cspan < 7.0:
            return True
    return False


def _find_departure(ms, base, dep, start):
    """First index >= start where the smoothed series rises above base + dep
    and mostly stays above base + 0.35*dep for the next few readings."""
    m = len(ms)
    low = base + 0.35 * dep
    for i in range(start, m):
        if ms[i] > base + dep:
            nxt = ms[i:i + 4]
            if sum(1 for x in nxt if x > low) >= min(3, len(nxt)):
                return i
    return None


def _excursion_end(ms, base, start):
    """End of the excursion that starts at `start`: the first index after the
    running peak where the smoothed series has fallen back by more than half
    of the peak's rise above the baseline. Returns len(ms) when the series
    never falls back (a lasting change)."""
    m = len(ms)
    peak = ms[start]
    for i in range(start + 1, m):
        if ms[i] > peak:
            peak = ms[i]
        elif ms[i] < peak - 0.5 * (peak - base):
            return i
    return m


def _evaluate(ts, ys, ms, ta, d, base, gain_min, dep):
    """Judge one departure candidate at shape index d.

    The candidate is the excursion that starts at d: the stretch until the
    smoothed series returns to the baseline (or the series end). Returns
    (label, onset) for a confirmed change, ('resume', index) when the
    excursion is a temporary effect and the search should continue after it,
    or None when no change should be reported at all.
    """
    m = len(ts)
    pre_ys = ys[:d]
    pre_med = median(pre_ys)
    r = _excursion_end(ms, base, d)
    exc_peak = max(ms[d:r]) if r > d else max(ms[d:])
    gain = exc_peak - pre_med
    if gain < gain_min:
        return ('resume', r)
    dep_on = max(dep, 0.10 * gain)
    # Novelty: the new level must not already fill the middle of the pre
    # segment (recurring operating levels). Excursions at the very start (a
    # start transient) and the transition tail do not count.
    hi_line = pre_med + 0.7 * gain
    pc = len(pre_ys)
    mid = [pre_ys[i] for i in range(int(0.15 * pc), int(0.85 * pc))]
    if mid:
        frac = sum(1 for y in mid if y > hi_line) / len(mid)
        if frac >= 0.18:
            return ('resume', r)
    if r < m:
        # Onset for a spike: the first crossing of the onset line.
        onset = (ts[d - 1] + ts[d]) / 2.0 if d > 0 else ts[0]
        for i in range(d, r):
            if ms[i] > base + dep_on:
                onset = (ts[i - 1] + ts[i]) / 2.0 if i > 0 else ts[0]
                break
        return _spike(ts, ys, ms, ta, d, r, onset, pre_ys, pre_med, gain, dep)
    # Onset for a lasting change: the last touch of the onset line before
    # the climb passes half the gain (an upward-wandering baseline must not
    # pull the estimate early; plateau wobble after the climb is decisive
    # must not push it late). A line fitted to the climb zone and
    # extrapolated back to the pre level corrects the lag on slow-starting
    # (accelerating) rises; it may only move the estimate earlier, and never
    # before the departure's own neighbourhood.
    onset = (ts[d - 1] + ts[d]) / 2.0 if d > 0 else ts[0]
    level_hi = pre_med + dep_on + 0.5 * gain
    h = m
    for i in range(d, m):
        if ms[i] > level_hi:
            h = i
            break
    i_touch = d
    for i in range(d, h):
        if ms[i] <= base + dep_on:
            onset = (ts[i] + ts[i + 1]) / 2.0 if i + 1 < m else ts[i]
            i_touch = i
    climb = [(ts[i], ms[i]) for i in range(i_touch, m)
             if pre_med + 0.15 * gain <= ms[i] <= pre_med + 0.85 * gain]
    if len(climb) >= 3:
        # Fit the climb twice: in log space (exponential rises) and in value
        # space (linear rises). Each extrapolation is biased early for the
        # other shape, so take the later crossing; it may only move the
        # estimate earlier than the last touch, never before the departure.
        fits = []
        for pts in (climb, [(x, math.exp(y)) for x, y in climb]):
            n_c = len(pts)
            mt = sum(p[0] for p in pts) / n_c
            my = sum(p[1] for p in pts) / n_c
            den = sum((p[0] - mt) ** 2 for p in pts)
            if den <= 0:
                continue
            b_slope = sum((p[0] - mt) * (p[1] - my) for p in pts) / den
            if b_slope <= 1e-9:
                continue
            target = pre_med if pts is climb else math.exp(pre_med)
            fits.append(mt + (target - my) / b_slope)
        if fits:
            t_fit = max(fits)
            max_back = 0.6 * (ts[-1] - ts[d])
            if ts[0] <= t_fit < onset and onset - t_fit <= max_back:
                onset = t_fit
    # The excursion never returns: step or rise.
    if not _gates(ta, onset):
        return None
    post_ys = ys[d:]
    label = 'step_stable'
    if len(post_ys) >= 8:
        q = len(post_ys) // 4
        q2 = median(post_ys[q:2 * q])
        q4 = median(post_ys[3 * q:])
        ch = max(2, len(post_ys) // 7)
        end_rise = median(post_ys[-ch:]) - median(post_ys[-2 * ch:-ch])
        if (q4 - q2 > max(0.10, 0.18 * gain)
                or end_rise > max(0.06, 0.08 * gain)):
            label = 'sustained_rise'
    return label, onset


def _spike(ts, ys, ms, ta, d, r, onset, pre_ys, pre_med, gain, dep):
    """The excursion [d, r) rose and came back: a spike if it recovers to the
    pre segment's own range; a restart transient (decaying, right after a
    long gap) resumes the search instead."""
    after = ys[r:]
    if len(after) < 3:
        return ('resume', r)
    srt = sorted(pre_ys)
    q85 = srt[min(len(srt) - 1, int(0.85 * len(srt)))]
    if median(after) > q85 + 0.1:
        return ('resume', r)
    if median(after) > max(ms[d:r]) - 0.35 * gain:
        return ('resume', r)
    if d > 0 and ts[d] - ts[d - 1] >= 4.0:
        seg = ys[d:r]
        if len(seg) >= 4:
            half = max(1, len(seg) // 2)
            if median(seg[half:]) < median(seg[:half]) - 0.3 * gain:
                return ('resume', r)
    if not _gates(ta, onset):
        return ('resume', r)
    # A similar elevation later in the series means recurring operating
    # levels, not a one-off spike.
    base2 = median(pre_ys)
    start2 = r
    while start2 < len(ts):
        d2 = _find_departure(ms, base2, dep, start2)
        if d2 is None:
            break
        r2 = _excursion_end(ms, base2, d2)
        peak2 = max(ms[d2:r2]) if r2 > d2 else max(ms[d2:])
        if peak2 - base2 >= 0.6 * gain:
            return None
        if r2 <= start2:
            break
        start2 = r2
    return 'spike_recovery', onset


def classify(t, v):
    n = len(t)
    act = active_mask(v)
    ta = [t[i] for i in range(n) if act[i]]
    va = [v[i] for i in range(n) if act[i]]
    # Rules A and B take precedence regardless of shape.
    if len(ta) < 15:
        return 'insufficient_data', None
    if ta[-1] - ta[0] < 14.0:
        return 'insufficient_data', None
    # Shape series: active readings minus isolated glitches, in log space.
    ys_all = [LOG(x) for x in va]
    keep = deglitch(ys_all)
    ts = [ta[i] for i in range(len(ta)) if keep[i]]
    ys = [ys_all[i] for i in range(len(ta)) if keep[i]]
    m = len(ys)
    if m < 12:
        return 'no_change', None
    win = 5 if m <= 1500 else 11
    ms = rolling_median(ys, win)
    resid = [abs(ys[i] - ms[i]) for i in range(m)]
    s = max(0.02, 1.4826 * median(resid))
    gain_min = max(0.16, 3.0 * s)
    dep = max(0.10, 2.2 * s)
    w = max(6, min(m // 4, 60))
    base = median(ys[:w])
    start = 0
    attempts = 0
    while attempts < 8:
        d = _find_departure(ms, base, dep, start)
        if d is None:
            break
        if d < 6:
            # Too few readings before it to ever confirm a change here; skip
            # past this excursion (e.g. a start transient) and keep looking.
            nxt = _excursion_end(ms, base, d)
            if nxt <= start:
                break
            start = nxt
            continue
        r_pre = _excursion_end(ms, base, d)
        peak_pre = max(ms[d:r_pre]) if r_pre > d else max(ms[d:])
        res = _evaluate(ts, ys, ms, ta, d, base, gain_min, dep)
        if res is None:
            break
        if res[0] == 'resume':
            if res[1] <= start:
                break
            # Noise blips below the gain floor do not consume the budget.
            if peak_pre - median(ys[:d]) >= gain_min:
                attempts += 1
            start = res[1]
            continue
        return res
    if _rule_c(ta, ts, ys, dep):
        return 'insufficient_data', None
    return 'no_change', None


def main():
    indir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outdir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(outdir, exist_ok=True)
    for name in sorted(os.listdir(indir)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(indir, name), 'r', encoding='utf-8') as f:
            data = json.load(f)
        label, onset = classify(data['timestamps'], data['values'])
        out = {'label': label, 'onset_time': onset}
        stem = name[:-3]
        with open(os.path.join(outdir, stem + '.out'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(out) + '\n')


if __name__ == '__main__':
    main()
