"""Core ECG signal processing shared by training and (ported to) the browser app.

Every function here has a line-for-line counterpart in app/engine.js, so the
metrics reported by evaluate.py describe the code that actually runs in the
browser. Keep the two files in step; tests/test_parity.py checks that.
"""
import numpy as np

FS = 360


def _biquad_coeffs(kind, fc, fs, q=0.7071067811865476):
    """RBJ cookbook coefficients (normalised so a0 = 1)."""
    w0 = 2.0 * np.pi * fc / fs
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q)
    if kind == "lp":
        b0 = (1.0 - cos_w0) / 2.0
        b1 = 1.0 - cos_w0
        b2 = b0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif kind == "hp":
        b0 = (1.0 + cos_w0) / 2.0
        b1 = -(1.0 + cos_w0)
        b2 = b0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    else:
        raise ValueError(kind)
    return np.array([b0 / a0, b1 / a0, b2 / a0]), np.array([1.0, a1 / a0, a2 / a0])


def _biquad_pass(x, b, a):
    y = np.empty_like(x)
    x1 = x2 = 0.0
    y1 = y2 = 0.0
    b0, b1, b2 = b
    a1, a2 = a[1], a[2]
    for i in range(x.shape[0]):
        xi = x[i]
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1
        x1 = xi
        y2 = y1
        y1 = yi
        y[i] = yi
    return y


def bandpass(x, fs=FS, lo=5.0, hi=15.0):
    """5-15 Hz, zero phase: each biquad is run forward then backward."""
    b, a = _biquad_coeffs("hp", lo, fs)
    y = _biquad_pass(x, b, a)
    y = _biquad_pass(y[::-1], b, a)[::-1].copy()
    b, a = _biquad_coeffs("lp", hi, fs)
    y = _biquad_pass(y, b, a)
    y = _biquad_pass(y[::-1], b, a)[::-1].copy()
    return y


def highpass_baseline(x, fs=FS, fc=0.5):
    b, a = _biquad_coeffs("hp", fc, fs)
    y = _biquad_pass(x, b, a)
    return _biquad_pass(y[::-1], b, a)[::-1].copy()


def _moving_average(x, w):
    if w < 1:
        w = 1
    c = np.concatenate(([0.0], np.cumsum(x)))
    out = np.empty_like(x)
    half = w // 2
    for i in range(x.shape[0]):
        lo = i - half
        hi = i + half + 1
        if lo < 0:
            lo = 0
        if hi > x.shape[0]:
            hi = x.shape[0]
        out[i] = (c[hi] - c[lo]) / (hi - lo)
    return out


def detect_rpeaks(x, fs=FS):
    """Pan-Tompkins style detector. Returns sample indices of R peaks (ascending)."""
    bp = bandpass(x, fs)
    d = np.zeros_like(bp)
    # 5-point derivative (Pan-Tompkins): (2x[n] + x[n-1] - x[n-3] - 2x[n-4]) / 8
    for i in range(4, bp.shape[0]):
        d[i] = (2.0 * bp[i] + bp[i - 1] - bp[i - 3] - 2.0 * bp[i - 4]) / 8.0
    sq = d * d
    integ = _moving_average(sq, int(round(0.12 * fs)))

    n = integ.shape[0]
    # Local envelope: running maximum over 2 s, tracked with a decaying peak.
    env = np.zeros(n)
    run_max = 0.0
    decay = np.exp(-1.0 / (2.0 * fs))
    for i in range(n):
        v = integ[i]
        run_max = max(v, run_max * decay)
        env[i] = run_max

    refractory = int(round(0.20 * fs))
    peaks = []
    i = 1
    last = -refractory
    thr_frac = 0.30
    while i < n - 1:
        # candidate: local maximum of the integrated signal
        if integ[i] >= integ[i - 1] and integ[i] > integ[i + 1]:
            thr = thr_frac * env[i]
            if integ[i] > thr and (i - last) >= refractory:
                peaks.append(i)
                last = i
                i += refractory
                continue
        i += 1

    # Plateau problem: integrated signal can stay flat on top of a QRS.
    peaks = np.array(sorted(set(int(p) for p in peaks)))

    # Search-back: if a gap is longer than 1.6x the running median RR, look for a
    # missed beat at a lower threshold inside that gap.
    if peaks.size >= 3:
        rr = np.diff(peaks)
        med = float(np.median(rr))
        extra = []
        for k in range(len(peaks) - 1):
            gap = peaks[k + 1] - peaks[k]
            if gap > 1.6 * med:
                lo = peaks[k] + refractory
                hi = peaks[k + 1] - refractory
                if hi > lo:
                    seg = integ[lo:hi]
                    j = int(np.argmax(seg))
                    if seg[j] > 0.12 * env[lo + j]:
                        extra.append(lo + j)
        if extra:
            peaks = np.array(sorted(set(list(peaks) + extra)))

    # Refine to the dominant deflection of the band-passed signal (+-40 ms).
    refined = []
    w = int(round(0.04 * fs))
    for p in peaks:
        lo = max(0, p - w)
        hi = min(n, p + w + 1)
        seg = np.abs(bp[lo:hi])
        refined.append(lo + int(np.argmax(seg)))
    out = []
    for p in sorted(refined):
        if not out or p - out[-1] >= int(round(0.20 * fs)):
            out.append(p)
    return np.array(out, dtype=np.int64), bp


def rr_features(peaks, fs=FS):
    """RR interval features for each peak, matching feature 1-4 of the model."""
    n = len(peaks)
    rr = np.full(n, np.nan)
    for i in range(1, n):
        rr[i] = (peaks[i] - peaks[i - 1]) / fs
    # running median of the previous 8 RR intervals
    med = np.full(n, np.nan)
    for i in range(n):
        hist = rr[max(1, i - 8):i]
        hist = hist[~np.isnan(hist)]
        if hist.size >= 3:
            med[i] = float(np.median(hist))
        elif hist.size:
            med[i] = float(hist[-1])
    prev = np.full(n, np.nan)
    nxt = np.full(n, np.nan)
    for i in range(1, n):
        prev[i] = rr[i]
    for i in range(n - 1):
        nxt[i] = rr[i + 1]
    return prev, nxt, med


MORPH_BINS = 24
MORPH_PRE = int(round(0.10 * FS))
MORPH_POST = int(round(0.14 * FS))
MORPH_LEN = MORPH_PRE + MORPH_POST + 1


def morph_window(x, r, fs=FS):
    """Resample the beat window (R-100ms .. R+140ms) to MORPH_BINS by averaging,
    then normalise by peak-to-peak amplitude. Returns zeros when out of range."""
    out = np.zeros(MORPH_BINS)
    lo = r - MORPH_PRE
    hi = r + MORPH_POST + 1
    if lo < 0 or hi > x.shape[0]:
        return out, 0.0
    seg = x[lo:hi]
    amp = float(np.max(seg) - np.min(seg))
    if amp <= 0:
        return out, 0.0
    idx = np.linspace(0, seg.shape[0] - 1, MORPH_BINS + 1).astype(int)
    binned = np.array([seg[idx[j]:idx[j + 1]].mean() if idx[j + 1] > idx[j] else seg[idx[j]]
                       for j in range(MORPH_BINS)])
    return binned / amp, amp


def beat_features(x, bp, peaks):
    """Feature matrix (one row per detected beat) exactly as the app computes it."""
    prev, nxt, med = rr_features(peaks, FS)
    rows = []
    for k, r in enumerate(peaks):
        lo, hi = max(0, r - int(0.06 * FS)), min(x.shape[0], r + int(0.08 * FS) + 1)
        seg = x[lo:hi]
        amp = float(seg.max() - seg.min()) if seg.size else 0.0
        base = float(np.median(x[max(0, r - int(0.25 * FS)):max(1, r - int(0.10 * FS))])) if r > int(0.25 * FS) else 0.0
        area = float(np.sum(np.abs(seg - base))) / FS * 1000.0 / max(amp, 1e-6)
        slope = float(np.max(np.abs(np.diff(seg)))) if seg.size > 1 else 0.0
        # QRS width from the band-passed envelope
        wlo, whi = max(0, r - int(0.12 * FS)), min(bp.shape[0], r + int(0.12 * FS))
        env = np.abs(bp[wlo:whi])
        peak = float(env.max()) if env.size else 0.0
        if peak > 0:
            above = env > 0.25 * peak
            width_ms = float(np.sum(above)) / FS * 1000.0
        else:
            width_ms = 0.0
        # noise: rms of band-passed signal before the beat
        nlo = max(0, r - int(0.30 * FS))
        noise = float(np.sqrt(np.mean(bp[nlo:max(nlo + 1, r - int(0.15 * FS))] ** 2))) if r > int(0.30 * FS) else 0.0
        m, mamp = morph_window(x, r)
        rr_ratio = (prev[k] / med[k]) if (not np.isnan(prev[k]) and not np.isnan(med[k]) and med[k] and med[k] > 0) else 0.0
        hr = 60.0 / med[k] if (not np.isnan(med[k]) and med[k] > 0) else 0.0
        rows.append(np.concatenate([[
            prev[k] if not np.isnan(prev[k]) else 0.0,
            nxt[k] if not np.isnan(nxt[k]) else 0.0,
            rr_ratio,
            hr,
            amp,
            slope,
            width_ms,
            noise,
            area,
            float(np.sign(seg[int(len(seg) / 2)] if len(seg) else 0.0)),
            mamp,
        ], m]))
    return np.array(rows) if rows else np.zeros((0, 11 + MORPH_BINS)), np.array(
        [np.nan if np.isnan(v) else v for v in prev])
