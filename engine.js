/* engine.js — single-lead ECG: filtering, R-peak detection, beat features and a
 * small neural-network classifier. A line-for-line port of pipeline/ecg_core.py
 * and pipeline/train.py so that the numbers reported in the paper are produced by
 * the same code the browser runs. No dependencies, no network. */

const FS = 360;
const CLASSES = ["N", "S", "V", "O"];
const CLASS_LABEL = { N: "Normal", S: "Supraventricular", V: "Ventricular", O: "Other" };

function biquadCoeffs(kind, fc, fs, q = 0.7071067811865476) {
  const w0 = 2 * Math.PI * fc / fs;
  const cos = Math.cos(w0);
  const alpha = Math.sin(w0) / (2 * q);
  let b0, b1, b2;
  if (kind === "lp") { b0 = (1 - cos) / 2; b1 = 1 - cos; b2 = b0; }
  else if (kind === "hp") { b0 = (1 + cos) / 2; b1 = -(1 + cos); b2 = b0; }
  else throw new Error("kind");
  const a0 = 1 + alpha, a1 = -2 * cos, a2 = 1 - alpha;
  return { b: [b0 / a0, b1 / a0, b2 / a0], a: [1, a1 / a0, a2 / a0] };
}

function biquadPass(x, b, a) {
  const n = x.length, y = new Float64Array(n);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < n; i++) {
    const xi = x[i];
    const yi = b[0] * xi + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2;
    x2 = x1; x1 = xi; y2 = y1; y1 = yi; y[i] = yi;
  }
  return y;
}

function reverse(x) { const y = new Float64Array(x.length); for (let i = 0; i < x.length; i++) y[i] = x[x.length - 1 - i]; return y; }

function bandpass(x, fs = FS, lo = 5, hi = 15) {
  let { b, a } = biquadCoeffs("hp", lo, fs);
  let y = biquadPass(x, b, a);
  y = reverse(biquadPass(reverse(y), b, a));
  ({ b, a } = biquadCoeffs("lp", hi, fs));
  y = biquadPass(y, b, a);
  y = reverse(biquadPass(reverse(y), b, a));
  return y;
}

function movingAverage(x, w) {
  w = Math.max(1, w);
  const n = x.length, out = new Float64Array(n), c = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) c[i + 1] = c[i] + x[i];
  const half = Math.floor(w / 2);
  for (let i = 0; i < n; i++) {
    let lo = i - half, hi = i + half + 1;
    if (lo < 0) lo = 0;
    if (hi > n) hi = n;
    out[i] = (c[hi] - c[lo]) / (hi - lo);
  }
  return out;
}

/* numpy.median semantics: average of the two middle values for even lengths */
function median(arr) {
  const v = Array.from(arr).filter((z) => !Number.isNaN(z)).sort((p, q) => p - q);
  if (!v.length) return NaN;
  const m = v.length >> 1;
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

function detectRPeaks(x, fs = FS) {
  const bp = bandpass(x, fs);
  const n = bp.length;
  const d = new Float64Array(n);
  for (let i = 4; i < n; i++) d[i] = (2 * bp[i] + bp[i - 1] - bp[i - 3] - 2 * bp[i - 4]) / 8;
  const sq = new Float64Array(n);
  for (let i = 0; i < n; i++) sq[i] = d[i] * d[i];
  const integ = movingAverage(sq, Math.floor(0.12 * fs));

  const env = new Float64Array(n);
  let runMax = 0;
  const decay = Math.exp(-1 / (2 * fs));
  for (let i = 0; i < n; i++) { runMax = Math.max(integ[i], runMax * decay); env[i] = runMax; }

  const refractory = Math.floor(0.20 * fs);
  const thrFrac = 0.30;
  const peaks = [];
  let last = -refractory;
  let i = 1;
  while (i < n - 1) {
    if (integ[i] >= integ[i - 1] && integ[i] > integ[i + 1]) {
      if (integ[i] > thrFrac * env[i] && i - last >= refractory) {
        peaks.push(i); last = i; i += refractory; continue;
      }
    }
    i++;
  }

  if (peaks.length >= 3) {
    const diffs = [];
    for (let k = 1; k < peaks.length; k++) diffs.push(peaks[k] - peaks[k - 1]);
    const med = median(diffs);
    const extra = [];
    for (let k = 0; k < peaks.length - 1; k++) {
      const gap = peaks[k + 1] - peaks[k];
      if (gap > 1.6 * med) {
        const lo = peaks[k] + refractory, hi = peaks[k + 1] - refractory;
        if (hi > lo) {
          let j = 0, best = -Infinity;
          for (let t = lo; t < hi; t++) if (integ[t] > best) { best = integ[t]; j = t - lo; }
          if (best > 0.12 * env[lo + j]) extra.push(lo + j);
        }
      }
    }
    if (extra.length) {
      const all = peaks.concat(extra).sort((p, q) => p - q);
      peaks.length = 0;
      for (const p of all) if (!peaks.length || p !== peaks[peaks.length - 1]) peaks.push(p);
    }
  }

  const w = Math.floor(0.04 * fs);
  const refined = peaks.map((p) => {
    const lo = Math.max(0, p - w), hi = Math.min(n, p + w + 1);
    let j = lo, best = -1;
    for (let t = lo; t < hi; t++) { const v = Math.abs(bp[t]); if (v > best) { best = v; j = t; } }
    return j;
  });
  const out = [];
  const minGap = Math.floor(0.20 * fs);
  refined.sort((p, q) => p - q);
  for (const p of refined) if (!out.length || p - out[out.length - 1] >= minGap) out.push(p);
  return { peaks: Int32Array.from(out), bp };
}

const MORPH_BINS = 24;
const MORPH_PRE = Math.floor(0.10 * FS);
const MORPH_POST = Math.floor(0.14 * FS);

function morphWindow(x, r) {
  const out = new Float64Array(MORPH_BINS);
  const lo = r - MORPH_PRE, hi = r + MORPH_POST + 1;
  if (lo < 0 || hi > x.length) return { m: out, amp: 0 };
  let mx = -Infinity, mn = Infinity;
  for (let i = lo; i < hi; i++) { if (x[i] > mx) mx = x[i]; if (x[i] < mn) mn = x[i]; }
  const amp = mx - mn;
  if (amp <= 0) return { m: out, amp: 0 };
  const L = hi - lo;
  const idx = [];
  for (let j = 0; j <= MORPH_BINS; j++) idx.push(Math.floor(j * (L - 1) / MORPH_BINS));
  for (let j = 0; j < MORPH_BINS; j++) {
    const a = idx[j], b = idx[j + 1];
    let s = 0, c = 0;
    if (b > a) { for (let t = a; t < b; t++) { s += x[lo + t]; c++; } }
    else { s = x[lo + a]; c = 1; }
    out[j] = (s / c) / amp;
  }
  return { m: out, amp };
}

function beatFeatures(x, bp, peaks) {
  const n = peaks.length;
  const rr = new Float64Array(n).fill(NaN);
  for (let i = 1; i < n; i++) rr[i] = (peaks[i] - peaks[i - 1]) / FS;
  const med = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i++) {
    const hist = [];
    for (let k = Math.max(1, i - 8); k < i; k++) if (!Number.isNaN(rr[k])) hist.push(rr[k]);
    if (hist.length >= 3) med[i] = median(hist);
    else if (hist.length) med[i] = hist[hist.length - 1];
  }
  const prev = new Float64Array(n).fill(NaN), next = new Float64Array(n).fill(NaN);
  for (let i = 1; i < n; i++) prev[i] = rr[i];
  for (let i = 0; i < n - 1; i++) next[i] = rr[i + 1];

  const F = new Float64Array(n * 35);
  for (let k = 0; k < n; k++) {
    const r = peaks[k];
    const lo = Math.max(0, r - Math.floor(0.06 * FS));
    const hi = Math.min(x.length, r + Math.floor(0.08 * FS) + 1);
    let mx = -Infinity, mn = Infinity;
    for (let i = lo; i < hi; i++) { if (x[i] > mx) mx = x[i]; if (x[i] < mn) mn = x[i]; }
    const amp = hi > lo ? mx - mn : 0;

    let base = 0;
    if (r > Math.floor(0.25 * FS)) {
      const b0 = Math.max(0, r - Math.floor(0.25 * FS));
      const b1 = Math.max(1, r - Math.floor(0.10 * FS));
      const seg = [];
      for (let i = b0; i < b1; i++) seg.push(x[i]);
      base = median(seg);
    }
    let area = 0;
    for (let i = lo; i < hi; i++) area += Math.abs(x[i] - base);
    area = area / FS * 1000 / Math.max(amp, 1e-6);

    let slope = 0;
    for (let i = lo + 1; i < hi; i++) slope = Math.max(slope, Math.abs(x[i] - x[i - 1]));

    const wlo = Math.max(0, r - Math.floor(0.12 * FS));
    const whi = Math.min(bp.length, r + Math.floor(0.12 * FS));
    let peak = 0;
    for (let i = wlo; i < whi; i++) peak = Math.max(peak, Math.abs(bp[i]));
    let widthMs = 0;
    if (peak > 0) { let c = 0; for (let i = wlo; i < whi; i++) if (Math.abs(bp[i]) > 0.25 * peak) c++; widthMs = c / FS * 1000; }

    let noise = 0;
    if (r > Math.floor(0.30 * FS)) {
      const nlo = Math.max(0, r - Math.floor(0.30 * FS));
      const nhi = Math.max(nlo + 1, r - Math.floor(0.15 * FS));
      let s = 0;
      for (let i = nlo; i < nhi; i++) s += bp[i] * bp[i];
      noise = Math.sqrt(s / Math.max(1, nhi - nlo));
    }

    const { m, amp: mamp } = morphWindow(x, r);
    const rrRatio = (!Number.isNaN(prev[k]) && !Number.isNaN(med[k]) && med[k] > 0) ? prev[k] / med[k] : 0;
    const hr = (!Number.isNaN(med[k]) && med[k] > 0) ? 60 / med[k] : 0;
    const len = hi - lo;
    const mid = len ? x[lo + Math.floor(len / 2)] : 0;
    const row = [
      Number.isNaN(prev[k]) ? 0 : prev[k],
      Number.isNaN(next[k]) ? 0 : next[k],
      rrRatio, hr, amp, slope, widthMs, noise, area, Math.sign(mid), mamp,
    ];
    for (let j = 0; j < 11; j++) F[k * 35 + j] = row[j];
    for (let j = 0; j < MORPH_BINS; j++) F[k * 35 + 11 + j] = m[j];
  }
  return F;
}

/* Turn the JSON model into typed arrays once. The export stores sklearn's
 * coefs_ as nested (n_in x n_out) lists; we flatten to W[i * outN + j]. */
function prepareModel(raw) {
  const outN = raw.biases.map((b) => b.length);
  const w = raw.coefs.map((layer, l) => {
    const o = outN[l];
    const inN = layer.length && Array.isArray(layer[0]) ? layer.length : layer.length / o;
    const flat = new Float64Array(inN * o);
    for (let i = 0; i < inN; i++) for (let j = 0; j < o; j++) {
      flat[i * o + j] = Array.isArray(layer[0]) ? layer[i][j] : layer[i * o + j];
    }
    return flat;
  });
  return {
    w, outN, inN: raw.biases.map((b, l) => (l === 0 ? raw.mu.length : outN[l - 1])),
    b: raw.biases.map((x) => Float64Array.from(x)),
    mu: Float64Array.from(raw.mu), sd: Float64Array.from(raw.sd),
    classes: raw.classes || CLASSES,
  };
}

function forward(model, feat) {
  const M = model.w ? model : prepareModel(model);
  let h = new Float64Array(feat.length);
  for (let i = 0; i < feat.length; i++) h[i] = (feat[i] - M.mu[i]) / M.sd[i];
  const L = M.w.length;
  for (let l = 0; l < L; l++) {
    const W = M.w[l], B = M.b[l];
    const outN = M.outN[l], inN = M.inN[l];
    const o = new Float64Array(outN);
    for (let j = 0; j < outN; j++) {
      let s = B[j];
      for (let i = 0; i < inN; i++) s += W[i * outN + j] * h[i];
      o[j] = l < L - 1 ? Math.max(0, s) : s;
    }
    h = o;
  }
  let mx = -Infinity;
  for (let i = 0; i < h.length; i++) mx = Math.max(mx, h[i]);
  let sum = 0;
  const p = new Float64Array(h.length);
  for (let i = 0; i < h.length; i++) { p[i] = Math.exp(h[i] - mx); sum += p[i]; }
  for (let i = 0; i < h.length; i++) p[i] /= sum;
  return p;
}

/* The full deployed pipeline for one strip. */
function analyseStrip(signal, model) {
  const t0 = performance.now();
  const { peaks, bp } = detectRPeaks(signal);
  const F = beatFeatures(signal, bp, peaks);
  const beats = [];
  for (let k = 0; k < peaks.length; k++) {
    const p = forward(model, F.subarray(k * 35, k * 35 + 35));
    let best = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
    beats.push({ i: peaks[k], pv: p[2], cls: CLASSES[best], p });
  }
  let flag = 1, run = 0, best = 0, sum = 0, vcount = 0;
  for (const b of beats) {
    flag *= 1 - b.pv; sum += b.pv; if (b.pv > 0.5) { run++; best = Math.max(best, run); } else run = 0;
    if (b.cls === "V") vcount++;
  }
  flag = beats.length ? 1 - flag : 0;
  const burden = beats.length ? sum / beats.length : 0;
  return {
    beats, peaks, vFlag: flag, vBurden: burden, vRun: best, vCalls: vcount,
    ms: performance.now() - t0,
  };
}

if (typeof module !== "undefined") module.exports = { analyseStrip, detectRPeaks, beatFeatures, forward, prepareModel, bandpass, median, FS, CLASSES };
