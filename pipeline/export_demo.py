"""Export 24 held-out 40 s strips (and the Python reference predictions) for the app."""
import base64
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import ecg_core as core  # noqa: E402
from build_dataset import DB, DS2, STRIP_SEC, load_record  # noqa: E402

HERE = os.path.dirname(__file__)
FS = core.FS
CLASSES = ["N", "S", "V", "O"]

HIGH = ["200", "233", "221", "228", "214", "213", "210", "219", "105", "202", "234", "231"]
LOW = ["100", "103", "111", "113", "117", "121", "123", "212", "222", "232", "103", "212"]


def load_model():
    with open(os.path.join(HERE, "..", "app", "model.json")) as f:
        return json.load(f)


def forward(model, x):
    h = (np.asarray(x) - np.array(model["mu"])) / np.array(model["sd"])
    for i, (w, b) in enumerate(zip(model["coefs"], model["biases"])):
        h = h @ np.array(w) + np.array(b)
        if i < len(model["coefs"]) - 1:
            h = np.maximum(h, 0.0)
    e = np.exp(h - h.max())
    return e / e.sum()


def process(x, model):
    peaks, bp = core.detect_rpeaks(x)
    F, _ = core.beat_features(x, bp, peaks)
    p = np.array([forward(model, f) for f in F]) if len(F) else np.zeros((0, 4))
    return peaks, p


def agg(p):
    if not len(p):
        return 0.0, 0.0, 0
    pv = p[:, 2]
    flag = 1.0 - float(np.prod(1.0 - pv))
    run = best = 0
    for v in (pv > 0.5):
        run = run + 1 if v else 0
        best = max(best, run)
    return flag, float(pv.mean()), int(best)


def main():
    model = load_model()
    out = []
    exp = {}
    n = 0
    used = {}
    for tier, recs in (("high", HIGH), ("low", LOW)):
        for rec in recs:
            x, ann_s, ann_l, fs = load_record(rec)
            L = STRIP_SEC * fs
            done = used.setdefault(rec, set())
            best = None
            for s in range(x.shape[0] // L):
                if s in done:
                    continue
                seg_ann = [j for j in range(len(ann_s)) if s * L <= ann_s[j] < (s + 1) * L]
                v = int(sum(1 for j in seg_ann if ann_l[j] == "V"))
                total = len(seg_ann)
                score = v if tier == "high" else -v
                if best is None or score > best[0]:
                    best = (score, s, v, total)
            if best is None:
                continue
            if tier == "low" and best[2] != 0:
                continue
            _, s, v, total = best
            done.add(s)
            seg = x[s * L:(s + 1) * L]
            n += 1
            sid = f"S{n:02d}"
            peaks, p = process(seg, model)
            flag, burden, run = agg(p)
            out.append({
                "id": sid, "rec": rec, "t0": s * STRIP_SEC, "fs": fs, "n": int(len(seg)),
                "sig": base64.b64encode(np.round(seg * 1000.0).astype("<i2").tobytes()).decode(),
                "truth": {"v": v, "beats": total, "has_v": v >= 1, "pvc5": v >= 5},
            })
            exp[sid] = {"peaks": [int(q) for q in peaks],
                        "pv": [round(float(q), 6) for q in p[:, 2]] if len(p) else [],
                        "v_flag": round(flag, 6), "v_burden": round(burden, 6), "v_run": run,
                        "truth": {"v": v, "beats": total}}
            print(sid, rec, f"t0={s*STRIP_SEC}s", "trueV=", v, "/", total,
                  "flag=", round(flag, 3), "burden=", round(burden, 3), "run=", run)
    with open(os.path.join(HERE, "..", "app", "strips.json"), "w") as f:
        json.dump({"fs": FS, "strip_sec": STRIP_SEC, "strips": out}, f, separators=(",", ":"))
    with open(os.path.join(HERE, "..", "expected.json"), "w") as f:
        json.dump(exp, f, separators=(",", ":"))
    print("strips", len(out))


if __name__ == "__main__":
    main()
