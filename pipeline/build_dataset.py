"""Read MIT-BIH records, run the browser detector, label beats from annotations."""
import json
import os
import sys

import numpy as np
import wfdb

sys.path.insert(0, os.path.dirname(__file__))
import ecg_core as core  # noqa: E402

DB = os.path.join(os.path.dirname(__file__), "..", "mitdb")
STRIP_SEC = 40

# AAMI EC57 class map
MAP = {}
for s in ["N", "L", "R", "e", "j"]:
    MAP[s] = "N"
for s in ["A", "a", "J", "S"]:
    MAP[s] = "S"
for s in ["V", "E"]:
    MAP[s] = "V"
for s in ["F"]:
    MAP[s] = "F"
for s in ["/", "f", "Q"]:
    MAP[s] = "Q"

DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]


def load_record(rec):
    path = os.path.join(DB, rec)
    r = wfdb.rdrecord(path)
    names = [s.upper() for s in r.sig_name]
    ch = names.index("MLII") if "MLII" in names else 0
    x = r.p_signal[:, ch].astype(np.float64)
    x = np.nan_to_num(x, nan=0.0)
    a = wfdb.rdann(path, "atr")
    syms = np.array(a.symbol)
    keep = np.array([i for i, s in enumerate(syms) if s in MAP])
    return x, a.sample[keep], np.array([MAP[syms[i]] for i in keep]), int(r.fs)


def main():
    feats, labels, recs, beats = [], [], [], []
    det_stats = {}
    for rec in DS1 + DS2:
        x, ann_s, ann_l, fs = load_record(rec)
        assert fs == core.FS, (rec, fs)
        peaks, bp = core.detect_rpeaks(x)
        F, prev = core.beat_features(x, bp, peaks)
        # match detected peaks to reference annotations (150 ms tolerance)
        tol = int(0.15 * fs)
        lab = []
        matched_ann = set()
        j = 0
        for p in peaks:
            while j < len(ann_s) and ann_s[j] < p - tol:
                j += 1
            if j < len(ann_s) and abs(int(ann_s[j]) - int(p)) <= tol:
                lab.append(ann_l[j])
                matched_ann.add(j)
            else:
                lab.append("?")  # detected beat with no reference annotation
        lab = np.array(lab)
        tp = sum(1 for l in lab if l != "?")
        det_stats[rec] = {
            "peaks": int(len(peaks)), "annotations": int(len(ann_s)),
            "matched": int(tp),
            "se": tp / max(1, len(ann_s)),
            "ppv": tp / max(1, len(peaks)),
        }
        strip = (peaks // (STRIP_SEC * fs)).astype(int)
        keep = lab != "?"
        feats.append(F[keep])
        labels.append(lab[keep])
        recs.append(np.full(keep.sum(), rec))
        beats.append(np.stack([peaks[keep], strip[keep]], axis=1))
        print(f"{rec} peaks={len(peaks):5d} ref={len(ann_s):5d} Se={det_stats[rec]['se']:.3f} "
              f"PPV={det_stats[rec]['ppv']:.3f} V={int((lab == 'V').sum())}")

    X = np.concatenate(feats)
    y = np.concatenate(labels)
    rid = np.concatenate(recs)
    bt = np.concatenate(beats)
    np.savez_compressed(os.path.join(os.path.dirname(__file__), "..", "dataset.npz"),
                        X=X, y=y, rec=rid, beat=bt, ds1=np.array(DS1), ds2=np.array(DS2))
    with open(os.path.join(os.path.dirname(__file__), "..", "detector_stats.json"), "w") as f:
        json.dump(det_stats, f, indent=1)
    import collections
    print("total", X.shape, collections.Counter(y))
    se = np.mean([s["se"] for s in det_stats.values()])
    ppv = np.mean([s["ppv"] for s in det_stats.values()])
    print(f"detector mean Se={se:.4f} PPV={ppv:.4f}")


if __name__ == "__main__":
    main()
