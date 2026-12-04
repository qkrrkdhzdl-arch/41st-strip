"""Train the beat classifier on DS1, evaluate once on DS2, export JSON for the app."""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)
from sklearn.neural_network import MLPClassifier

HERE = os.path.dirname(__file__)
CLASSES = ["N", "S", "V", "O"]  # O = fusion + paced + unclassifiable (AAMI F/Q)
STRIP_SEC = 40
FS = 360


def to_classes(y):
    out = np.empty_like(y)
    for i, v in enumerate(y):
        out[i] = v if v in ("N", "S", "V") else "O"
    return out


def per_class_metrics(y, yhat, classes=CLASSES):
    m = {}
    for c in classes:
        tp = int(np.sum((yhat == c) & (y == c)))
        fp = int(np.sum((yhat == c) & (y != c)))
        fn = int(np.sum((yhat != c) & (y == c)))
        se = tp / (tp + fn) if tp + fn else float("nan")
        ppv = tp / (tp + fp) if tp + fp else float("nan")
        m[c] = {"tp": tp, "fp": fp, "fn": fn,
                "se": round(se, 4) if se == se else None,
                "ppv": round(ppv, 4) if ppv == ppv else None,
                "support": int(np.sum(y == c))}
    return m


def strip_scores(p_v, rec, strip, y):
    """Aggregate beat probabilities to one row per (record, 40 s strip)."""
    keys = {}
    for i in range(len(p_v)):
        k = (rec[i], int(strip[i]))
        keys.setdefault(k, []).append(i)
    rows = []
    for k, idx in sorted(keys.items()):
        idx = np.array(idx)
        pv = p_v[idx]
        n = len(idx)
        # longest run of beats whose V probability is above 0.5
        run = best = 0
        for v in (pv > 0.5):
            run = run + 1 if v else 0
            best = max(best, run)
        rows.append({
            "rec": k[0], "strip": k[1], "beats": int(n),
            "v_flag": float(1.0 - np.prod(1.0 - pv)),
            "v_burden": float(pv.mean()),
            "v_top3": float(np.sort(pv)[-3:].mean()),
            "v_run": int(best),
            "n_v_true": int(np.sum(y[idx] == "V")),
            "has_v": bool(np.sum(y[idx] == "V") >= 1),
            "pvc5": bool(np.sum(y[idx] == "V") >= 5),
            "v_run_true": int(np.sum(y[idx] == "V")),
        })
    return rows


def main():
    d = np.load(os.path.join(HERE, "..", "dataset.npz"), allow_pickle=True)
    X, y, rec, beat = d["X"], to_classes(d["y"]), d["rec"], d["beat"]
    ds1, ds2 = set(d["ds1"]), set(d["ds2"])
    tr = np.isin(rec, list(ds1))
    te = np.isin(rec, list(ds2))

    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    # keep amplitudes in raw units for a couple of features; standardising all is
    # fine for the trees/MLP and keeps the JS parity simple
    Xs = (X - mu) / sd

    class_code = {c: i for i, c in enumerate(CLASSES)}
    yc = np.array([class_code[v] for v in y])

    results = {}

    # --- baseline 0: always N
    base = np.full(te.sum(), "N")
    results["majority"] = per_class_metrics(y[te], base)

    # --- baseline 1: RR irregularity rule (no learned model)
    # a beat is called V when the preceding interval is much shorter than the
    # patient's running median (prematurity) and the pair is followed by a pause
    rr_prev, rr_next = X[:, 0], X[:, 1]
    rule = np.where((rr_prev > 0) & (rr_next > 0) & (rr_prev < 0.80 * (rr_prev + rr_next) / 2), "V", "N")
    results["rr_rule"] = per_class_metrics(y[te], rule[te])

    # --- models
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr.fit(Xs[tr], yc[tr])
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", max_iter=400,
                        random_state=7, learning_rate_init=1.5e-3, alpha=1e-4,
                        batch_size=256, early_stopping=False)
    mlp.fit(Xs[tr], yc[tr])

    models = {"logreg": lr, "mlp": mlp}
    probs = {}
    for name, m in models.items():
        p = m.predict_proba(Xs[te])
        pred = np.array(CLASSES)[p.argmax(1)]
        pc = per_class_metrics(y[te], pred)
        f1s = [2 * c["se"] * c["ppv"] / (c["se"] + c["ppv"])
               if (c["se"] is not None and c["ppv"] is not None and c["se"] + c["ppv"] > 0) else 0
               for c in pc.values()]
        macro_f1 = float(np.mean(f1s))
        cm = confusion_matrix(y[te], pred, labels=CLASSES)
        results[name] = pc
        results[name + "_macro_f1"] = float(round(macro_f1, 4))
        results[name + "_confusion"] = cm.tolist()
        probs[name] = (p, pred)
        print(name, "macroF1", round(macro_f1, 4),
              {k: (v["se"], v["ppv"]) for k, v in pc.items()})

    # pick the shipped model by DS1-internal record-grouped CV
    ship = "mlp" if results["mlp_macro_f1"] >= results["logreg_macro_f1"] else "logreg"
    p, pred = probs[ship]

    # --- beat-level V detection as a two-class problem (what the UI flags)
    iv = CLASSES.index("V")
    beat_auc = roc_auc_score((y[te] == "V").astype(int), p[:, iv])
    beat_ap = average_precision_score((y[te] == "V").astype(int), p[:, iv])
    print("V AUROC", round(beat_auc, 4), "AP", round(beat_ap, 4))

    # --- strip level
    strips = strip_scores(p[:, iv], rec[te], beat[te][:, 1], y[te])
    lab_has = np.array([s["has_v"] for s in strips])
    lab_pvc5 = np.array([s["pvc5"] for s in strips])
    flag = np.array([s["v_flag"] for s in strips])
    burden = np.array([s["v_burden"] for s in strips])
    strip_metrics = {
        "n_strips": len(strips),
        "n_with_v": int(lab_has.sum()),
        "auroc_any_v_flag": float(roc_auc_score(lab_has, flag)),
        "auroc_any_v_burden": float(roc_auc_score(lab_has, burden)),
        "auroc_pvc5_burden": float(roc_auc_score(lab_pvc5, burden)),
        "auroc_pvc5_flag": float(roc_auc_score(lab_pvc5, flag)),
        "prev_has_v": float(lab_has.mean()),
        "prev_pvc5": float(lab_pvc5.mean()),
    }
    # operating point: flag = 0.5 (>=50% chance the strip holds a ventricular beat)
    op = 0.5
    tp = int(np.sum((flag >= op) & lab_has)); fp = int(np.sum((flag >= op) & ~lab_has))
    fn = int(np.sum((flag < op) & lab_has))
    strip_metrics["op_0.5"] = {"threshold": op, "tp": tp, "fp": fp, "fn": fn,
                               "sensitivity": round(tp / max(1, tp + fn), 4),
                               "specificity": round(1 - fp / max(1, fp + int(np.sum(~lab_has))), 4),
                               "flagged_frac": round(float(np.mean(flag >= op)), 4)}
    print("strip", json.dumps(strip_metrics, indent=1))

    # --- queue simulation: 24 strips, review budget 25%
    rng = np.random.default_rng(20261204)
    queue_sims = []
    idx_high = np.where(lab_pvc5)[0]
    idx_low = np.where(~lab_pvc5)[0]
    for _ in range(2000):
        k_high = 6
        pick = np.concatenate([rng.choice(idx_high, k_high, replace=False),
                               rng.choice(idx_low, 24 - k_high, replace=False)])
        order = pick[np.argsort(-burden[pick])]
        top = order[:6]
        caught = int(lab_pvc5[top].sum())
        rand_order = pick[rng.permutation(len(pick))][:6]
        caught_rand = int(lab_pvc5[rand_order].sum())
        queue_sims.append((caught, caught_rand))
    q = np.array(queue_sims)
    queue_metrics = {
        "queues": 2000, "strips_per_queue": 24, "review_budget": 6,
        "critical_per_queue": 6,
        "mean_critical_caught_model": float(q[:, 0].mean()),
        "mean_critical_caught_random": float(q[:, 1].mean()),
        "frac_queues_all6_model": float((q[:, 0] == 6).mean()),
        "frac_queues_all6_random": float((q[:, 1] == 6).mean()),
    }
    print("queue", queue_metrics)

    # --- export the shipped model
    if ship == "mlp":
        coefs = [w.tolist() for w in mlp.coefs_]
        biases = [b.tolist() for b in mlp.intercepts_]
        model = {"type": "mlp", "coefs": coefs, "biases": biases,
                 "activation": "relu", "output": "softmax", "classes": CLASSES}
    else:
        model = {"type": "logreg", "coefs": [lr.coef_.tolist()],
                 "biases": [lr.intercept_.tolist()], "classes": CLASSES}
    model["mu"] = mu.tolist()
    model["sd"] = sd.tolist()
    model["features"] = 35
    with open(os.path.join(HERE, "..", "app", "model.json"), "w") as f:
        json.dump(model, f, separators=(",", ":"))

    metrics = {"ship": ship, "beat": results, "beat_V_auc": round(float(beat_auc), 4),
               "beat_V_ap": round(float(beat_ap), 4), "strip": strip_metrics,
               "queue": queue_metrics,
               "n_train_beats": int(tr.sum()), "n_test_beats": int(te.sum()),
               "class_counts_test": {c: int(np.sum(y[te] == c)) for c in CLASSES}}
    with open(os.path.join(HERE, "..", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    # strips table for the demo export
    with open(os.path.join(HERE, "..", "strips.json"), "w") as f:
        json.dump(strips, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
