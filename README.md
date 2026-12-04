# 41st Strip

**An overnight ECG reading queue, re-ordered so the strip with ventricular beats is read first.**
Single-lead signal processing and a small neural network, running entirely in the browser, offline.

**Live:** <https://qkrrkdhzdl-arch.github.io/41st-strip/> ·
**Demo video (2:38):** <https://youtu.be/O8Bo5BX0u68> ·
**Devpost:** <https://devpost.com/software/41st-strip-ecg-queue-triage>

Built for *AI for Medicine: A Global Student Hackathon on the Future of Care*
(Open Health AI Collective), December 2026 — submitted 4 Dec 2026.

---

## The problem

Care is bottlenecked on attention, not knowledge. A reader covering an overnight Holter tape
of 24 strips reads them in the order the machine wrote them, and the strip with a run of
premature ventricular contractions sits at position 41. Nobody misses it because they don't
know what a PVC is. They miss it because they are tired and it arrived late.

This project takes one narrow, checkable piece of that: **given 40-second single-lead strips,
rank them by how likely they are to contain ventricular ectopy, so that a reader with a
limited number of reads per shift spends them on the strips most likely to matter.**

It is a triage ordering, not a diagnosis, and the app says so on every screen.

## What it does

1. Loads 24 held-out 40-second strips (MIT-BIH Arrhythmia Database, records the model never saw).
2. Filters, detects R peaks, measures each beat, and classifies every beat with a 35–32–16–4
   ReLU network whose 1,700 weights ship as `model.json`.
3. Re-orders the queue by ventricular burden, flags strips where P(any ventricular beat) ≥ 0.5,
   and calls a strip *critical* when two or more consecutive beats exceed 0.5.
4. Shows the signal, the detected beats and the beat-by-beat ventricular probability, so the
   reader can see what drove the ranking.
5. Reveals the cardiologist annotations on request, so the ranking can be checked in the room.

Everything runs in the page: no server, no upload, no network request after load. You can pull
the network cable out and it still works — that is the point, because small clinics cannot send
patient traces to somebody's API.

## How it works

| step | what runs | file |
| --- | --- | --- |
| filter | 5–15 Hz zero-phase Butterworth (each biquad forward + backward) | `engine.js` / `pipeline/ecg_core.py` |
| detect | derivative → square → 120 ms moving-window integration → adaptive threshold from a decaying 2 s envelope, 200 ms refractory, search-back for missed beats | same |
| measure | 35 features per beat: previous/next RR, RR ratio to the patient's running median, heart rate, QRS amplitude, slope, width at 25 % of peak, pre-beat noise, area, polarity, 24-bin amplitude-normalised beat shape | same |
| classify | 35–32–16–4 ReLU MLP, class-balanced, trained on DS1 only | `pipeline/train.py` |
| rank | per strip: ventricular burden = mean P(ventricular); flag ≥ 0.5; critical = 2+ consecutive beats ≥ 0.5 | `app.js` |

The JavaScript engine is a line-for-line port of the Python pipeline, so the numbers below are
produced by the code the browser actually runs. `tests/test_parity.py` checks that: for all 24
demo strips the browser must reproduce the Python R-peak positions exactly and every per-beat
probability to within 1e-6. Current result: **24/24 strips match**.
You can run the same check in the browser: open `selfcheck.html`.

## Evaluation

Held-out, patient-level split: training on the 22 DS1 records (50,832 beats), everything below
on the 22 DS2 records (49,558 beats), one pass, no threshold or model selection on the test set.

### Beat level (AAMI classes, DS2)

| class | support | sensitivity | PPV |
| --- | ---: | ---: | ---: |
| N (normal) | 44,145 | 0.904 | 0.956 |
| S (supraventricular) | 1,828 | 0.083 | 0.194 |
| V (ventricular) | 3,195 | **0.926** | **0.823** |
| O (fusion / paced) | 390 | 0.339 | 0.039 |

Macro-F1 **0.497**. Baselines on the same features: always-“normal” gets N PPV 0.891 and V
sensitivity 0; an RR-prematurity rule (call V when the preceding interval is < 80 % of the local
mean) gets V sensitivity 0.706 / PPV 0.660.

**Ventricular beat detection, treated as the two-class task the UI actually performs:
AUROC 0.987, average precision 0.931.**

The supraventricular class is the weak one. It is reported, shown in the UI, and named in the
limitations — the app does not surface S calls at all.

### Detector quality (all 44 records, against annotations)

R-peak sensitivity 0.997 (worst record 0.964) and positive predictive value 0.991 (worst record
0.819 — record 207, ventricular flutter, where the detector fires on extra deflections). Detection
is measured, not assumed, because everything downstream inherits it.

### Strip level (the unit the queue ranks; 1,012 held-out 40 s strips)

| task | AUROC | prevalence |
| --- | ---: | ---: |
| strip contains ≥ 1 ventricular beat | 0.977 | 37.4 % |
| strip contains ≥ 5 ventricular beats | 0.982 | 22.3 % |

At the default flag threshold of 0.5: sensitivity 0.979, specificity 0.853, and 47.3 % of strips
flagged. That false-positive rate is a real cost, not a rounding error: half the queue still
gets looked at. It is reported here rather than tuned away.

### Does the order get better? (2,000 simulated queues)

24 strips per queue, 6 of them with ≥ 5 annotated ventricular beats, review budget 6:

| | critical strips caught | queues with all 6 caught |
| --- | ---: | ---: |
| model order | **5.39 / 6** | 46.4 % |
| random order | 1.49 / 6 | 0 % |

Reproduce with `python pipeline/train.py` (fixed seed 20261204 for the queue simulation,
`random_state=7` for the network).

## Who benefits, and who could be harmed

**Benefits.** A reader on a night shift sees ventricular strips in the first minutes instead of
after forty normal ones; the ordering is computed on the machine that already holds the data,
with no upload; and every ranked strip can be opened to see which beats moved it, so the score
is auditable rather than a black box.

**Harm.** Four ways it can hurt, all of them real:

1. **False negatives.** Demo strip S04 (record 228) carries 23 annotated ventricular beats and
   scores 4 % burden — the model calls a ventricular rhythm normal. If a reader trusts the order
   and stops early, this is the failure that hurts someone.
2. **False positives cost attention.** 47 % of strips are flagged at 0.5; strip S22 (record 232)
   ranks fourth with 29 % predicted burden and zero annotated PVCs. A tool that cries wolf
   spends the very attention it was supposed to save.
3. **Population shift.** MIT-BIH is 47 patients, recorded in the 1980s, two leads, one centre.
   Nothing here is validated on a modern monitor, a wearable, a different lead placement or a
   different population.
4. **Wrong task.** This sees rhythm and beat shape. It cannot see ischaemia, infarction, ST
   change, QT prolongation or anything that needs a 12-lead reading. A normal triage order is
   not a normal ECG.

## Limitations

- Single lead, assumed to be lead II; no lead-fallback when lead II is noisy.
- 1980s 2-lead Holter data at 360 Hz; no modern monitor, no wearable, no real-time stream.
- Threshold 0.5 is a default, not a tuned operating point; no calibration of the per-strip score.
- The 24 strips in the demo queue are a curated selection of held-out strips (12 with ventricular
  beats, 12 without) so both cases are visible; the evaluation numbers use every strip of DS2,
  not this selection.
- Supraventricular beats are not usable (Se 0.08); paced and fusion beats are pooled and weak.
- No clinical validation, no reader-in-the-loop timing study, no regulatory review.

## Run it

```bash
# 1. data (83 MB, PhysioNet)
mkdir -p pipeline/mitdb && cd pipeline/mitdb
for r in 100 101 103 105 106 108 109 111 112 113 114 115 116 117 118 119 121 122 123 124 \
         200 201 202 203 205 207 208 209 210 212 213 214 215 219 220 221 222 223 228 230 231 232 233 234; do
  for e in dat hea atr; do curl -sSLO "https://physionet.org/files/mitdb/1.0.0/$r.$e"; done
done
cd ../..

# 2. python 3.12, numpy, scipy, scikit-learn, pandas, wfdb
pip install -r pipeline/requirements.txt
python pipeline/build_dataset.py     # detect + measure every beat, ~3 min
python pipeline/train.py             # train DS1, evaluate DS2, write app/model.json + metrics.json
python pipeline/export_demo.py       # write app/strips.json + expected.json

# 3. browser parity (Playwright + Chromium)
python tests/test_parity.py          # expects: 24/24 strips match

# 4. app: any static server, e.g.
python -m http.server 8080           # then open http://localhost:8080
```

## Data and attribution

- **MIT-BIH Arrhythmia Database v1.0.0** — Moody GB, Mark RG. PhysioNet, ODC-BY 1.0.
  Records used: the 44 records with an MLII lead. <https://physionet.org/content/mitdb/1.0.0/>
- **QRS detection:** Pan J, Tompkins WJ, *A real-time QRS detection algorithm*, IEEE TBME 1985 —
  the detector design follows it; the implementation here is our own.
- **Class mapping:** AAMI EC57 (N / S / V / F+Q), the standard mapping used in the MIT-BIH
  beat-classification literature.
- **Libraries:** numpy, scipy, scikit-learn, pandas, wfdb. No pretrained model and no external
  inference service is used — the network is trained from scratch in `pipeline/train.py`.
- **Strips:** `app/strips.json` holds 24 × 40 s of held-out MIT-BIH signal (16-bit µV), so the
  demo runs without downloading the database.

## AI tools

The code, the text and the interface were written with an AI coding assistant (an LLM agent) in
an editor-driven loop; the assistant drafted modules and the author ran, tested and corrected
them, including the Python↔JavaScript parity test, the held-out evaluation and every number in
this README. No content was generated and shipped without being executed here. The classifier is
trained locally from the public database — no AI service is called at run time.

## License

MIT for the code. The ECG data keeps its own licence (MIT-BIH, ODC-BY 1.0).
