"""Check the browser engine reproduces the Python pipeline, beat for beat.

Serves app/ on localhost, opens it in headless Chromium, runs analyseStrip() on
every demo strip and compares peak positions, per-beat V probabilities and the
strip aggregates with expected.json (written by pipeline/export_demo.py).
"""
import base64
import json
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "..", "app")
TOL_PV = 1e-6


def serve():
    handler = partial(SimpleHTTPRequestHandler, directory=APP)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def main():
    exp = json.load(open(os.path.join(HERE, "..", "expected.json")))
    strips = json.load(open(os.path.join(APP, "strips.json")))["strips"]
    httpd, port = serve()
    fails = 0
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox"])
        pg = b.new_page()
        pg.goto(f"http://127.0.0.1:{port}/test.html")
        pg.wait_for_function("window.__ready === true", timeout=30000)
        for s in strips:
            got = pg.evaluate("""(s) => {
              const raw = atob(s.sig);
              const n = raw.length / 2;
              const sig = new Float64Array(n);
              for (let i = 0; i < n; i++) {
                let v = raw.charCodeAt(2*i) | (raw.charCodeAt(2*i+1) << 8);
                if (v >= 32768) v -= 65536;
                sig[i] = v / 1000;
              }
              const r = analyseStrip(sig, window.__model);
              return {peaks: Array.from(r.peaks), pv: r.beats.map(b => b.pv),
                      flag: r.vFlag, burden: r.vBurden, run: r.vRun, ms: r.ms};
            }""", s)
            e = exp[s["id"]]
            ok = True
            if len(got["peaks"]) != len(e["peaks"]):
                ok = False
                print(f"{s['id']}: peak count {len(got['peaks'])} != {len(e['peaks'])}")
            else:
                d = int(np.max(np.abs(np.array(got["peaks"]) - np.array(e["peaks"]))))
                if d > 0:
                    ok = False
                    print(f"{s['id']}: peak positions differ by up to {d} samples")
                dp = float(np.max(np.abs(np.array(got["pv"]) - np.array(e["pv"])))) if e["pv"] else 0.0
                if dp > TOL_PV:
                    ok = False
                    print(f"{s['id']}: pV differs by up to {dp:.2e}")
            for k in ("flag", "burden"):
                if abs(got[k] - e["v_" + k]) > 1e-5:
                    ok = False
                    print(f"{s['id']}: {k} {got[k]:.6f} != {e['v_' + k]:.6f}")
            if got["run"] != e["v_run"]:
                ok = False
                print(f"{s['id']}: run {got['run']} != {e['v_run']}")
            fails += 0 if ok else 1
            print(f"{s['id']} {'OK ' if ok else 'FAIL'} beats={len(got['peaks'])} "
                  f"flag={got['flag']:.4f} burden={got['burden']:.4f} {got['ms']:.0f}ms")
        b.close()
    httpd.shutdown()
    print(f"\n{len(strips)-fails}/{len(strips)} strips match")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
