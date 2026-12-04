/* app.js — UI for 41st Strip. All computation happens here, offline. */

const state = {
  strips: [], byId: {}, model: null, metrics: null,
  results: {}, order: [], selected: null, revealed: false,
  sortModel: true, budget: 6, extra: {},
};

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const pct = (v, d = 0) => (v * 100).toFixed(d) + '%';

function decodeSignal(b64) {
  const raw = atob(b64);
  const n = raw.length / 2;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let v = raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8);
    if (v >= 32768) v -= 65536;
    out[i] = v / 1000;
  }
  return out;
}

/* ---------------------------------------------------------------- boot */
async function boot() {
  const [s, m, met] = await Promise.all([
    fetch('strips.json').then((r) => r.json()),
    fetch('model.json').then((r) => r.json()),
    fetch('metrics.json').then((r) => r.json()),
  ]);
  state.model = prepareModel(m);
  state.metrics = met;
  state.strips = s.strips.map((st) => ({ ...st, signal: decodeSignal(st.sig) }));
  for (const st of state.strips) state.byId[st.id] = st;
  state.order = state.strips.map((st) => st.id);
  $('#q-count').textContent = state.strips.length;
  buildQueue();
  renderEval();
  selectStrip(state.strips[0].id);
}

/* ------------------------------------------------------------- queue UI */
function statusOf(id) {
  const r = state.results[id];
  if (!r) return 'pending';
  if (r.vRun >= 2) return 'crit';
  if (r.vFlag >= 0.5) return 'flag';
  return 'clear';
}

function buildQueue() {
  const list = $('#queue-list');
  list.innerHTML = '';
  for (const id of state.order) {
    const st = state.byId[id];
    const li = document.createElement('li');
    li.className = 'row';
    li.dataset.id = id;
    li.innerHTML = `
      <span class="rank"></span>
      <div class="row-main">
        <div class="row-top">
          <span class="sid">${st.id}</span>
          <span class="meta">MIT-BIH ${st.rec} · ${fmtTime(st.t0)}–${fmtTime(st.t0 + 40)}</span>
        </div>
        <canvas class="spark" height="22"></canvas>
      </div>
      <div class="bar-wrap"><div class="bar"><i></i></div><span class="bar-val">–</span></div>
      <span class="pill pending">unscored</span>`;
    li.addEventListener('click', () => selectStrip(id));
    list.appendChild(li);
  }
  paintRows();
  insertBudgetLine();
}

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  return String(m).padStart(2, '0') + ':' + String(Math.floor(sec % 60)).padStart(2, '0');
}

function paintRows() {
  const list = $('#queue-list');
  const ranks = new Map(state.order.map((id, i) => [id, i + 1]));
  for (const li of $$('.row', list)) {
    const id = li.dataset.id, st = state.byId[id], r = state.results[id];
    li.className = 'row' + (id === state.selected ? ' is-sel' : '');
    const s = statusOf(id);
    if (s === 'crit') li.classList.add('is-crit');
    else if (s === 'flag') li.classList.add('is-flag');
    else if (s === 'clear') li.classList.add('is-clear');
    $('.rank', li).textContent = String(ranks.get(id)).padStart(2, '0');
    const pill = $('.pill', li);
    pill.className = 'pill ' + (s === 'pending' ? 'pending' : s === 'crit' ? 'crit' : s === 'flag' ? 'flag' : '');
    pill.textContent = s === 'pending' ? 'unscored' : s === 'crit' ? 'critical' : s === 'flag' ? 'flagged' : 'clear';
    const bar = $('.bar i', li), val = $('.bar-val', li);
    if (r) {
      bar.style.width = Math.max(2, Math.min(100, r.vBurden * 100)) + '%';
      val.textContent = (r.vBurden * 100).toFixed(0) + '%';
    } else { bar.style.width = '0%'; val.textContent = '–'; }
    const canvas = $('.spark', li);
    if (!canvas.dataset.drawn) drawSpark(canvas, st.signal);
    const truth = st.truth;
    const meta = $('.meta', li);
    meta.textContent = `MIT-BIH ${st.rec} · ${fmtTime(st.t0)}–${fmtTime(st.t0 + 40)}` +
      (state.revealed ? ` · ref ${truth.v} V / ${truth.beats}` : '');
  }
  insertBudgetLine();
}

function insertBudgetLine() {
  const list = $('#queue-list');
  const old = $('.budget-line', list);
  if (old) old.remove();
  const rows = $$('.row', list);
  if (!state.results[state.order[0]] || rows.length < state.budget + 1) return;
  const el = document.createElement('li');
  el.className = 'budget-line';
  el.textContent = `review budget ends here · ${state.budget} of ${rows.length}`;
  rows[state.budget - 1].after(el);
}

function drawSpark(canvas, sig) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 260, h = 22;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const per = Math.max(1, Math.floor(sig.length / w));
  ctx.beginPath();
  for (let x = 0; x < w; x++) {
    let mn = Infinity, mx = -Infinity;
    for (let i = x * per; i < Math.min(sig.length, (x + 1) * per); i++) {
      if (sig[i] < mn) mn = sig[i];
      if (sig[i] > mx) mx = sig[i];
    }
    const y1 = h / 2 - Math.max(-1, Math.min(1, mx)) * (h / 2 - 1);
    const y2 = h / 2 - Math.max(-1, Math.min(1, mn)) * (h / 2 - 1);
    ctx.moveTo(x + .5, y1); ctx.lineTo(x + .5, y2 + .6);
  }
  ctx.strokeStyle = 'rgba(94,234,212,.55)';
  ctx.lineWidth = 1;
  ctx.stroke();
  canvas.dataset.drawn = '1';
}

/* ------------------------------------------------------------- run triage */
async function runTriage() {
  const btn = $('#run');
  btn.disabled = true;
  btn.textContent = 'Scoring…';
  state.results = {};
  state.revealed = false;
  $('#reveal').disabled = true;
  $('#q-status').textContent = 'scoring';
  let done = 0;
  const ids = state.strips.map((s) => s.id);
  for (const id of ids) {
    const st = state.byId[id];
    state.results[id] = analyseStrip(st.signal, state.model);
    done++;
    $('#q-status').textContent = `scoring ${done}/${ids.length}`;
    if (done % 3 === 0) await new Promise((r) => requestAnimationFrame(r));
  }
  const total = Object.values(state.results).reduce((a, r) => a + r.ms, 0);
  $('#q-status').textContent = `${ids.length} strips scored in ${(total / 1000).toFixed(1)} s total`;
  applyOrder(true);
  btn.disabled = false;
  btn.textContent = 'Re-run triage';
  $('#reveal').disabled = false;
  selectStrip(state.order[0]);
}

function priority(id) {
  const r = state.results[id];
  if (!r) return -1;
  return r.vBurden * 1000 + r.vRun * 1.0;   /* burden first, runs break ties */
}

function applyOrder(animate) {
  const rows = new Map($$('.row').map((el) => [el.dataset.id, el]));
  const from = new Map();
  if (animate) for (const [id, el] of rows) from.set(id, el.getBoundingClientRect().top);
  state.order = [...state.strips.map((s) => s.id)];
  if (state.sortModel) state.order.sort((a, b) => priority(b) - priority(a));
  else state.order = shuffled(state.order);
  const list = $('#queue-list');
  for (const id of state.order) list.appendChild(rows.get(id));
  paintRows();
  if (animate) {
    for (const [id, el] of rows) {
      const dy = from.get(id) - el.getBoundingClientRect().top;
      if (!dy) continue;
      el.style.transform = `translateY(${dy}px)`;
      el.style.transition = 'none';
      requestAnimationFrame(() => {
        el.style.transition = 'transform .55s cubic-bezier(.2,.85,.25,1)';
        el.style.transform = '';
      });
    }
  }
}

function shuffled(arr) {
  const a = [...arr];
  let seed = 20261204;
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

/* ---------------------------------------------------------------- detail */
function selectStrip(id) {
  state.selected = id;
  const st = state.byId[id];
  if (!st) return;
  const r = state.results[id];
  $('#detail-empty').hidden = true;
  $('#detail-body').hidden = false;
  $('#d-id').textContent = st.id;
  $('#d-meta').textContent = `MIT-BIH ${st.rec} · ${fmtTime(st.t0)}–${fmtTime(st.t0 + 40)} · 360 Hz · 1 lead`;
  const pill = $('#d-pill');
  const s = statusOf(id);
  pill.className = 'pill ' + (s === 'pending' ? 'pending' : s === 'crit' ? 'crit' : s === 'flag' ? 'flag' : '');
  pill.textContent = s === 'pending' ? 'unscored' : s;
  if (r) {
    $('#t-beats').textContent = r.beats.length;
    $('#t-vcalls').textContent = r.vCalls;
    $('#t-burden').textContent = (r.vBurden * 100).toFixed(1) + '%';
    $('#t-run').textContent = r.vRun;
    $('#d-ms').textContent = `${r.ms.toFixed(1)} ms in this tab`;
    $('#t-burden').parentElement.classList.toggle('hot', r.vBurden > 0.1);
    $('#t-run').parentElement.classList.toggle('hot', r.vRun >= 2);
  } else {
    ['#t-beats', '#t-vcalls', '#t-burden', '#t-run'].forEach((q) => $(q).textContent = '–');
    $('#d-ms').textContent = '';
  }
  drawWave($('#wave'), st, r);
  drawBeatline($('#beatline'), r);
  const box = $('#reveal-box');
  if (state.revealed) {
    const v = st.truth.v, b = st.truth.beats;
    box.hidden = false;
    box.className = 'reveal-box ' + (v >= 5 ? 'hit' : '');
    $('#rb-text').innerHTML = `<b>${v} ventricular</b> of ${b} annotated beats` +
      (v >= 5 ? ' — this strip is a critical one.' : '') +
      (v === 0 ? ' — nothing ventricular here.' : '');
  } else box.hidden = true;
  paintRows();
}

function drawWave(canvas, st, r) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = 240;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  /* ECG paper: faint 0.2 s grid, stronger 1 s grid */
  ctx.lineWidth = 1;
  const secW = w / 40;
  for (let t = 0; t <= 40; t += 0.2) {
    ctx.strokeStyle = Math.abs(t % 1) < 1e-6 ? 'rgba(56,80,120,.42)' : 'rgba(38,54,80,.24)';
    ctx.beginPath(); ctx.moveTo(Math.round(t * secW) + .5, 0); ctx.lineTo(Math.round(t * secW) + .5, h); ctx.stroke();
  }
  for (let y = 0; y <= h; y += h / 8) {
    ctx.strokeStyle = 'rgba(38,54,80,.24)';
    ctx.beginPath(); ctx.moveTo(0, Math.round(y) + .5); ctx.lineTo(w, Math.round(y) + .5); ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(56,80,120,.35)';
  ctx.beginPath(); ctx.moveTo(0, h / 2 + .5); ctx.lineTo(w, h / 2 + .5); ctx.stroke();

  const sig = st.signal;
  const per = sig.length / w;
  let mx = 0;
  for (let i = 0; i < sig.length; i++) mx = Math.max(mx, Math.abs(sig[i]));
  const scale = (h / 2 - 6) / Math.max(0.6, mx);

  const yOf = (v) => h / 2 - v * scale;

  /* ventricular beats: soft band behind the trace */
  if (r) {
    for (const b of r.beats) {
      if (b.pv < 0.5) continue;
      const x = b.i / sig.length * w;
      const g = ctx.createLinearGradient(x - 11, 0, x + 11, 0);
      g.addColorStop(0, 'rgba(251,113,133,0)');
      g.addColorStop(.5, 'rgba(251,113,133,.10)');
      g.addColorStop(1, 'rgba(251,113,133,0)');
      ctx.fillStyle = g;
      ctx.fillRect(x - 11, 0, 22, h);
    }
  }

  ctx.beginPath();
  for (let x = 0; x < w; x++) {
    let mn = Infinity, mxx = -Infinity;
    for (let i = Math.floor(x * per); i < Math.min(sig.length, (x + 1) * per); i++) {
      if (sig[i] < mn) mn = sig[i];
      if (sig[i] > mxx) mxx = sig[i];
    }
    if (mn === Infinity) continue;
    ctx.moveTo(x + .5, yOf(mxx));
    ctx.lineTo(x + .5, yOf(mn) + .8);
  }
  ctx.strokeStyle = 'rgba(125,211,252,.92)';
  ctx.lineWidth = 1.15;
  ctx.stroke();

  /* R peaks */
  if (r) {
    for (const b of r.beats) {
      const x = b.i / sig.length * w;
      const y = yOf(sig[b.i]);
      const hot = b.pv >= 0.5;
      ctx.beginPath();
      ctx.arc(x, y, hot ? 3.1 : 1.9, 0, Math.PI * 2);
      ctx.fillStyle = hot ? '#fb7185' : 'rgba(148,163,184,.9)';
      ctx.fill();
      if (hot) {
        ctx.fillStyle = 'rgba(251,113,133,.85)';
        ctx.fillRect(x - .6, 4, 1.2, 9);
      }
    }
  }
}

function drawBeatline(canvas, r) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = 64;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!r || !r.beats.length) return;
  const n = r.beats.length;
  const bw = Math.max(2, (w - 8) / n - 1.5);
  ctx.strokeStyle = 'rgba(251,113,133,.35)';
  ctx.setLineDash([3, 3]);
  const y50 = h - 0.5 * (h - 12) - 4;
  ctx.beginPath(); ctx.moveTo(0, y50); ctx.lineTo(w, y50); ctx.stroke();
  ctx.setLineDash([]);
  r.beats.forEach((b, i) => {
    const x = 4 + i * ((w - 8) / n);
    const bh = Math.max(1, b.pv * (h - 12));
    ctx.fillStyle = b.pv >= 0.5 ? '#fb7185' : 'rgba(56,189,248,.5)';
    ctx.fillRect(x, h - 4 - bh, bw, bh);
  });
}

/* --------------------------------------------------------------- reveal */
function reveal() {
  state.revealed = true;
  $('#reveal').disabled = true;
  let crit = 0, caught = 0, caughtV = 0, anyV = 0;
  for (const id of state.order) {
    const t = state.byId[id].truth;
    if (t.pvc5) crit++;
    if (t.has_v) anyV++;
  }
  state.order.slice(0, state.budget).forEach((id) => {
    const t = state.byId[id].truth;
    if (t.pvc5) caught++;
    if (t.has_v) caughtV++;
  });
  const expCrit = crit * state.budget / state.order.length;
  $('#catch').innerHTML = `<b>${caught}</b>/${crit} critical in the first ${state.budget}`
    + ` · ${caughtV}/${anyV} with any V · chance ${expCrit.toFixed(1)}`;
  paintRows();
  selectStrip(state.selected);
}

/* ------------------------------------------------------------------ eval */
function renderEval() {
  const m = state.metrics;
  const st = m.strip;
  const kpis = [
    ['ventricular-beat AUROC', m.beat_V_auc.toFixed(3), 'held-out DS2 beats'],
    ['strip AUROC', st.auroc_any_v_flag.toFixed(3), 'any ventricular beat in a 40 s strip'],
    ['sensitivity @ 0.5', pct(st["op_0.5"].sensitivity, 1), `specificity ${pct(st["op_0.5"].specificity, 1)}`],
    ['critical strips caught', m.queue.mean_critical_caught_model.toFixed(2), `of 6 · random ${m.queue.mean_critical_caught_random.toFixed(2)}`],
  ];
  $('#kpis').innerHTML = kpis.map(([l, v, s], i) =>
    `<div class="kpi${i === 3 ? ' accent' : ''}"><span>${l}</span><b>${v}</b><em>${s}</em></div>`).join('');

  const beat = m.beat[m.ship];
  const rows = ['N', 'S', 'V', 'O'].map((c) => {
    const r = beat[c];
    const warn = (r.se !== null && r.se < 0.5) ? ' class="warn"' : '';
    const f = (v) => (v === null || v === undefined) ? '–' : v.toFixed(3);
    return `<tr><td>${labelOf(c)}</td><td>${r.support.toLocaleString('en-US')}</td><td${warn}>${f(r.se)}</td><td${warn}>${f(r.ppv)}</td></tr>`;
  }).join('');
  const rule = m.beat.rr_rule;
  $('#beat-table').innerHTML = `<thead><tr><th>class</th><th>beats</th><th>sensitivity</th><th>PPV</th></tr></thead>
    <tbody>${rows}
    <tr class="dim"><td colspan="2">baseline · always “normal”</td><td>${m.beat.majority.N.se.toFixed(3)}</td><td>${m.beat.majority.N.ppv.toFixed(3)}</td></tr>
    <tr class="dim"><td colspan="2">baseline · RR-prematurity rule</td><td>${rule.V.se.toFixed(3)}</td><td>${rule.V.ppv.toFixed(3)}</td></tr>
    </tbody>`;
  const lb = $('#lead-beats'); if (lb) lb.textContent = m.n_test_beats.toLocaleString('en-US');
  $('#beat-note').textContent =
    `Model: ${m.n_train_beats.toLocaleString()} training beats (DS1) → ${m.n_test_beats.toLocaleString()} held-out beats (DS2). ` +
    `Macro-F1 ${m.beat[m.ship + '_macro_f1'].toFixed(3)}. The supraventricular class is the weak one — we say so in the UI and the write-up.`;

  $('#strip-table').innerHTML = `<thead><tr><th>task</th><th>AUROC</th><th>prevalence</th><th>at 0.5</th></tr></thead><tbody>
    <tr><td>strip contains ≥1 ventricular beat</td><td>${st.auroc_any_v_flag.toFixed(3)}</td><td>${pct(st.prev_has_v, 1)}</td><td>Se ${pct(st["op_0.5"].sensitivity, 1)} / Sp ${pct(st["op_0.5"].specificity, 1)}</td></tr>
    <tr><td>strip contains ≥5 ventricular beats</td><td>${st.auroc_pvc5_burden.toFixed(3)}</td><td>${pct(st.prev_pvc5, 1)}</td><td>ranks by burden</td></tr>
    <tr class="dim"><td colspan="4">${st.n_strips} strips · ${st.n_with_v} with a ventricular beat · one pass, no threshold tuning</td></tr>
  </tbody>`;

  const q = m.queue;
  $('#queue-compare').innerHTML = `
    <div class="qc model"><span>model order</span><b>${q.mean_critical_caught_model.toFixed(2)} / 6</b>
      <small>critical strips inside the review budget · all six caught in ${pct(q.frac_queues_all6_model, 0)} of queues</small>
      <div class="qcbar"><i style="width:${q.mean_critical_caught_model / 6 * 100}%"></i></div></div>
    <div class="qc rand"><span>random order</span><b>${q.mean_critical_caught_random.toFixed(2)} / 6</b>
      <small>same strips, no prioritisation · all six caught in ${pct(q.frac_queues_all6_random, 0)} of queues</small>
      <div class="qcbar"><i style="width:${q.mean_critical_caught_random / 6 * 100}%"></i></div></div>`;
}

function labelOf(c) {
  return { N: 'normal', S: 'supraventricular', V: 'ventricular', O: 'other (fusion/paced)' }[c];
}

/* ------------------------------------------------------------------- csv */
function loadCsv(file) {
  const rd = new FileReader();
  rd.onload = () => {
    const text = String(rd.result);
    const nums = text.split(/[\s,;]+/).map(Number).filter((v) => Number.isFinite(v));
    if (nums.length < 360 * 5) { alert('Need at least 5 seconds of samples at 360 Hz.'); return; }
    const sig = Float64Array.from(nums);
    const st = { id: 'CSV', rec: 'your file', t0: 0, fs: 360, signal: sig, truth: null };
    state.byId.CSV = st;
    state.results.CSV = analyseStrip(sig, state.model);
    state.selected = 'CSV';
    selectStrip('CSV');
    $('#detail-empty').hidden = true;
  };
  rd.readAsText(file);
}

/* ------------------------------------------------------------------ wire */
document.addEventListener('DOMContentLoaded', () => {
  boot().then(() => {
    $$('.tab').forEach((t) => t.addEventListener('click', () => {
      $$('.tab').forEach((x) => x.classList.toggle('is-on', x === t));
      $$('.view').forEach((v) => v.classList.toggle('is-on', v.id === 'view-' + t.dataset.view));
      window.scrollTo({ top: 0 });
    }));
    $('#run').addEventListener('click', runTriage);
    $('#reveal').addEventListener('click', reveal);
    $('#sort-model').addEventListener('change', (e) => {
      state.sortModel = e.target.checked;
      applyOrder(true);
    });
    $('#budget').addEventListener('input', (e) => {
      state.budget = Number(e.target.value);
      $('#budget-val').textContent = state.budget;
      paintRows();
      if (state.revealed) reveal();
    });
    $('#d-prev').addEventListener('click', () => step(-1));
    $('#d-next').addEventListener('click', () => step(1));
    $('#csv').addEventListener('change', (e) => e.target.files[0] && loadCsv(e.target.files[0]));
  });
});

function step(dir) {
  const i = state.order.indexOf(state.selected);
  const j = (i + dir + state.order.length) % state.order.length;
  selectStrip(state.order[j]);
}
