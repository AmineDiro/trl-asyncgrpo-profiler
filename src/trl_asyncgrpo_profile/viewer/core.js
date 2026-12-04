"use strict";
// AsyncGRPO bottleneck map. Reads run.json (see SCHEMA.md) and renders: verdict tiles, an SVG pipeline map with
// switchable layers, a lane timeline with window/playhead, and per-node drilldowns (wall-time flame, CPU flame,
// GPU kernels, resources, requests).

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const CSSV = new Map();   // CSS variable -> value, until the theme changes
const cssv = (n) => CSSV.get(n) ?? CSSV.set(n, getComputedStyle(document.documentElement).getPropertyValue(n).trim()).get(n);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const SVGNS = "http://www.w3.org/2000/svg";
const tip = $("#tip");

const fmtS = (s) => {
  if (s == null || !isFinite(s)) return "–";
  if (s === 0) return "0 s";
  if (s < 0) return "−" + fmtS(-s);   // a time before the run's start (an OpenEnv server sampled before the trainer began)
  if (s < 0.001) return (s * 1e6).toFixed(0) + " µs";
  if (s < 1) return (s * 1000).toFixed(s < 0.01 ? 1 : 0) + " ms";
  if (s < 59.95) return s.toFixed(s < 9.995 ? 2 : 1) + " s";
  // whole seconds first, so 119.7 s is "2m 0s", not "1m 60s"
  const r = Math.round(s), m = Math.floor(r / 60);
  if (m < 60) return m + "m " + (r - m * 60) + "s";
  return Math.floor(m / 60) + "h " + (m % 60) + "m";
};
const pct = (x, d = 0) => (x == null || !isFinite(x) ? "–" : (100 * x).toFixed(d) + "%");
// a round axis step (1, 2 or 5 x 10^k) for `span` over `px` pixels: about one label every 90 px
function niceStep(span, px) { const raw = span / Math.max(1, px / 90), p = Math.pow(10, Math.floor(Math.log10(raw))); return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw * 0.999); }
const fmtN = (x) => {
  if (x == null || !isFinite(x)) return "–";
  const a = Math.abs(x);
  if (a >= 1e9) return (x / 1e9).toFixed(1) + "G";
  if (a >= 1e6) return (x / 1e6).toFixed(1) + "M";
  if (a >= 1e4) return (x / 1e3).toFixed(0) + "k";
  if (a >= 1e3) return (x / 1e3).toFixed(1) + "k";
  if (a >= 10) return x.toFixed(0);
  return x.toFixed(1);
};

// ---------------------------------------------------------------- stage vocabulary
const STAGES = {
  wait_data: { label: "waiting for data", c: "--c-wait", blocked: true },
  collate: { label: "pack + collate", c: "--c-collate" },
  forward: { label: "forward", c: "--c-fwd" },
  backward: { label: "backward", c: "--c-bwd" },
  optimizer: { label: "optimizer", c: "--c-opt" },
  sync: { label: "weight sync", c: "--c-pause" },
  sync_pause: { label: "sync: /pause request (queued in vLLM API server)", c: "--c-pause", blocked: true },
  sync_transfer: { label: "sync: NCCL transfer", c: "--c-xfer" },
  sync_resume: { label: "sync: resume vLLM", c: "--c-resume" },
  log: { label: "logging", c: "--c-other" },
  clip: { label: "grad clip", c: "--c-opt" },
  fetch: { label: "waiting for its batch (rank > 0)", c: "--c-wait", blocked: true },
  other: { label: "other / untracked", c: "--c-other" },
  generating: { label: "generating", c: "--c-gen" },
  paused: { label: "paused for weight sync", c: "--c-pause", blocked: true },
  idle: { label: "idle (no requests)", c: "--c-idle", blocked: true },
  backpressure: { label: "new rollouts on hold", c: "--c-bp", blocked: true },
  score: { label: "scoring", c: "--c-score" },
  score_block: { label: "blocked on queue put", c: "--c-bp", blocked: true },
};
const stageColor = (n) => cssv((STAGES[n] || STAGES.other).c);
const stageLabel = (n) => (STAGES[n] || { label: n }).label;
const TRAINER_ORDER = ["wait_data", "fetch", "collate", "forward", "backward", "clip", "optimizer", "sync_pause", "sync_transfer", "sync_resume", "sync", "log"];
const FATES = [
  { k: "trained", c: "--c-fwd" },
  { k: "dropped stale", c: "--c-wait" },
  { k: "dropped other", c: "--c-collate" },
  { k: "unfinished", c: "--c-idle" },
];

// ---------------------------------------------------------------- state
let R = null;
let W = [0, 1];
let VIEW = [0, 1];
let layer = "time";
let selNode = null;
let playT = null;
let playing = false;
let lastFrame = 0;

// ---------------------------------------------------------------- data prep
function prep(run) {
  R = run;
  run.series ||= {};   // a capture with no telemetry (an OpenEnv server profiled on its own) has no series at all
  run.series.proc ||= {};
  R.T = run.meta.duration_s;
  R.lanes = {};
  for (const s of run.spans) (R.lanes[s.lane] ||= []).push(s);
  for (const k in R.lanes) R.lanes[k].sort((a, b) => a.t0 - b.t0);
  R.trainers = Object.keys(R.lanes).filter((k) => /^trainer_r\d+$/.test(k)).sort((a, b) => +a.slice(9) - +b.slice(9));
  const vk = new Set(Object.keys(run.series?.vllm || {}).map((i) => "vllm_" + i));
  for (const k in R.lanes) if (/^vllm_\d+$/.test(k)) vk.add(k);
  R.vllms = [...vk].filter((k) => /^vllm_\d+$/.test(k)).sort((a, b) => +a.slice(5) - +b.slice(5));
  // leaf spans per trainer lane: drop "step", and drop "sync" when it has sub-spans
  R.leaf = {};
  for (const ln of R.trainers) {
    const sp = R.lanes[ln];
    const hasSub = sp.some((s) => s.name.startsWith("sync_"));
    // "fetch" wraps "wait_data" on the rank that owns the queue: keep the inner span there, and "fetch" on the other ranks
    const hasWait = sp.some((s) => s.name === "wait_data");
    R.leaf[ln] = sp.filter((s) => s.name !== "step" && s.name !== "profiler_window" && !(hasSub && s.name === "sync") && !(hasWait && s.name === "fetch"));
  }
  R.steps = (run.steps || []).map((s) => ({ ...s, step: numOnly(s.step ?? null) })).sort((a, b) => a.t0 - b.t0);   // a step number reaches templates
  R.st = run.series?.t || [];
  R.reqs = run.requests || [];
  // one vLLM engine: requests carry no server index, they all went to it
  if (R.vllms.length === 1) for (const r of R.reqs) r[3] ??= +R.vllms[0].slice(5);
  R.gpuOf = {};
  for (const g of run.meta.gpus || []) {
    const node = g.role === "trainer" ? "trainer_r" + g.rank : g.role === "vllm" ? "vllm_" + (g.rank ?? g.engine) : null;
    if (node) (R.gpuOf[node] ||= []).push(String(g.index));
    if (g.vllm_engine != null) (R.gpuOf["vllm_" + g.vllm_engine] ||= []).push(String(g.index));   // one GPU shared by the trainer and vLLM
  }
  R.gpuMeta = Object.fromEntries((run.meta.gpus || []).map((g) => [String(g.index), g]));
  R.procIds = Object.keys(run.series?.proc || {});
  prepTools();
  prepSandbox();
  prepSrv();
  R.loopStalls = prepStalls(R.loop_stalls);
  // requests carry no engine index when they go through one endpoint: split them evenly over the engines
  R.noServer = R.vllms.length > 1 && R.reqs.every((r) => r[3] == null);
  // /health probes -> "a request sent at this tick waited this long", on the sample grid
  if (run.health_probes?.length && R.st.length) {
    R.health = new Array(R.st.length).fill(null);
    const first = run.health_probes[0][0];
    for (const [t, lat] of run.health_probes) { if (lat == null) continue; let k = idxAt(t); if (R.st[k] < t) k++; for (; k < R.st.length && R.st[k] <= t + Math.max(lat, 0.5); k++) R.health[k] = Math.max(R.health[k] || 0, lat); }
    for (let k = 0; k < R.st.length && R.st[k] < first; k++) R.health[k] = null;
  }
}

function procsFor(node) {
  if (node === "rollout") return R.procIds.filter((p) => p.startsWith("rollout"));
  if (node.startsWith("trainer_r")) return R.procIds.filter((p) => p === node);
  if (node.startsWith("vllm_")) {
    const i = node.slice(5);
    // one API server runs in the `vllm serve` process itself: the launcher is the API server then
    const own = (p) => /^vllm_(api|engine)_/.test(p) || (p === "vllm_launcher" && !R.procIds.some((q) => q.startsWith("vllm_api_")));
    // with a single engine every API server feeds it
    return R.procIds.filter((p) => own(p) && (R.vllms.length === 1 || p.endsWith("_" + i)));
  }
  return [];
}

// ---------------------------------------------------------------- stats over a window
function overlap(s, w0, w1) {
  return Math.max(0, Math.min(s.t1, w1) - Math.max(s.t0, w0));
}
function sumLane(lane, names, w0, w1) {
  let t = 0;
  for (const s of R.lanes[lane] || []) {
    if (s.t1 < w0) continue;
    if (s.t0 > w1) break;
    if (!names || names.includes(s.name)) t += overlap(s, w0, w1);
  }
  return t;
}
function idxRange(w0, w1) {
  const t = R.st;
  let lo = 0, hi = t.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (t[m] < w0) lo = m + 1; else hi = m; }
  let i1 = lo;
  while (i1 < t.length && t[i1] <= w1) i1++;
  return [lo, Math.max(lo + 1, i1)];
}
function idxAt(t) {
  const a = R.st;
  let lo = 0, hi = a.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (a[m] <= t) lo = m; else hi = m - 1; }
  return lo;
}
function agg(arr, w0, w1, how = "mean") {
  if (!arr || !arr.length) return null;
  const [i0, i1] = idxRange(w0, w1);
  let s = 0, n = 0, mx = -Infinity;
  for (let i = i0; i < Math.min(i1, arr.length); i++) { const v = arr[i]; if (v == null) continue; s += v; n++; if (v > mx) mx = v; }
  if (!n) return null;
  return how === "max" ? mx : s / n;
}
// "GPU 1", or with GPUs from several jobs "vLLM 0 GPU · h1": index 0 in two jobs is two GPUs
const gpuName = (g) => R.gpuMeta[g]?.label || `GPU ${g}`;
function gpuSeries(node, key) {
  const gs = R.gpuOf[node] || [];
  return gs.map((g) => R.series.gpu?.[g]?.[key]).filter(Boolean);
}
function procSum(node, key, w0, w1, how = "mean") {
  let tot = null;
  for (const p of procsFor(node)) {
    const v = agg(R.series.proc[p]?.[key], w0, w1, how);
    if (v != null) tot = (tot || 0) + v;
  }
  return tot;
}
function gpuAgg(node, key, w0, w1, how = "mean") {
  const xs = gpuSeries(node, key).map((a) => agg(a, w0, w1, how)).filter((v) => v != null);
  if (!xs.length) return null;
  return how === "sum" ? xs.reduce((a, b) => a + b, 0) : xs.reduce((a, b) => a + b, 0) / xs.length;
}

function trainerBreakdown(lane, w0, w1) {
  const out = {};
  let tot = 0;
  for (const s of R.leaf[lane] || []) {
    if (s.t1 < w0) continue;
    if (s.t0 > w1) break;
    const d = overlap(s, w0, w1);
    out[s.name] = (out[s.name] || 0) + d;
    tot += d;
  }
  out.other = Math.max(0, w1 - w0 - tot);
  return out;
}
function vllmBreakdown(lane, w0, w1) {
  const dur = w1 - w0;
  const paused = sumLane(lane, ["paused"], w0, w1);
  const i = lane.slice(5);
  const run = R.series.vllm?.[i]?.running;
  let idle = 0;
  if (run) {
    const [i0, i1] = idxRange(w0, w1);
    const dt = R.st.length > 1 ? R.st[1] - R.st[0] : 0.5;
    for (let k = i0; k < Math.min(i1, run.length); k++) if (run[k] === 0 && !inSpan(lane, "paused", R.st[k])) idle += dt; // a failed scrape (null) is not idle
  }
  idle = Math.min(idle, Math.max(0, dur - paused));
  return { generating: Math.max(0, dur - paused - idle), paused, idle };
}
function inSpan(lane, name, t) {
  for (const s of R.lanes[lane] || []) { if (s.t0 > t) break; if (s.name === name && s.t1 >= t) return s; }
  return null;
}
function rolloutBreakdown(w0, w1) {
  return {
    backpressure: sumLane("rollout", ["backpressure"], w0, w1),
    score: sumLane("rollout", ["score"], w0, w1),
    score_block: sumLane("rollout", ["score_block"], w0, w1),
  };
}
function reqStats(w0, w1, server = null) {
  const out = { n: 0, tok: 0, ptok: 0, fate: [0, 0, 0, 0], fateTok: [0, 0, 0, 0], lat: [] };
  for (const r of R.reqs) {
    const done = r[2] ?? R.T;
    if (done < w0 || done > w1) continue;
    if (server != null && r[3] !== server) continue;
    out.n++; out.tok += r[5] || 0; out.ptok += r[4] || 0;
    out.fate[r[7]] = (out.fate[r[7]] || 0) + 1;
    out.fateTok[r[7]] = (out.fateTok[r[7]] || 0) + (r[5] || 0);
    if (r[2] != null) out.lat.push(r[2] - r[0]);
  }
  out.lat.sort((a, b) => a - b);
  const q = (p) => (out.lat.length ? out.lat[Math.min(out.lat.length - 1, Math.floor(p * out.lat.length))] : null);
  out.p50 = q(0.5); out.p90 = q(0.9); out.p99 = q(0.99);
  return out;
}

// Why is the trainer waiting? Sample its wait_data spans and look at what the rest of the system was doing.
function waitCauses(w0, w1) {
  const lane = R.trainers[0];
  const c = { paused: 0, gated: 0, tail: 0, gen: 0 };
  const meanRun = {};
  for (const v of R.vllms) meanRun[v] = agg(R.series.vllm?.[v.slice(5)]?.running, w0, w1) || 0;
  const dt = 0.25;
  for (const s of R.lanes[lane] || []) {
    if (s.name !== "wait_data" || s.t1 < w0 || s.t0 > w1) continue;
    for (let t = Math.max(s.t0, w0); t < Math.min(s.t1, w1); t += dt) {
      const step = Math.min(dt, Math.min(s.t1, w1) - t);
      if (R.vllms.some((v) => inSpan(v, "paused", t))) c.paused += step;
      else if (inSpan("rollout", "backpressure", t)) c.gated += step;
      else {
        const k = idxAt(t);
        const low = R.vllms.every((v) => (R.series.vllm?.[v.slice(5)]?.running?.[k] ?? 0) < 0.35 * Math.max(1, meanRun[v]));
        if (low) c.tail += step; else c.gen += step;
      }
    }
  }
  return c;
}

function computeStats(w0, w1) {
  const dur = Math.max(1e-6, w1 - w0);
  const S = { w0, w1, dur, nodes: {} };
  for (const ln of R.trainers) {
    const b = trainerBreakdown(ln, w0, w1);
    const busy = (b.forward || 0) + (b.backward || 0) + (b.optimizer || 0);
    const sync = (b.sync || 0) + (b.sync_pause || 0) + (b.sync_transfer || 0) + (b.sync_resume || 0);
    const wait = ((b.wait_data || 0) + (b.fetch || 0)) / dur; // rank 0 waits on the queue, the other ranks wait for rank 0 to hand them a batch
    S.nodes[ln] = { b, busy: busy / dur, wait, sync: sync / dur, blocked: wait };
  }
  for (const ln of R.vllms) {
    const b = vllmBreakdown(ln, w0, w1);
    const i = ln.slice(5);
    const v = R.series.vllm?.[i] || {};
    let rs = reqStats(w0, w1, R.noServer ? null : +i);
    if (R.noServer) { const n = R.vllms.length; rs = { ...rs, n: rs.n / n, tok: rs.tok / n, ptok: rs.ptok / n, fate: rs.fate.map((x) => x / n), fateTok: rs.fateTok.map((x) => x / n) }; }
    S.nodes[ln] = {
      b, gen: b.generating / dur, paused: b.paused / dur, idle: b.idle / dur, blocked: (b.paused + b.idle) / dur,
      running: agg(v.running, w0, w1), waiting: agg(v.waiting, w0, w1), kv: agg(v.kv_usage, w0, w1), kvMax: agg(v.kv_usage, w0, w1, "max"),
      tps: agg(v.gen_tps, w0, w1), ptps: agg(v.prompt_tps, w0, w1), preempt: v.preemptions ? (agg(v.preemptions, w0, w1, "max") - (v.preemptions[idxRange(w0, w1)[0]] || 0)) : null,
      req: rs,
    };
  }
  const rb = rolloutBreakdown(w0, w1);
  const rs = reqStats(w0, w1);
  S.req = rs;
  S.nodes.rollout = { b: rb, gated: rb.backpressure / dur, blocked: (rb.backpressure + rb.score_block) / dur, reqps: rs.n / dur, tokps: rs.tok / dur, inflight: agg(R.series.queue?.in_flight, w0, w1) };
  const depth = R.series.queue?.depth;
  let empty = null;
  if (depth) { const [i0, i1] = idxRange(w0, w1); let z = 0, n = 0; for (let k = i0; k < Math.min(i1, depth.length); k++) { n++; if (!depth[k]) z++; } empty = n ? z / n : null; }
  S.nodes.queue = { depth: agg(depth, w0, w1), depthMax: agg(depth, w0, w1, "max"), empty, blocked: empty || 0 };
  const steps = R.steps.filter((s) => s.t1 >= w0 && s.t0 <= w1);
  S.steps = steps;
  S.stepMean = steps.length ? steps.reduce((a, s) => a + (s.t1 - s.t0), 0) / steps.length : null;
  S.stale = rs.n ? (rs.fate[1] || 0) / rs.n : 0;
  S.staleTok = rs.tok ? (rs.fateTok[1] || 0) / rs.tok : 0;
  S.wait = R.trainers.length ? S.nodes[R.trainers[0]].wait : 0; // rank 0 owns the rollout queue
  S.paused = R.vllms.length ? R.vllms.reduce((a, v) => a + S.nodes[v].paused, 0) / R.vllms.length : 0;
  S.idle = R.vllms.length ? R.vllms.reduce((a, v) => a + S.nodes[v].idle, 0) / R.vllms.length : 0;
  S.gated = S.nodes.rollout.gated;
  S.causes = waitCauses(w0, w1);
  // the node that blocks the rest: generation if the trainer waits, training if generation is gated
  S.bound = S.wait > 0.2 && S.wait >= S.gated ? "generation" : S.gated > 0.2 ? "training" : "balanced";
  return S;
}

function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
// A bundle can come from anyone (?run=<url>). A column of numbers keeps numbers (and true/false) only, at any depth;
// anything else becomes null, so no string reaches a template through a number. `keep` names the columns of text,
// which every template escapes.
const numOnly = (v) => (typeof v === "number" ? (isFinite(v) ? v : null) : typeof v === "boolean" ? v : Array.isArray(v) ? v.map(numOnly)
  : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, numOnly(x)])) : null);
function numCols(T, keep = []) { if (T && typeof T === "object") for (const k in T) if (!keep.includes(k)) T[k] = numOnly(T[k]); return T; }
// the largest and smallest of a list, without spreading it into arguments (a long list throws RangeError)
const arrMax = (a, init = -Infinity) => a.reduce((m, v) => (v > m ? v : m), init);
const arrMin = (a, init = Infinity) => a.reduce((m, v) => (v < m ? v : m), init);
let SA = null;   // the last stateAt: one hover frame asks for the same instant several times
function stateAt(t) {
  if (SA?.R === R && SA.t === t) return SA.out;
  const out = {};
  for (const ln of R.trainers) {
    const sp = R.leaf[ln];
    let lo = 0, hi = sp.length - 1, hit = null;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (sp[m].t1 < t) lo = m + 1; else if (sp[m].t0 > t) hi = m - 1; else { hit = sp[m]; break; } }
    out[ln] = hit;
  }
  const k = idxAt(t);
  for (const v of R.vllms) out[v] = { paused: inSpan(v, "paused", t), running: R.series.vllm?.[v.slice(5)]?.running?.[k] };
  let infl = new Array(R.vllms.length).fill(0);
  let nAll = 0;
  for (const r of R.reqs) if (r[0] <= t && (r[2] ?? Infinity) > t) { nAll++; if (r[3] != null) infl[r[3]] = (infl[r[3]] || 0) + 1; }
  if (R.noServer) infl = infl.map(() => nAll / R.vllms.length);
  out.inflight = infl;
  // rollouts running: the worker's own count when it logged one (an agent in a sandbox calls vLLM through a proxy the
  // worker never sees), else the requests it sent
  out.rollouts = R.series.queue?.in_flight?.[k] ?? infl.reduce((a, b) => a + b, 0);
  out.gated = inSpan("rollout", "backpressure", t);
  out.depth = R.series.queue?.depth?.[k];
  SA = { R, t, out };
  return out;
}
