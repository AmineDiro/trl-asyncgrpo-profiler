// ---------------------------------------------------------------- tool calls: lane, drilldown tab, finding
// R.tools: column arrays (tq = asked for, t0 = started running, t1 = done, name index, ok, ro = rollout id, g = group,
// turn, attr index) + names, attrs, limits. R.rollouts: one row per rollout with its generation turns.
const TOOLCOL = ["--c-score", "--c-fwd", "--c-bwd", "--c-opt", "--c-xfer", "--c-collate", "--c-pause", "--c-gen"];
const fmtI = (v) => (v == null ? "–" : Math.abs(v) >= 10000 ? fmtN(v) : String(Math.round(v)));
const toolColor = (i) => cssv(TOOLCOL[i % TOOLCOL.length]);
const TOOLS_DEFAULT = () => ({ sub: "overview", sort: "run", desc: true, fName: "", fOut: "", ro: null, cpuAll: false, cpuKey: null, open: new Set(), page: 0, per: 50, jump: null, focus: null, pin: null, sv: null, svMark: null });
// the place in the Tools tab (sub-tab, page, sort, filters, zoom) is kept while the same run is shown
let TOOLS = TOOLS_DEFAULT();

function prepTools() {
  numCols(R.tools, ["names", "attrs", "limits_auto"]); numCols(R.rollouts, ["names", "trial", "join"]);   // see numCols
  const EMPTY = { tq: [], t0: [], t1: [], name: [], ok: [], ro: [], g: [], turn: [], attr: [], names: [], attrs: [], limits: {} };
  const TW = R.task_waits?.t0 ? R.task_waits : null;
  const T = R.tools && R.tools.tq?.length ? R.tools : R.rollouts?.t0?.length || R.waits || R.task_samples || TW ? EMPTY : null;
  if (!T) { R.tl = null; return; }
  const n = T.tq.length, A = (i) => (T.attr[i] ? T.attrs[T.attr[i] - 1] || {} : {});
  // several declared pools (for example one for tool calls and one for grading): calls name theirs in the `pool`
  // attribute; the limit shown on the lane is the total
  const lim = Object.entries(T.limits || {});
  R.tl = { n, T, A, names: T.names, limit: lim.reduce((a, [, v]) => a + v, 0) || null, pools: lim.length > 1 ? lim.map(([name, size]) => ({ name, size })) : null, byRo: new Map() };
  for (let i = 0; i < n; i++) { const r = T.ro[i]; if (r >= 0) { if (!R.tl.byRo.has(r)) R.tl.byRo.set(r, []); R.tl.byRo.get(r).push(i); } }
  const S = R.series.tools || {};
  R.tl.maxWait = arrMax((S.waiting || []).map((v) => v || 0), 1);
  // A limit is shown only when the bundle has one: declared by the user, or found by the capture on a semaphore or an
  // executor the calls went through. `cap` only scales the running band; without a limit it is the most calls seen
  // running at once and is never called a pool or a number of slots.
  R.tl.cap = R.tl.limit || arrMax((S.slots_held || []).map((v) => v || 0), 1);
  R.tl.waitWord = R.tl.limit ? "waiting for a slot" : "waiting";
  R.tl.anyWait = (S.waiting || []).some((v) => v > 0);
  // Task waits: tasks of a rollout parked on something that is not a call. Never counted with the calls.
  // A task of a rollout is called by the name the user gave its asyncio task (create_task(..., name="agent 1")), else
  // "task N". Only the task name is used: an attribute of a span (agent=...) never names a lane.
  R.tl.roIdx = new Map((R.rollouts?.id || []).map((id, k) => [id, k]));
  R.tl.taskLabel = (ro, sub) => { const k = R.tl.roIdx.get(ro), nm = k == null ? null : R.rollouts.names?.[k]?.[sub]; return nm != null ? String(nm) : `task ${sub + 1}`; };
  R.tl.tw = TW; R.tl.maxPark = arrMax((S.parked || []).map((v) => v || 0), 1); R.tl.twByRo = new Map();
  if (TW) for (let i = 0; i < TW.t0.length; i++) { const r = TW.ro[i]; if (r >= 0) { if (!R.tl.twByRo.has(r)) R.tl.twByRo.set(r, []); R.tl.twByRo.get(r).push(i); } }
  R.tl.outcome = (i) => A(i).outcome || (T.ok[i] ? "ok" : "error");
  // A record marked `nested` (made automatically inside a wrapped call) or `outer` (a wrapper whose call a manual span
  // describes) is listed with the calls, but its time is already in another record: it adds to no total.
  R.tl.dup = (i) => { const a = A(i); return !!(a.nested || a.outer); };
  // [waiting, running] seconds of a call; a wrapper's `inner_wait_s` is the part of its time the records inside waited
  R.tl.wr = (i) => { const run = T.t1[i] - T.t0[i], sh = Math.min(run, Math.max(0, +A(i).inner_wait_s || 0)); return [T.t0[i] - T.tq[i] + sh, run - sh]; };
}
// calls that overlap the window, as indices
function toolsIn(w0, w1) { const { T, n } = R.tl, out = []; for (let i = 0; i < n; i++) if (T.t1[i] >= w0 && T.tq[i] <= w1) out.push(i); return out; }
// where rollout wall time went in the window: generate, waiting for a tool slot, running tools, other
function toolShare(w0, w1) {
  const Ro = R.rollouts; if (!Ro?.t0?.length) return null;
  let wall = 0, gen = 0, wait = 0, run = 0, n = 0, pre = 0, btw = 0, post = 0, req = 0;
  for (let i = 0; i < Ro.t0.length; i++) {
    if (Ro.t1[i] < w0 || Ro.t0[i] > w1) continue;
    n++; wall += Ro.t1[i] - Ro.t0[i]; gen += Ro.gen_s[i]; req += Ro.req_s?.[i] ?? Ro.gen_s[i]; wait += Ro.wait_s[i]; run += Ro.run_s[i];
    if (Ro.pre_s) { pre += Ro.pre_s[i]; btw += Ro.between_s[i]; post += Ro.post_s[i]; }
  }
  if (!wall) return null;
  return { n, wall, req, genS: gen, gen: gen / wall, wait: wait / wall, run: run / wall, other: Math.max(0, wall - gen - wait - run) / wall,
    phases: Ro.pre_s ? { pre: pre / wall, between: btw / wall, post: post / wall } : null };
}

// ---------------------------------------------------------------- timeline lane
// Two bands on one time axis. Bottom band: calls running, on a scale that ends at the pool size, so a full band is a
// full pool. Above it: calls waiting for a slot, on its own scale (waiting can be many times the pool size, and on one
// shared scale the running band would be a few pixels). A strip along the top marks a call that takes every slot.
const LANE = { runH: 24, exH: 6 };
// tasks parked at time t, per wait site (exact, from the wait table)
function parkedAt(t) {
  const TW = R.tl.tw, out = new Map(); if (!TW) return out;
  for (let i = 0; i < TW.t0.length; i++) { if (TW.t0[i] > t) break; if (TW.t1[i] >= t && TW.sub[i] >= 0) out.set(TW.site[i], (out.get(TW.site[i]) || 0) + 1); }
  return out;
}
// Up to three bands on one time axis, each with its own scale and its label on the left: tasks parked (task waits, not
// calls), calls waiting, calls running. The running band ends at the pool size only when the bundle has a limit.
// calls that take every slot, [tq, t0, t1]: from the calls once read, else the bundle's overview
const toolsExcl = () => (R.tl ? slotLayout().excl.map((i) => [R.tl.T.tq[i], R.tl.T.t0[i], R.tl.T.t1[i]]) : R.tools_overview?.excl || []);
function drawToolsLane(ctx, X, r, v0, v1, clipL, w) {
  const S = R.series.tools, tl = toolsHead(); if (!S || !tl) return;
  const excl = toolsExcl();
  const [i0, i1] = idxRange(v0, v1), a = Math.max(0, i0 - 1), b = Math.min(R.st.length, i1 + 1);
  const area = (arr, y0, hh, max, color) => {
    let open = false; ctx.beginPath();
    for (let k = a; k < b; k++) {
      const v = arr[k];
      if (v == null) { if (open) { ctx.lineTo(X(R.st[k - 1]), y0); open = false; } continue; }
      if (!open) { ctx.moveTo(X(R.st[k]), y0); open = true; }
      ctx.lineTo(X(R.st[k]), y0 - clamp(v / max, 0, 1) * hh);
      if (k === b - 1) ctx.lineTo(X(R.st[k]), y0);
    }
    ctx.fillStyle = color; ctx.fill();
  };
  const bands = [];
  if (S.parked) bands.push({ arr: S.parked, max: tl.maxPark, color: cssv("--c-other"), label: `tasks parked, not calls: up to ${fmtI(tl.maxPark)}` });
  if (S.waiting && (tl.anyWait || tl.limit)) bands.push({ arr: S.waiting, max: tl.maxWait, color: cssv("--c-wait"), label: `calls ${tl.waitWord}: up to ${fmtI(tl.maxWait)}` });
  if (S.running && tl.n) bands.push({ arr: S.running, max: tl.cap, color: cssv("--c-score"), label: tl.limit ? `calls running, of ${fmtI(tl.limit)} slots` : "calls running (no limit)", limit: !!tl.limit });
  const top = r.y + 4 + (excl.length ? LANE.exH + 2 : 0), H = r.y + r.h - 3 - top, bh = H / Math.max(1, bands.length);
  ctx.font = `11px ${cssv("--font-mono")}`; ctx.textBaseline = "alphabetic";
  bands.forEach((bd, j) => {
    const y0 = top + (j + 1) * bh - 1, hh = bh - 14;
    area(bd.arr, y0, hh, bd.max, bd.color);
    if (bd.limit) { ctx.strokeStyle = cssv("--ink"); ctx.globalAlpha = 0.6; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(clipL, y0 - hh + 0.5); ctx.lineTo(w - 8, y0 - hh + 0.5); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1; }
    // the label sits above its band on a strip of the lane's background, so data under it never runs through the text
    const tw = ctx.measureText(bd.label).width; ctx.fillStyle = cssv("--soft"); ctx.globalAlpha = 0.85; ctx.fillRect(clipL + 2, y0 - hh - 13, tw + 6, 12); ctx.globalAlpha = 1;
    ctx.fillStyle = cssv("--muted"); ctx.fillText(bd.label, clipL + 4, y0 - hh - 3);
  });
  // calls that take every slot: hatched while collecting the slots, solid while running with all of them
  for (const [tq, t0, t1] of excl) {
    if (t1 < v0 || tq > v1) continue;
    const xq = X(tq), x0 = X(t0), x1 = X(t1);
    ctx.fillStyle = hatch(ctx, cssv("--c-pause")); ctx.fillRect(xq, r.y + 2, Math.max(1, x0 - xq), LANE.exH);
    ctx.fillStyle = cssv("--c-pause"); ctx.fillRect(x0, r.y + 2, Math.max(1.5, x1 - x0), LANE.exH);
  }
  const p = TOOLS.pin;
  if (p && p.t1 >= v0 && p.tq <= v1) { ctx.strokeStyle = cssv("--ink"); ctx.lineWidth = 1.5; ctx.strokeRect(X(p.tq), r.y + 1, Math.max(2, X(p.t1) - X(p.tq)), r.h - 3); ctx.lineWidth = 1; }
}
function toolsLaneTip(card, t, k) {
  const S = R.series.tools, tl = toolsHead(); if (!S || !tl) return "";
  if (!R.tl) {   // the calls not read: the sampled counts at the cursor (exact, and by tool, once the Tools view has read them)
    const run = S.running?.[k] ?? 0, wait = S.waiting?.[k] ?? 0, parked = S.parked?.[k] ?? 0;
    const head = [tl.n ? `${fmtI(run)} call${run === 1 ? "" : "s"} running, ${fmtI(wait)} ${tl.waitWord}` : "", tl.tw ? `${fmtI(parked)} task${parked === 1 ? "" : "s"} parked` : ""].filter(Boolean).join(" · ");
    return card(wait ? cssv("--c-wait") : parked ? cssv("--c-other") : cssv("--c-score"), head, `<span class="small">sampled once a second; open the Tools view for the calls by tool</span>`);
  }
  const { T, A } = tl, sl = slotLayout(), wk = waitingAt(t), run = runningAt(t), wait = wk.reduce((x, y) => x + y, 0);   // exact at the cursor, not the nearest sample
  const park = parkedAt(t), parked = [...park.values()].reduce((x, y) => x + y, 0);
  if (!tl.n && !tl.tw) return card(cssv("--soft"), "nothing recorded here", "");
  const ex = sl.excl.find((i) => T.tq[i] <= t && T.t1[i] >= t);
  let body = "";
  if (tl.n) {
    body += `${SW(cssv("--c-score"))}<b>${fmtI(run)}</b> call${run === 1 ? "" : "s"} running${tl.limit ? ` of ${fmtI(tl.limit)} slots` : ""}<br>${SW(cssv("--c-wait"))}<b>${fmtI(wait)}</b> call${wait === 1 ? "" : "s"} ${tl.waitWord}`;
    body += wk.map((v, j) => (v ? `<br>&nbsp;&nbsp;${SW(toolColor(j))}${esc(T.names[j])}: ${fmtI(v)}` : "")).join("");
  }
  if (tl.tw) {
    body += `${body ? "<br>" : ""}${SW(cssv("--c-other"))}<b>${fmtI(parked)}</b> task${parked === 1 ? "" : "s"} parked, waiting for something that is not a call`;
    body += [...park.entries()].sort((x, y) => y[1] - x[1]).map(([j, v]) => `<br>&nbsp;&nbsp;${esc(tl.tw.sites[j])}: ${fmtI(v)}`).join("");
  }
  if (ex != null) {
    const collecting = t < T.t0[ex], a = A(ex);
    body += `<br>${SW(cssv("--c-pause"))}<b>${esc(T.names[T.name[ex]])}</b>${a.db ? " on " + esc(String(a.db)) : ""} ${collecting ? `is collecting all ${fmtI(a.slots)} slots: it holds the ones it has and waits for the rest, so no other call can start` : `holds all ${fmtI(a.slots)} slots while it runs, so no other call can start`}.`;
  }
  const head = [tl.n ? `${fmtI(run)} call${run === 1 ? "" : "s"} running, ${fmtI(wait)} ${tl.waitWord}` : "", tl.tw ? `${fmtI(parked)} task${parked === 1 ? "" : "s"} parked` : ""].filter(Boolean).join(" · ");
  return card(wait ? cssv("--c-wait") : parked ? cssv("--c-other") : cssv("--c-score"), head, body);
}

// ---------------------------------------------------------------- drilldown tab
function paneTools(p) {
  const tl = toolsHead();
  if (!tl) { p.innerHTML = `<p class="small">Tool calls were not captured in this run. Wrap tool code in <code>tool_span()</code>, or use TRL's stock tool calling, to record them.</p>`; return; }
  const subs = [["overview", "Overview"], ["flame", "Tool time flame"], ["cpu", "CPU stacks in tool code"], ["calls", "Calls"], ["rollout", "One rollout"]];
  p.innerHTML = `<div class="seg" id="tool-sub" style="margin:10px 0">${subs.map(([k, l]) => `<button data-k="${k}" aria-pressed="${k === TOOLS.sub}">${l}</button>`).join("")}</div><div id="tool-pane"></div>`;
  $$("#tool-sub button", p).forEach((b) => (b.onclick = () => { TOOLS.sub = b.dataset.k; paneTools(p); }));
  const q = $("#tool-pane", p);
  if (!R.tl && TOOLS.sub !== "overview") return toolsLater(q, () => paneTools(p));   // every other tab reads the calls
  ({ overview: toolOverview, flame: toolFlame, cpu: toolCpu, calls: toolCalls, rollout: toolRollout })[TOOLS.sub](q);
}
// numbers only: sorted as a typed array, natively, several times faster than with a comparator
const quant = (v, q) => { if (!v.length) return null; const s = v.every((x) => typeof x === "number") ? Float64Array.from(v).sort() : [...v].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };
const hatchCss = (c) => `repeating-linear-gradient(135deg, ${c} 0 2px, color-mix(in srgb, ${c} 25%, transparent) 2px 6px)`;

// What the Overview draws over [w0, w1], as data: from the calls once they are read; build/tools_overview.py computes
// the same for the window the page opens on, so the view opens without them.
function toolsOverviewData(w0, w1) {
  const { T, A } = R.tl, inw = toolsIn(w0, w1), idx = inw.filter((i) => !R.tl.dup(i));
  const by = T.names.map(() => ({ wait: [], run: [], fail: 0 }));
  for (const i of idx) { const b = by[T.name[i]], [w, r] = R.tl.wr(i); b.wait.push(w); b.run.push(r); if (!T.ok[i]) b.fail++; }
  const sum = (v) => v.reduce((a, b) => a + b, 0), rows = [];
  by.forEach((b, k) => { if (b.run.length) rows.push([k, b.run.length, b.fail, sum(b.wait), sum(b.run), quant(b.wait, 0.5), quant(b.wait, 0.9), arrMax(b.wait), quant(b.run, 0.5), quant(b.run, 0.9), arrMax(b.run)]); });
  // task-seconds of the rollouts in the window: their wall time times the tasks a rollout runs (1 unless it runs several)
  const tpr = R.tl.tw?.tasks && R.rollouts?.t0?.length ? Math.max(1, R.tl.tw.tasks / R.rollouts.t0.length) : 1;
  // the 15 longest waits, with what each waited behind
  const waited = inw.filter((i) => T.t0[i] - T.tq[i] > 0).sort((a, b) => T.t0[b] - T.tq[b] - (T.t0[a] - T.tq[a])).slice(0, 15);
  const waits = waited.map((i) => [T.tq[i], T.t0[i], T.t1[i], T.name[i], A(i).db ? A(i).db : null, R.tl.limit ? waitedBehind(i) : null]);
  // the slowest rollouts
  const Ro = R.rollouts, cand = [];
  if (Ro?.t0) for (let i = 0; i < Ro.t0.length; i++) if (Ro.t1[i] >= w0 && Ro.t0[i] <= w1) cand.push(i);
  cand.sort((a, b) => Ro.t1[b] - Ro.t0[b] - (Ro.t1[a] - Ro.t0[a]));
  const slow = cand.slice(0, 12).map((i) => [Ro.id[i], Ro.g[i], Ro.t0[i], Ro.t1[i], Ro.gen_s[i], Ro.split?.[i]]);
  return { n: idx.length, sh: toolShare(w0, w1), tpr, by: rows, maxTot: arrMax(by.map((b) => sum(b.wait) + sum(b.run)), 1e-9), waits, slow };
}
// The words around the numbers (pool, waiting, whether any call waited): from the calls once read, else from the
// overview the bundle carries.
function toolsHead() {
  if (R.tl) return R.tl;
  const O = R.tools_overview; if (!O) return null;
  if (R._th?.O === O) return R._th;
  const limit = Object.values(O.limits || {}).reduce((a, v) => a + v, 0) || null, S = R.series.tools || {}, top = (k) => arrMax((S[k] || []).map((v) => v || 0), 1);
  return (R._th = { O, names: O.names, n: O.n, limit, waitWord: limit ? "waiting for a slot" : "waiting", anyWait: (S.waiting || []).some((v) => v > 0), tw: R.task_waits?.t0 ? R.task_waits : null,
    maxWait: top("waiting"), maxPark: top("parked"), cap: limit || top("slots_held") });
}
// the Overview's data for the current window: the bundle's while that window is the one it was computed for
const toolsData = () => (R.tl ? toolsOverviewData(STATS.w0, STATS.w1) : R.tools_overview?.window[0] === STATS.w0 && R.tools_overview.window[1] === STATS.w1 ? R.tools_overview.data : null);
// a part of the Tools view that needs the calls: a loading line, the read, then `again`
function toolsLater(el, again) {
  el.innerHTML = `<p class="small ld">Loading the tool calls…</p>`;
  need("tools").then(() => { if (el.isConnected) again(); });
}

function toolOverview(p) {
  const TH = toolsHead(), O = toolsData();
  if (!O) return toolsLater(p, () => toolOverview(p));   // another window than the bundle's
  const sh = O.sh, tpr = O.tpr, taskS = sh ? sh.wall * tpr : 0;
  let h = "";
  // on a sandbox run every rollout second is a sandbox call: these shares say little there, the drilldown's Sandboxes section says it in seconds by phase
  const fold = [];
  const sbx = R.sbx || sbxPending();
  if (sbx) h += `<p class="small" style="margin:6px 0">This run has sandboxes: their rollouts, phases, commands and stacks are in the drilldown's <b>Sandboxes</b> section. <button id="tool-sbx">Open Sandboxes</button></p>`;
  const at0 = h.length;
  if (sh) {
    const seg = [["generating (waiting for vLLM)", sh.gen, stageColor("generating"), false], [TH.limit ? "calls waiting for a slot" : "calls waiting", sh.wait, cssv("--c-wait"), true], ["calls running", sh.run, cssv("--c-score"), false], ["other (prompting, parsing, queueing)", sh.other, cssv("--c-other"), false]];
    h += `<h4 class="th">Where rollout time goes <span class="small">${fmtN(sh.n)} rollouts in the window, ${fmtS(sh.wall / sh.n)} each on average</span></h4>
      <div class="tbar">${seg.map(([l, v, c, hat]) => (v > 0.002 ? `<i style="flex:${v};background:${hat ? hatchCss(c) : c}" data-tip="${esc(l)}: ${pct(v, 1)} of rollout wall time"></i>` : "")).join("")}</div>
      <div class="legend" style="border:0;padding:4px 0 0">${seg.map(([l, v, c, hat]) => `<span><i style="background:${hat ? hatchCss(c) : c}"></i>${l} <b>${pct(v, 1)}</b></span>`).join("")}</div>`;
  }
  if (sbx && sh) { fold.push(h.slice(at0)); h = h.slice(0, at0); }
  if (sh && sh.req > sh.genS * 1.05) h += `<p class="small" style="margin-top:6px">These rollouts run several requests at once: <b>${(sh.req / sh.genS).toFixed(2)}</b> in flight on average while a rollout generates. "Generating" is the time with at least one request in flight, and each second of a rollout is counted once (generating, else a tool running, else a call waiting).</p>`;
  h += taskTimeHtml();
  const TS = R.task_samples;
  if (TS?.rows?.length) {
    h += `<h4 class="th">Sampled task states <span class="small">the sampler's raw counts, once a second over the whole run: ${fmtN(TS.samples)} samples, ${esc(TS.mean_tasks)} tasks on average. A place is the innermost frame of the task that is not library code.</span></h4><table class="ttab"><thead><tr><th>Where</th><th>Share of sampled states</th><th>Tasks there on average</th></tr></thead><tbody>${TS.rows.slice(0, 10).map((r) => `<tr><td class="mono">${esc(r.where)}</td><td class="mono">${pct(r.share, 1)}</td><td class="mono">${esc(r.mean_tasks)}</td></tr>`).join("")}</tbody></table>`;
  }
  if (sh?.phases) {
    const at = h.length, ph = [["generation requests", sh.gen, stageColor("generating")], ["before the first request", sh.phases.pre, cssv("--c-collate")], ["between requests", sh.phases.between, cssv("--c-opt")], ["after the last request", sh.phases.post, cssv("--c-bwd")]];
    h += `<h4 class="th">Where in a rollout the time sits <span class="small">known for any loop: the gaps around the generation requests, whatever the code does in them</span></h4>
      <div class="tbar">${ph.map(([l, v, c]) => (v > 0.002 ? `<i style="flex:${v};background:${c}" data-tip="${esc(l)}: ${pct(v, 1)} of rollout wall time"></i>` : "")).join("")}</div>
      <div class="legend" style="border:0;padding:4px 0 0">${ph.map(([l, v, c]) => `<span><i style="background:${c}"></i>${l} <b>${pct(v, 1)}</b></span>`).join("")}</div>`;
    if (sbx) { fold.push(h.slice(at)); h = h.slice(0, at); }
  }
  if (fold.length) h += `<details style="margin-top:8px"><summary class="small" style="cursor:pointer">Rollout time as shares of tool calls and generation (the tool-call view; on a sandbox run the Sandboxes section splits it by phase)</summary>${fold.join("")}</details>`;
  if (R.waits?.groups?.length) {
    h += `<h4 class="th">Waits on locks, semaphores and queues <span class="small">inside rollouts, 5 ms or longer, whole run: ${fmtN(R.waits.count)} waits, ${fmtS(R.waits.total_s)} in total</span></h4><table class="ttab"><thead><tr><th>Waited on</th><th>Created at</th><th>Permits</th><th>Waits</th><th>Total</th><th>p50</th><th>p90</th><th>Longest</th><th>Most waiters</th></tr></thead><tbody>${R.waits.groups.slice(0, 8).map((g) => `<tr><td>asyncio.${esc(g.what)}</td><td class="mono">${esc(String(g.site))}</td><td>${g.permits ?? "–"}</td><td>${fmtN(g.count)}</td><td class="mono">${fmtS(g.total_s)}</td><td class="mono">${fmtS(g.p50_s)}</td><td class="mono">${fmtS(g.p90_s)}</td><td class="mono">${fmtS(g.max_s)}</td><td>${fmtI(g.max_waiters)}</td></tr>`).join("")}</tbody></table>`;
  }
  // records the automatic capture did not write: say so next to the numbers they are missing from
  const ac = R.meta?.summary?.auto_capture?.counts, lost = ac ? (ac.dropped_rate_cap || 0) + (ac.dropped_global_cap || 0) : 0;
  if (lost || ac?.hook_errors) h += `<p class="small" style="margin-top:10px"><b class="r">Incomplete:</b> ${lost ? `${fmtN(lost)} automatic records were dropped by the rate cap (${fmtN(ac.dropped_rate_cap || 0)} per name, ${fmtN(ac.dropped_global_cap || 0)} overall), so calls and waits below are undercounted where the same call ran more than ${fmtN(R.meta.summary.auto_capture.max_records_per_s || 500)} times a second. ` : ""}${ac?.hook_errors ? `${fmtN(ac.hook_errors)} records were lost to errors inside the capture hooks.` : ""}</p>`;
  if (!TH.n) { p.innerHTML = h + `<p class="small" style="margin-top:12px">No tool call was recorded in this run: no stock tool call, no thread-pool call inside a rollout, and no <code>tool_span</code>. A tool that is a plain function called inside a custom rollout loop is not seen without a <code>tool_span</code>.</p><h4 class="th">Slowest rollouts in the window</h4><div id="tool-slow"></div>`; tipify(p); toolSbxBtn(p); slowestRollouts(p, O); return; }
  h += `<h4 class="th">By tool <span class="small">${fmtN(O.n)} calls in the window. Hatched = ${TH.waitWord}, solid = running. The last column is the calls' seconds over the task-seconds of the rollouts in the window${tpr > 1.05 ? ` (${tpr.toFixed(1)} tasks per rollout)` : ""}.</span></h4><table class="ttab"><thead><tr><th>Tool</th><th>Calls</th><th>Failed</th><th>Wait p50</th><th>Wait p90</th><th>Wait max</th><th>Run p50</th><th>Run p90</th><th>Run max</th><th style="width:30%">Share of task time</th></tr></thead><tbody>`;
  for (const [k, nRun, fail, w, r, wp50, wp90, wmax, rp50, rp90, rmax] of O.by) {
    const nm = TH.names[k], c = toolColor(k), maxTot = O.maxTot;
    const sp = (v) => (taskS ? (v / taskS < 0.0005 && v > 0 ? "<0.1%" : pct(v / taskS, 1)) : "–");
    h += `<tr><td>${SW(c)}${esc(nm)}</td><td>${fmtN(nRun)}</td><td>${fail ? `<b class="r">${fmtN(fail)}</b>` : "0"}</td><td>${fmtS(wp50)}</td><td>${fmtS(wp90)}</td><td>${fmtS(wmax)}</td><td>${fmtS(rp50)}</td><td>${fmtS(rp90)}</td><td>${fmtS(rmax)}</td>
      <td><div class="tbar s" style="width:${Math.max(2, (100 * (w + r)) / maxTot)}%"><i style="flex:${w};background:${hatchCss(c)}" data-tip="waiting: ${sp(w)} of task time (${fmtS(w)} of call time summed over calls)"></i><i style="flex:${r};background:${c}" data-tip="running: ${sp(r)} of task time (${fmtS(r)} of call time summed over calls)"></i></div><span class="small mono">${sp(w)} waiting · ${sp(r)} running</span></td></tr>`;
  }
  h += `</tbody></table>`;
  // The slot view exists only when the bundle has a limit: without one there are no slots to hold.
  if (TH.limit) h += `<h4 class="th">Who holds the slots, and who waits <span class="small">top: calls waiting for a slot. Bottom: one row per slot, one bar per running call.</span></h4><div id="tool-slots"></div>`;
  else h += `<p class="small" style="margin-top:10px">No limit applies to these calls: none was declared and the capture found no semaphore or thread pool that they went through. So there is no pool, no slot, and nothing to queue behind.</p>`;
  if (TH.anyWait) h += `<h4 class="th">Longest waits <span class="small">the 15 calls that waited longest in the window${TH.limit ? ", and what they waited behind" : ""}</span></h4><div id="tool-waits"></div>`;
  h += `<h4 class="th">Slowest rollouts in the window <span class="small">click one to read it turn by turn</span></h4><div id="tool-slow"></div>`;
  p.innerHTML = h;
  tipify(p);
  toolSbxBtn(p);
  // the slot rows lay out every call: read when asked for
  const view = TH.limit && R.tl ? slotView($("#tool-slots", p), p.parentElement) : null;
  if (TH.limit && !R.tl) { const el = $("#tool-slots", p); el.innerHTML = `<button>Show the slots</button> <span class="small">reads every tool call</span>`; $("button", el).onclick = () => toolsLater(el, () => paneTools(p.parentElement)); }
  if (TH.anyWait) longestWaits($("#tool-waits", p), view, O);
  slowestRollouts(p, O);
}
function toolSbxBtn(p) { const b = $("#tool-sbx", p); if (b) b.onclick = () => { Object.assign(SBV, { at: null, lvl: null, page: 0 }); sbxShow("all"); }; }
// Task time: every task of every rollout counted for the rollout's whole wall time (four agents in a 60 s rollout are
// 240 task-seconds). Shares only: a sum of task-seconds over a run is not a duration anyone waited.
function taskTimeHtml() {
  const TW = toolsHead().tw; if (!TW?.time) return "";
  const t = TW.time, multi = TW.tasks > (R.rollouts?.t0?.length ?? R.tools_overview?.n_ro ?? 0);
  const seg = [["generating", t.generate, stageColor("generating"), false], ["parked: waiting for something that is not a call", t.parked, cssv("--c-other"), true], [toolsHead().limit ? "calls waiting for a slot" : "calls waiting", t.call_wait, cssv("--c-wait"), true], ["calls running", t.call_run, cssv("--c-score"), false], ["done: after the task's last request, call or wait", t.done, cssv("--c-bwd"), false], ["other (prompting, parsing, not sampled)", t.other, cssv("--c-collate"), false]];
  let h = `<h4 class="th">Where task time goes <span class="small">share of task time over the whole run: ${fmtN(TW.tasks)} tasks in ${fmtN(R.rollouts?.t0?.length ?? R.tools_overview?.n_ro ?? 0)} rollouts${multi ? " (a rollout runs several tasks at once, each counted for the rollout's whole duration)" : ""}</span></h4>
    <div class="tbar">${seg.map(([l, v, c, hat]) => (v > 0.002 ? `<i style="flex:${v};background:${hat ? hatchCss(c) : c}" data-tip="${esc(l)}: ${pct(v, 1)} of task time"></i>` : "")).join("")}</div>
    <div class="legend" style="border:0;padding:4px 0 0">${seg.map(([l, v, c, hat]) => `<span><i style="background:${hat ? hatchCss(c) : c}"></i>${l} <b>${pct(v, 1)}</b></span>`).join("")}</div>`;
  if (TW.by_name?.length) {
    const cols = [["generate", "Generating"], ["parked", "Parked"], ["call_wait", toolsHead().limit ? "Calls waiting for a slot" : "Calls waiting"], ["call_run", "Calls running"], ["done", "Done"], ["other", "Other"]], [byName, byNameBar] = pgRows("tw-name", TW.by_name);
    h += `<h4 class="th">The same, per task name <span class="small">tasks are called by the name their asyncio task was given; shares of each name's own task time</span></h4><table class="ttab"><thead><tr><th>Task</th><th>Tasks</th>${cols.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead><tbody>${byName.map((r) => `<tr><td>${esc(r.name)}</td><td>${fmtN(r.tasks)}</td>${cols.map(([k]) => `<td class="mono">${pct(r[k], 1)}</td>`).join("")}</tr>`).join("")}</tbody></table>${byNameBar}`;
  }
  if (TW.rows?.length) {
    const src = (r) => (r.src === "span" ? "tool_span(kind=\"wait\")" : "sampled once a second");
    h += `<h4 class="th">Task waits <span class="small">tasks parked on something that is not a call (a teammate's message, an event, a future), by where they wait. Not tool calls: they hold no slot and are in no tool total.</span></h4><table class="ttab"><thead><tr><th>Waiting at</th><th>Seen by</th><th>Waits</th><th>Share of task time</th><th>Median</th><th>p90</th><th>Longest</th></tr></thead><tbody>${TW.rows.slice(0, 10).map((r) => `<tr><td class="mono">${esc(r.site)}${r.own_task ? ` <span class="small">${r.task_name ? esc(r.task_name) + ": " : ""}the rollout's own task, waiting for the tasks it started</span>` : ""}</td><td class="small">${src(r)}</td><td>${fmtN(r.count)}</td><td class="mono">${r.share == null ? "–" : pct(r.share, 1)}</td><td class="mono">${fmtS(r.p50_s)}</td><td class="mono">${fmtS(r.p90_s)}</td><td class="mono">${fmtS(r.max_s)}</td></tr>`).join("")}</tbody></table>${TW.rows.some((r) => r.src !== "span") ? `<p class="small">A sampled wait is as long as the number of samples that saw it: waits shorter than a second are mostly missed, and two waits at the same place with less than a second between them count as one.</p>` : ""}`;
  }
  return h;
}
function slowestRollouts(p, O) {
  const names = toolsHead().names, top = O.slow, mx = arrMax(top.map(([, , a, b]) => b - a), 1e-9);
  $("#tool-slow", p).innerHTML = top.length ? top.map(([id, g, a, b, genS, split]) => {
    const wall = b - a, sp = split || {}, segs = [[`generating ${fmtS(genS)}`, genS, stageColor("generating"), false]];
    for (const k in sp) { segs.push([`${names[k]}: waiting ${fmtS(sp[k][0])}`, sp[k][0], toolColor(+k), true]); segs.push([`${names[k]}: running ${fmtS(sp[k][1])}`, sp[k][1], toolColor(+k), false]); }
    const used = segs.reduce((a, s) => a + s[1], 0); segs.push([`other ${fmtS(Math.max(0, wall - used))}`, Math.max(0, wall - used), cssv("--c-other"), false]);
    return `<div class="trow" data-ro="${id}"><span class="mono small">rollout ${id} · group ${g} · ${fmtS(wall)}</span><div class="tbar s" style="width:${(100 * wall) / mx}%">${segs.map(([l, v, c, hat]) => (v > 0 ? `<i style="flex:${v};background:${hat ? hatchCss(c) : c}" data-tip="${esc(l)}"></i>` : "")).join("")}</div></div>`;
  }).join("") : `<p class="small">No rollout record in this window.</p>`;
  tipify($("#tool-slow", p));
  $$("#tool-slow .trow", p).forEach((d) => (d.onclick = () => { if (sbxPending()) return need("sbx").then(() => sbxOpen(+d.dataset.ro)); if (sbxOpen(+d.dataset.ro)) return; TOOLS.ro = +d.dataset.ro; TOOLS.sub = "rollout"; paneTools(p.parentElement); }));
}
// data-tip holds plain text (tool names come from the bundle). The browser decodes the attribute, and showTip assigns
// HTML, so the text is escaped again here.
// attributes of a call the viewer gives no meaning to, as "key=value" text (a tool_span may carry anything)
const KNOWN_ATTRS = new Set(["db", "fp", "q", "rows", "outcome", "pool", "slots", "nested", "outer", "inner", "inner_wait_s", "src", "tool", "error", "x"]);
function otherAttrs(a) { return Object.entries(a).filter(([k]) => !KNOWN_ATTRS.has(k)).map(([k, v]) => `${k}=${String(v).slice(0, 80)}`).join(" "); }
function tipify(root) { $$("[data-tip]", root).forEach((e) => { e.onmousemove = (ev) => showTip(ev, esc(e.dataset.tip)); e.onmouseleave = hideTip; }); }
function callTip(i) {
  const { T, A } = R.tl, a = A(i), wait = T.t0[i] - T.tq[i], run = T.t1[i] - T.t0[i];
  return `${SW(toolColor(T.name[i]))}<b>${esc(T.names[T.name[i]])}</b>${a.db ? ` on <b>${esc(String(a.db))}</b>` : ""}${a.nested && a.tool ? ` <span class="muted">inside ${esc(String(a.tool))}, counted there</span>` : a.outer ? ` <span class="muted">described by a tool_span inside it, counted there</span>` : ""}<br>waited <b>${fmtS(wait)}</b>${R.tl.limit ? " for a slot" : ""}, ran <b>${fmtS(run)}</b>, ${esc(R.tl.outcome(i))}${a.slots > 1 ? ` · held ${a.slots} slots` : ""}<br><span class="mono">asked at ${fmtS(T.tq[i])}${T.ro[i] >= 0 ? ` · rollout ${T.ro[i]}` : ""}${T.ro[i] >= 0 && (T.sub?.[i] ?? -1) >= 0 && R.rollouts?.names?.[R.tl.roIdx.get(T.ro[i])] ? ` · ${esc(R.tl.taskLabel(T.ro[i], T.sub[i]))}` : ""}${T.turn[i] >= 0 ? ` · after turn ${T.turn[i]}` : ""}${a.rows != null ? ` · ${fmtI(a.rows)} rows` : ""}</span>${a.fp ? `<br><span class="muted mono">${esc(String(a.fp).slice(0, 140))}</span>` : ""}`;
}

// tool wall-time flame: tool -> phase -> db -> query shape. Width = seconds summed over calls.
function toolFlame(p) {
  const { T, A } = R.tl, S = STATS, idx = toolsIn(S.w0, S.w1).filter((i) => !R.tl.dup(i));
  const mk = (name, extra = {}) => ({ name, v: 0, n: 0, mx: 0, ch: new Map(), ...extra });
  const root = mk("tool calls");
  const add = (path, v) => { let cur = root; cur.v += v; cur.n++; for (const [name, extra] of path) { if (!cur.ch.has(name)) cur.ch.set(name, mk(name, extra)); cur = cur.ch.get(name); cur.v += v; cur.n++; cur.mx = Math.max(cur.mx, v); } };
  for (const i of idx) {
    const a = A(i), k = T.name[i], [wait, run] = R.tl.wr(i);
    const tail = [];
    if (a.db != null) tail.push([String(a.db), { k }]);
    tail.push([a.fp ? String(a.fp) : R.tl.outcome(i), { k }]);
    if (wait > 0) add([[T.names[k], { k }], [R.tl.waitWord, { k, wait: true }], ...tail.map(([n, e]) => [n, { ...e, wait: true }])], wait);
    if (run > 0) add([[T.names[k], { k }], ["running", { k }], ...tail], run);
  }
  const fin = (n) => { n.ch = [...n.ch.values()].sort((a, b) => b.v - a.v); n.ch.forEach(fin); return n; };
  fin(root);
  p.innerHTML = `<div class="small">Call-seconds of every tool call in the window, summed: tool → waiting or running → the call's <code>db</code> and <code>fp</code> attributes when it has them. ${fmtN(idx.length)} calls, ${fmtS(root.v)} call-seconds. Hatched = ${R.tl.waitWord}. Task waits are not in here. Click to zoom, click the top bar to zoom out.</div><div class="crumbs"></div><canvas class="flame"></canvas>`;
  if (!root.v) { p.innerHTML += `<p class="small">No tool call in this window.</p>`; return; }
  new Flame($("canvas", p), root, {
    color: (n) => (n === root ? cssv("--c-other") : toolColor(n.k ?? 0)), hatch: (n) => n.wait, fmt: (v) => fmtS(v),
    kind: (n) => (n === root ? "" : n.wait ? (R.tl.limit ? "time before the call got a slot" : "time before the call started running") : "time the call was running"),
    desc: (n) => `${fmtN(n.n)} calls · mean ${fmtS(n.v / Math.max(1, n.n))}${n.mx ? ` · longest ${fmtS(n.mx)}` : ""}`,
    onZoom: (anc, fl) => crumbs($(".crumbs", p), anc, fl),
  });
}

// CPU stacks of the rollout worker, cut down to what runs under tool code
function toolCpu(p) {
  const keys = flameKeys("rollout");
  if (!keys.length) { p.innerHTML = `<p class="small">CPU stacks were not captured for the rollout worker in this run (py-spy window off, or it could not attach).</p>`; return; }
  if (!keys.includes(TOOLS.cpuKey)) TOOLS.cpuKey = keys.find((k) => /native/.test(k)) || keys[0];
  const F = R.flames[TOOLS.cpuKey], pats = R.meta.tool_frames || [];
  const isTool = (f) => pats.some((s) => f.includes(s));
  let total = 0, kept = 0; const stacks = {};
  for (const [st, n] of Object.entries(F.stacks)) {
    total += n;
    if (TOOLS.cpuAll) { stacks[st] = n; continue; }
    const fr = st.split(";"), j = fr.findIndex(isTool);
    if (j < 0) continue;
    kept += n; const key = fr.slice(j).join(";"); stacks[key] = (stacks[key] || 0) + n;
  }
  p.innerHTML = `<div class="seg" style="margin:0 8px 8px 0">${keys.map((k) => `<button data-key="${esc(k)}" aria-pressed="${k === TOOLS.cpuKey}">${/native/.test(k) ? "with native frames" : /^rollout_w/.test(k) ? `session worker ${k.slice(9)}` : "Python frames"}</button>`).join("")}</div>
    <div class="seg" style="margin:0 0 8px"><button data-all="0" aria-pressed="${!TOOLS.cpuAll}">Tool code only</button><button data-all="1" aria-pressed="${TOOLS.cpuAll}">Whole process</button></div>
    <div class="small">py-spy on the rollout worker and its threads, ${fmtN(total)} samples at ${esc(F.rate_hz)} Hz over ${fmtS(F.window[1] - F.window[0])} (t = ${fmtS(F.window[0])} → ${fmtS(F.window[1])}). ${TOOLS.cpuAll ? "Every stack of the process." : `<b>${pct(kept / Math.max(1, total), 1)}</b> of the samples pass through tool code (${fmtN(kept)}); each stack starts at its first tool frame.`} Hatched red frames are blocking calls (locks, waits, sleeps).</div>
    <div class="crumbs"></div><canvas class="flame"></canvas>
    <div class="legend" style="border:0;padding:0">${Object.entries(KIND_COL).map(([k, c]) => `<span><i style="background:var(${c})"></i>${KIND_LABEL[k]}</span>`).join("")}</div>
    <h4 class="th">Top self time</h4><div class="selftop"></div>`;
  $$("button[data-key]", p).forEach((b) => (b.onclick = () => { TOOLS.cpuKey = b.dataset.key; toolCpu(p); }));
  $$("button[data-all]", p).forEach((b) => (b.onclick = () => { TOOLS.cpuAll = b.dataset.all === "1"; toolCpu(p); }));
  if (!Object.keys(stacks).length) { $(".crumbs", p).innerHTML = `<span class="small">No sampled stack passes through tool code (${esc(pats.join(", "))}).</span>`; return; }
  const root = stacksToTree(stacks, TOOLS.cpuAll ? TOOLS.cpuKey : "tool code");
  new Flame($("canvas", p), root, {
    color: (n) => cssv(KIND_COL[frameKind(n.name)]), hatch: (n) => frameKind(n.name) === "block", kind: (n) => KIND_LABEL[frameKind(n.name)],
    fmt: (v) => `${fmtN(v)} samples (${fmtS(v / F.rate_hz)})`, onZoom: (anc, fl) => crumbs($(".crumbs", p), anc, fl),
  });
  const self = new Map();
  for (const [st, n] of Object.entries(stacks)) { const leaf = st.split(";").pop(); self.set(leaf, (self.get(leaf) || 0) + n); }
  const tot = [...self.values()].reduce((a, b) => a + b, 0);
  $(".selftop", p).innerHTML = `<table class="ttab"><tbody>${[...self.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12).map(([f, n]) => `<tr><td>${SW(cssv(KIND_COL[frameKind(f)]))}<span class="mono">${esc(trimFrame(f))}</span></td><td>${pct(n / tot, 1)}</td><td class="mono">${fmtS(n / F.rate_hz)}</td></tr>`).join("")}</tbody></table>`;
}

// sortable, filterable, paged table of individual calls. Only the visible page is rendered.
function toolCalls(p) {
  const { T, A } = R.tl, S = STATS;
  const all = toolsIn(S.w0, S.w1);
  const outcomes = [...new Set(all.map((i) => R.tl.outcome(i)))].sort();
  // a call opened from another view must be visible: drop a filter that hides it
  if (TOOLS.jump != null) {
    if (TOOLS.fName !== "" && T.name[TOOLS.jump] !== +TOOLS.fName) TOOLS.fName = "";
    if (TOOLS.fOut && R.tl.outcome(TOOLS.jump) !== TOOLS.fOut) TOOLS.fOut = "";
  }
  let idx = all;
  if (TOOLS.fName !== "") idx = idx.filter((i) => T.name[i] === +TOOLS.fName);
  if (TOOLS.fOut) idx = idx.filter((i) => R.tl.outcome(i) === TOOLS.fOut);
  const key = { start: (i) => T.tq[i], wait: (i) => T.t0[i] - T.tq[i], run: (i) => T.t1[i] - T.t0[i], tool: (i) => T.name[i], db: (i) => String(A(i).db ?? ""), out: (i) => R.tl.outcome(i), ro: (i) => T.ro[i], turn: (i) => T.turn[i], rows: (i) => A(i).rows ?? -1 }[TOOLS.sort];
  const ts = performance.now(), keys = new Map(idx.map((i) => [i, key(i)])), dir = TOOLS.desc ? -1 : 1;
  idx.sort((a, b) => { const x = keys.get(a), y = keys.get(b); return (x < y ? -1 : x > y ? 1 : a - b) * dir; });
  window.__toolSortMs = Math.round((performance.now() - ts) * 10) / 10;
  const state = [TOOLS.sort, TOOLS.desc, TOOLS.fName, TOOLS.fOut, S.w0, S.w1].join("|");
  if (TOOLS.callsState !== state) { TOOLS.callsState = state; TOOLS.page = 0; }
  const per = TOOLS.per, pages = Math.max(1, Math.ceil(idx.length / per));
  if (TOOLS.jump != null) { const pos = idx.indexOf(TOOLS.jump); if (pos >= 0) { TOOLS.page = Math.floor(pos / per); TOOLS.focus = TOOLS.jump; } TOOLS.jump = null; }
  TOOLS.page = clamp(TOOLS.page, 0, pages - 1);
  const first = TOOLS.page * per, shown = idx.slice(first, first + per);
  // Database, Rows and the task are shown only when some call carries them
  const hasDb = all.some((i) => A(i).db != null), hasRows = all.some((i) => A(i).rows != null), hasQ = all.some((i) => A(i).q != null || A(i).fp != null), hasSub = all.some((i) => (T.sub?.[i] ?? -1) > 0);
  const cols = [["start", "Asked at"], ["tool", "Tool"], ...(hasDb ? [["db", "Database"]] : []), ["wait", "Waited"], ["run", "Ran"], ["out", "Outcome"], ["ro", hasSub ? "Rollout / group / task" : "Rollout / group"], ["turn", "Turn"], ...(hasRows ? [["rows", "Rows"]] : [])];
  const num = (v) => v.toLocaleString("en-US");
  p.innerHTML = `<div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:8px">
      <label class="small">Tool <select id="tc-name"><option value="">all</option>${T.names.map((n, k) => `<option value="${k}" ${String(k) === TOOLS.fName ? "selected" : ""}>${esc(n)}</option>`).join("")}</select></label>
      <label class="small">Outcome <select id="tc-out"><option value="">all</option>${outcomes.map((o) => `<option ${o === TOOLS.fOut ? "selected" : ""}>${esc(o)}</option>`).join("")}</select></label>
      <span class="seg"><button data-pg="first" ${TOOLS.page ? "" : "disabled"} title="First page">«</button><button data-pg="prev" ${TOOLS.page ? "" : "disabled"}>‹ previous</button><button data-pg="next" ${TOOLS.page < pages - 1 ? "" : "disabled"}>next ›</button><button data-pg="last" ${TOOLS.page < pages - 1 ? "" : "disabled"} title="Last page">»</button></span>
      <span class="small mono" id="tc-range">${idx.length ? `rows ${num(first + 1)}–${num(first + shown.length)} of ${num(idx.length)}` : "no rows"}${idx.length !== all.length ? ` (filtered from ${num(all.length)})` : ""} · page ${TOOLS.page + 1} of ${num(pages)}</span>
      <label class="small">Rows per page <select id="tc-per">${[50, 100, 200].map((n) => `<option ${n === per ? "selected" : ""}>${n}</option>`).join("")}</select></label></div>
    <div class="small" style="margin-bottom:6px">Calls in the drilldown window. Click a column to sort, a row to show the call on the timeline, the last column to read it in full.</div>
    <div style="overflow-x:auto"><table class="ttab calls"><thead><tr>${cols.map(([k, l]) => `<th data-k="${k}" class="sortable">${l}${TOOLS.sort === k ? (TOOLS.desc ? " ↓" : " ↑") : ""}</th>`).join("")}<th>${hasQ ? "Query" : "Detail"}</th></tr></thead><tbody>
    ${shown.map((i) => { const a = A(i), o = R.tl.outcome(i), q = a.q ?? a.fp ?? otherAttrs(a); return `<tr data-i="${i}" class="${i === TOOLS.focus ? "cur" : ""}"><td class="mono">${fmtS(T.tq[i])}</td><td>${SW(toolColor(T.name[i]))}${esc(T.names[T.name[i]])}</td>${hasDb ? `<td>${esc(String(a.db ?? "–"))}</td>` : ""}<td class="mono">${fmtS(T.t0[i] - T.tq[i])}</td><td class="mono">${fmtS(T.t1[i] - T.t0[i])}</td><td>${o === "ok" ? "ok" : `<b class="r">${esc(o)}</b>`}</td><td class="mono">${T.ro[i] >= 0 ? T.ro[i] : "–"} / ${T.g[i] >= 0 ? T.g[i] : "–"}${hasSub ? ` / ${(T.sub?.[i] ?? -1) >= 0 ? esc(R.tl.taskLabel(T.ro[i], T.sub[i]).replace(/^task /, "")) : "–"}` : ""}</td><td class="mono">${T.turn[i] >= 0 ? T.turn[i] : "–"}</td>${hasRows ? `<td class="mono">${a.rows != null ? fmtI(a.rows) : "–"}</td>` : ""}<td class="q mono${TOOLS.open.has(i) ? " open" : ""}" title="${esc(String(q))}">${esc(String(q))}${a.error ? `<br><span class="r">${esc(String(a.error))}</span>` : ""}</td></tr>`; }).join("")}
    </tbody></table></div>`;
  $("#tc-name", p).onchange = (e) => { TOOLS.fName = e.target.value; toolCalls(p); };
  $("#tc-out", p).onchange = (e) => { TOOLS.fOut = e.target.value; toolCalls(p); };
  $("#tc-per", p).onchange = (e) => { const keep = first; TOOLS.per = +e.target.value; TOOLS.page = Math.floor(keep / TOOLS.per); toolCalls(p); };
  $$("button[data-pg]", p).forEach((b) => (b.onclick = () => { TOOLS.page = { first: 0, prev: TOOLS.page - 1, next: TOOLS.page + 1, last: pages - 1 }[b.dataset.pg]; toolCalls(p); }));
  $$("th.sortable", p).forEach((th) => (th.onclick = () => { if (TOOLS.sort === th.dataset.k) TOOLS.desc = !TOOLS.desc; else { TOOLS.sort = th.dataset.k; TOOLS.desc = true; } toolCalls(p); }));
  $$("tbody tr", p).forEach((tr) => (tr.onclick = (ev) => {
    const i = +tr.dataset.i;
    if (ev.target.closest("td.q")) { TOOLS.open.has(i) ? TOOLS.open.delete(i) : TOOLS.open.add(i); ev.target.closest("td.q").classList.toggle("open"); return; }
    TOOLS.focus = i; TOOLS.pin = { tq: T.tq[i], t0: T.t0[i], t1: T.t1[i] };
    const pad = Math.max(2, (T.t1[i] - T.tq[i]) * 0.5);
    setView(T.tq[i] - pad, T.t1[i] + pad, true);
    $$("tbody tr", p).forEach((x) => x.classList.toggle("cur", x === tr));
  }));
  const cur = $("tbody tr.cur", p);
  if (cur && TOOLS.scrollToFocus) { TOOLS.scrollToFocus = false; cur.scrollIntoView({ block: "center" }); }
}

// one rollout, start to finish
function toolRollout(p) {
  const { T, A } = R.tl, Ro = R.rollouts, S = STATS;
  if (!Ro?.t0?.length) { p.innerHTML = `<p class="small">Rollouts were not recorded in this run.</p>`; return; }
  let k = Ro.id.indexOf(TOOLS.ro);
  if (k < 0) { let best = -1; for (let i = 0; i < Ro.t0.length; i++) if (Ro.t1[i] >= S.w0 && Ro.t0[i] <= S.w1 && (best < 0 || Ro.t1[i] - Ro.t0[i] > Ro.t1[best] - Ro.t0[best])) best = i; k = Math.max(0, best); TOOLS.ro = Ro.id[k]; }
  const pick = `<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:6px"><label class="small">Rollout <input id="ro-id" type="number" value="${Ro.id[k]}" style="width:90px"></label><button id="ro-prev">‹ previous</button><button id="ro-next">next ›</button>`;
  const go = (id) => { if (Ro.id.includes(id)) { TOOLS.ro = id; toolRollout(p); } };
  const wirePick = () => { $("#ro-id", p).onchange = (e2) => go(+e2.target.value); $("#ro-prev", p).onclick = () => go(Ro.id[Math.max(0, k - 1)]); $("#ro-next", p).onclick = () => go(Ro.id[Math.min(Ro.id.length - 1, k + 1)]); };
  if (R.sbx?.byRo?.has(Ro.id[k]) || (R.sbx?.lite && !R.sbx.ros)) {
    p.innerHTML = `${pick}<button id="ro-sbx">Open rollout ${Ro.id[k]} in Sandboxes</button></div><p class="small">Rollout ${Ro.id[k]} ran in a sandbox: its phases, model calls, commands and stacks are drawn on one axis in the drilldown's Sandboxes section.</p>`;
    wirePick(); $("#ro-sbx", p).onclick = () => sbxOpen(Ro.id[k]);
    return;
  }
  const a = Ro.t0[k], b = Ro.t1[k], gen = Ro.gen?.[k] || [], allCalls = (R.tl.byRo.get(Ro.id[k]) || []).slice().sort((x, y) => T.tq[x] - T.tq[y]);
  const calls = allCalls;
  // A rollout that runs several tasks at once (a team of agents): one lane per task, with its generation turns and its
  // calls on it. Otherwise one lane for generation and one per tool.
  const gsub = Ro.gen_sub?.[k] || [], subs = [...new Set(gsub)].sort((x, y) => x - y), multi = subs.length > 1;
  const subOf = (i) => T.sub?.[i] ?? -1, used = [...new Set(calls.map((i) => T.name[i]))];
  const lanes = multi
    ? [...subs.map((s) => [R.tl.taskLabel(Ro.id[k], s), cssv("--c-gen"), "s" + s]), ...(calls.some((i) => !subs.includes(subOf(i))) ? [["other calls", cssv("--c-other"), "s-1"]] : [])]
    : [["generate", cssv("--c-gen")], ...used.map((n) => [T.names[n], toolColor(n), n])];
  // task waits of this rollout (its own task's wait for the tasks it started is left out): on the task's lane, or on
  // a lane of their own when the rollout has one task
  const TW = R.tl.tw, tws = (R.tl.twByRo.get(Ro.id[k]) || []).filter((i) => TW.sub[i] >= 0);
  if (!multi && tws.length) lanes.push(["task waits", cssv("--c-other"), "tw"]);
  const twRow = (i) => { const r = lanes.findIndex((l) => l[2] === (multi ? "s" + TW.sub[i] : "tw")); return r < 0 ? lanes.length - 1 : r; };
  const twTip = (i) => `${SW(cssv("--c-other"))}<b>${multi ? esc(R.tl.taskLabel(Ro.id[k], TW.sub[i])) + ": " : ""}parked at ${esc(TW.sites[TW.site[i]])}</b><br>${fmtS(TW.t1[i] - TW.t0[i])} waiting for something that is not a call${TW.src[i] ? " (sampled once a second)" : ""}<br><span class="mono">${fmtS(TW.t0[i])} → ${fmtS(TW.t1[i])}</span>`;
  const genRow = (j) => (multi ? subs.indexOf(gsub[j / 2]) : 0);
  const callRow = (i) => { const r = lanes.findIndex((l) => l[2] === (multi ? "s" + subOf(i) : T.name[i])); return r < 0 ? lanes.length - 1 : r; };
  p.innerHTML = `${pick}<button id="ro-show">Show on the timeline</button>
    <span class="small">group ${Ro.g[k]} · ${fmtS(a)} → ${fmtS(b)} (${fmtS(b - a)}) · ${gen.length / 2} generation turn${gen.length === 2 ? "" : "s"} (${fmtS(Ro.gen_s[k])}${multi ? ` with a request in flight, ${subs.length} tasks` : ""}) · ${calls.length} tool calls (waited ${fmtS(Ro.wait_s[k])}, ran ${fmtS(Ro.run_s[k])})${tws.length ? ` · ${tws.length} task waits` : ""}</span></div>
    <canvas id="ro-gantt" style="width:100%"></canvas>
    <div class="legend" style="border:0;padding:4px 0"><span><i style="background:${cssv("--c-gen")}"></i>generating</span><span><i style="background:${hatchCss(cssv("--c-wait"))}"></i>hatched: call ${R.tl.waitWord}</span><span><i style="background:${cssv("--c-score")}"></i>solid: call running</span>${tws.length ? `<span><i style="background:${hatchCss(cssv("--c-other"))}"></i>task parked, waiting for something that is not a call</span>` : ""}${multi ? used.map((n) => `<span><i style="background:${toolColor(n)}"></i>${esc(T.names[n])}</span>`).join("") : ""}</div>
    <table class="ttab"><thead><tr><th>At</th><th>What</th><th>Waited</th><th>Took</th><th>Detail</th></tr></thead><tbody id="ro-list"></tbody></table><div id="ro-pg"></div>`;
  const c = $("#ro-gantt", p), RH = 24, [ctx, w] = setupCanvas(c, lanes.length * RH + 20), L = 170;
  const X = (t) => L + ((t - a) / Math.max(1e-9, b - a)) * (w - L - 6);
  ctx.font = `11.5px ${cssv("--font-mono")}`; ctx.textBaseline = "middle";
  lanes.forEach(([name], j) => { ctx.fillStyle = cssv("--soft"); ctx.fillRect(L, j * RH + 3, w - L - 6, RH - 6); ctx.fillStyle = cssv("--ink"); ctx.fillText(name.length > 24 ? name.slice(0, 23) + "…" : name, 2, j * RH + RH / 2); });
  const hits = [];
  for (let j = 0; j < gen.length; j += 2) { ctx.fillStyle = cssv("--c-gen"); const x = X(gen[j]), ww = Math.max(1, X(gen[j + 1]) - x), gr = genRow(j); ctx.fillRect(x, gr * RH + 4, ww, RH - 8); hits.push([x, gr, ww, `${SW(cssv("--c-gen"))}<b>${multi ? esc(R.tl.taskLabel(Ro.id[k], gsub[j / 2])) + ": " : ""}generation turn ${j / 2 + 1}</b><br>${fmtS(gen[j + 1] - gen[j])} waiting for vLLM<br><span class="mono">${fmtS(gen[j])} → ${fmtS(gen[j + 1])}</span>`]); }
  for (const i of tws) {
    const row = twRow(i), x = X(Math.max(a, TW.t0[i])), ww = Math.max(1, X(Math.min(b, TW.t1[i])) - x);
    ctx.fillStyle = hatch(ctx, cssv("--c-other")); ctx.fillRect(x, row * RH + 4, ww, RH - 8); hits.push([x, row, ww, twTip(i)]);
  }
  for (const i of calls) {
    const row = callRow(i), col = toolColor(T.name[i]), y = row * RH + (multi ? 8 : 4);
    if (T.t0[i] > T.tq[i]) { ctx.fillStyle = hatch(ctx, col); ctx.fillRect(X(T.tq[i]), y, Math.max(1, X(T.t0[i]) - X(T.tq[i])), RH - 8); }
    ctx.fillStyle = col; ctx.fillRect(X(T.t0[i]), y, Math.max(1.5, X(T.t1[i]) - X(T.t0[i])), RH - 8);
    hits.push([X(T.tq[i]), row, Math.max(2, X(T.t1[i]) - X(T.tq[i])), callTip(i)]);
  }
  ctx.fillStyle = cssv("--muted"); ctx.font = `10.5px ${cssv("--font-mono")}`; ctx.fillText(fmtS(a), L, lanes.length * RH + 10); const e = fmtS(b); ctx.fillText(e, w - ctx.measureText(e).width - 6, lanes.length * RH + 10);
  c.onmousemove = (ev) => { const bb = c.getBoundingClientRect(), x = ev.clientX - bb.left, row = Math.floor((ev.clientY - bb.top) / RH); const h = hits.find((q) => q[1] === row && x >= q[0] - 1 && x <= q[0] + q[2] + 1); h ? showTip(ev, h[3]) : hideTip(); };
  c.onmouseleave = hideTip;
  const ev = [];
  for (let j = 0; j < gen.length; j += 2) ev.push([gen[j], `<tr><td class="mono">${fmtS(gen[j])}</td><td>${SW(cssv("--c-gen"))}generation turn ${j / 2 + 1}${multi ? ` · ${esc(R.tl.taskLabel(Ro.id[k], gsub[j / 2]))}` : ""}</td><td>–</td><td class="mono">${fmtS(gen[j + 1] - gen[j])}</td><td></td></tr>`]);
  for (const i of allCalls) { const at = A(i); ev.push([T.tq[i], `<tr><td class="mono">${fmtS(T.tq[i])}</td><td>${SW(toolColor(T.name[i]))}${esc(T.names[T.name[i]])}${multi && subOf(i) >= 0 ? ` · ${esc(R.tl.taskLabel(Ro.id[k], subOf(i)))}` : ""}</td><td class="mono">${fmtS(T.t0[i] - T.tq[i])}</td><td class="mono">${fmtS(T.t1[i] - T.t0[i])}</td><td class="q mono" title="${esc(String(at.q ?? at.fp ?? ""))}">${at.db ? esc(String(at.db)) + " · " : ""}${esc(R.tl.outcome(i))}${at.rows != null ? ` · ${fmtI(at.rows)} rows` : ""}${at.fp ? " · " + esc(String(at.fp)) : ""}${otherAttrs(at) ? " · " + esc(otherAttrs(at)) : ""}</td></tr>`]); }
  for (const i of tws) ev.push([TW.t0[i], `<tr><td class="mono">${fmtS(TW.t0[i])}</td><td>${SW(cssv("--c-other"))}parked at ${esc(TW.sites[TW.site[i]])}${multi ? ` · ${esc(R.tl.taskLabel(Ro.id[k], TW.sub[i]))}` : ""}</td><td class="mono">${fmtS(TW.t1[i] - TW.t0[i])}</td><td>–</td><td class="q mono">${TW.src[i] ? "sampled" : "span"}${TW.attr[i] ? " · " + esc(otherAttrs(TW.attrs[TW.attr[i] - 1] || {})) : ""}</td></tr>`]);
  const [evRows, evBar] = pgRows("ro-list", ev.sort((x, y) => x[0] - y[0]), Ro.id[k]);
  $("#ro-list", p).innerHTML = evRows.map((x) => x[1]).join(""); $("#ro-pg", p).innerHTML = evBar;
  wirePick();
  $("#ro-show", p).onclick = () => { TOOLS.pin = { tq: a, t0: a, t1: b }; const pad = Math.max(2, (b - a) * 0.3); setView(a - pad, b + pad, true); };
}

// auto-finding: rollouts spend a notable share of their time waiting on tools
function toolFinding(S) {
  const O = toolsHead() && toolsData(), sh = O?.sh; if (!sh) return null;
  const v = sh.wait + sh.run; if (v <= 0.05) return null;
  const lim = toolsHead().limit ? ` The pool has ${fmtN(toolsHead().limit)} slots.` : "";
  const ww = toolsHead().limit ? "waiting for a tool slot" : "in tool calls that wait to start";
  const h = sh.wait >= sh.run ? `Rollouts spend ${pct(sh.wait)} of their time ${ww}` : `Rollouts spend ${pct(sh.run)} of their time running tools`;
  return [v, { h, p: `Of each rollout's wall time in this window, ${pct(sh.gen)} is generation, ${pct(sh.wait, 1)} is ${ww} and ${pct(sh.run, 1)} is tools running.${lim} A rollout that waits on a tool holds its place among the running rollouts without generating.`, go: { node: "rollout", tab: "tools" }, btn: "Show the tool calls" }];
}

// ---------------------------------------------------------------- failed HTTP attempts the rollout loop retried
// R.http_errors.rows: [t, error index, label index]. Drawn as red ticks on their own thin lane.
function drawHttpErrLane(ctx, X, r, v0, v1) {
  const H = R.http_errors; if (!H) return;
  ctx.fillStyle = cssv("--heat3");
  for (const [t] of H.rows) if (t >= v0 && t <= v1) ctx.fillRect(X(t) - 0.75, r.y + 2, 1.5, r.h - 4);
}
function httpErrLaneTip(card, t) {
  const H = R.http_errors; if (!H) return "";
  const dt = Math.max(1, (VIEW[1] - VIEW[0]) / 200), by = {};
  for (const [x, e, l] of H.rows) if (Math.abs(x - t) <= dt) { const k = `${H.errors[e]} on ${H.labels[l]}`; by[k] = (by[k] || 0) + 1; }
  const ks = Object.keys(by);
  if (!ks.length) return card(cssv("--soft"), "no failed request here", `Each red tick is one HTTP attempt to vLLM that failed and was retried by the rollout worker. ${fmtN(H.rows.length)} in this run.`);
  return card(cssv("--heat3"), `${ks.reduce((a, k) => a + by[k], 0)} failed attempts within ${fmtS(dt)}`, ks.map((k) => `${by[k]} × ${esc(k)}`).join("<br>") + "<br>The worker retried them. A burst of disconnects right after rollouts sat idle (a tool call, or new rollouts on hold) is the server closing idle keep-alive connections.");
}

// ---------------------------------------------------------------- slot view: who holds the pool, and who waits
// One row per pool slot. The capture records when each call ran, not which slot it had (the pools seen so far are
// semaphores, which have no slot ids), so calls are laid out greedily: each call takes the first row that is free
// when it starts. A call that takes every slot is drawn as one band over all rows.
function slotLayout() {
  const tl = R.tl; if (tl.sl) return tl.sl;
  const { T, A, n } = tl;
  // one group of rows per pool; without declared pools, one group as large as the most calls seen at once (max 48)
  const groups = tl.pools ? tl.pools.map((p) => ({ ...p, free: [], rows: [] })) : [{ name: null, size: tl.limit || 0, free: [], rows: [] }];
  const groupOf = (i) => (tl.pools ? groups.find((g) => g.name === A(i).pool) || groups[0] : groups[0]);
  // A call holds a slot only when it belongs to a pool: it names one, or the user declared a limit for the calls that
  // name none. Limits the capture found by itself apply to the calls that went through them, not to the others.
  const auto = new Set(T.limits_auto || []), declared = Object.keys(T.limits || {}).some((k) => !auto.has(k));
  const pooled = (i) => !!tl.limit && ((A(i).pool != null && A(i).pool in (T.limits || {})) || declared);
  const order = [];
  for (let i = 0; i < n; i++) if (pooled(i) && T.t1[i] > T.t0[i] && (A(i).slots ?? 1) !== 0 && !tl.dup(i)) order.push(i);
  order.sort((a, b) => T.t0[a] - T.t0[b]);
  const excl = [];
  for (const i of order) {
    const g = groupOf(i), max = g.size || 48;
    if (g.size && (A(i).slots ?? 1) >= g.size && g.size > 1) { excl.push(i); continue; }
    let r = -1;
    for (let k = 0; k < g.free.length; k++) if (g.free[k] <= T.t0[i] + 1e-6) { r = k; break; }
    if (r < 0) {
      if (g.free.length < max) { r = g.free.length; g.free.push(0); g.rows.push([]); }
      else { r = 0; for (let k = 1; k < g.free.length; k++) if (g.free[k] < g.free[r]) r = k; }   // clocks overlap by a hair: reuse the row that frees first
    }
    g.free[r] = T.t1[i]; g.rows[r].push(i);
  }
  const rows = [], labels = [];
  for (const g of groups) {
    while (g.rows.length < Math.max(g.size, 1)) g.rows.push([]);
    g.rows.forEach((row, k) => { rows.push(row); labels.push(g.name && tl.pools ? `${g.name} ${k + 1}` : `slot ${k + 1}`); });
  }
  // sorted times for counting calls waiting (per tool) and running at any instant
  const byName = T.names.map(() => ({ q: [], s: [] })), runS = [], runE = [];
  for (let i = 0; i < n; i++) {
    if (T.t0[i] > T.tq[i] && !tl.dup(i)) { byName[T.name[i]].q.push(T.tq[i]); byName[T.name[i]].s.push(T.t0[i]); }
    if (T.t1[i] > T.t0[i] && (A(i).slots ?? 1) !== 0 && !tl.dup(i)) { runS.push(T.t0[i]); runE.push(T.t1[i]); }
  }
  const num = (a, b) => a - b;
  for (const b of byName) { b.q.sort(num); b.s.sort(num); }
  runS.sort(num); runE.sort(num);
  return (tl.sl = { rows, labels, excl, byName, runS, runE, cap: tl.limit || rows.length });
}
const ub = (arr, x) => { let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] <= x) lo = m + 1; else hi = m; } return lo; };
function waitingAt(t) { const sl = slotLayout(); return sl.byName.map((b) => ub(b.q, t) - ub(b.s, t)); }
function runningAt(t) { const sl = slotLayout(); return ub(sl.runS, t) - ub(sl.runE, t); }
// what a call waited behind: an exclusive call, another rollout's result, or the calls that held the slots
function waitedBehind(i) {
  const { T, A } = R.tl, sl = slotLayout(), a = T.tq[i], b = T.t0[i];
  if ((A(i).slots ?? 1) === 0) return ["same"];
  let best = null, bo = 0;
  for (const e of sl.excl) { if (e === i) continue; const o = Math.min(b, T.t1[e]) - Math.max(a, T.tq[e]); if (o > bo) { bo = o; best = e; } }
  if (best != null && bo > 0.5 * (b - a)) {
    const ea = A(best);
    return ["excl", T.name[best], ea.db ? ea.db : null, T.t0[best] - T.tq[best], ea.slots, T.t1[best] - T.t0[best]];
  }
  let hold = null, ho = 0, cnt = 0;
  for (const row of sl.rows) for (let j = 0; j < row.length; j++) {
    const c = row[j]; if (T.t0[c] > b) break; if (T.t1[c] < a) continue;
    const o = Math.min(b, T.t1[c]) - Math.max(a, T.t0[c]); if (o <= 0) continue;
    cnt++; if (o > ho) { ho = o; hold = c; }
  }
  if (hold == null) return ["none"];
  const ha = A(hold);
  return ["hold", cnt, T.name[hold], ha.db ? ha.db : null, T.t1[hold] - T.t0[hold]];
}
// waitedBehind's answer in words (the bundle's overview carries the same answers: build/tools_overview.py)
function wbText(d, names) {
  const on = (db) => (db ? " on " + db : "");
  if (d[0] === "same") return "a result another rollout of the same task was computing";
  if (d[0] === "none") return "no running call recorded during the wait (thread pool or lock outside the recorded calls)";
  if (d[0] === "excl") return `${names[d[1]]}${on(d[2])}: it waited ${fmtS(d[3])} to collect all ${fmtI(d[4])} slots, then ran ${fmtS(d[5])} holding them`;
  return `${fmtI(d[1])} calls held the slots during the wait; the longest was ${names[d[2]]}${on(d[3])}, running ${fmtS(d[4])}`;
}

function slotView(host, pane) {
  const tl = R.tl, { T, A } = tl, sl = slotLayout(), S = STATS;
  if (!TOOLS.sv || TOOLS.svWin !== S.w0 + ":" + S.w1) { TOOLS.sv = [S.w0, S.w1]; TOOLS.svWin = S.w0 + ":" + S.w1; }
  const nrows = sl.rows.length, RH = nrows > 40 ? 9 : 16, AH = 110, GAP = 26, L = 62, H = AH + GAP + nrows * RH + 22;   // many slots: thinner rows
  host.innerHTML = `<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:4px 0 6px"><span class="seg"><button id="sv-out" title="Zoom out">−</button><button id="sv-in" title="Zoom in">+</button><button id="sv-reset" title="Back to the drilldown window">Reset</button></span><span class="small mono" id="sv-range"></span><span class="small">drag to zoom · wheel to zoom · double-click to reset · click a bar to open the call</span></div>
    <div style="position:relative"><canvas id="sv-c" style="width:100%;cursor:crosshair"></canvas><div id="sv-sel" style="position:absolute;top:0;height:${H - 20}px;background:color-mix(in srgb, var(--ink) 12%, transparent);border-left:1px solid var(--ink);border-right:1px solid var(--ink);pointer-events:none" hidden></div></div>
    <div class="legend" style="border:0;padding:4px 0">${T.names.map((nm, k) => `<span><i style="background:${toolColor(k)}"></i>${esc(nm)}</span>`).join("")}<span><i style="background:${hatchCss(cssv("--heat3"))}"></i>a call collecting every slot: it holds some and waits for the rest, nothing else can start</span><span><i style="background:transparent;border-top:2px solid var(--ink);height:0;margin-top:5px"></i>calls running</span></div>`;
  const c = $("#sv-c", host), sel = $("#sv-sel", host);
  let W = 0, hits = [];
  const X = (t) => L + ((t - TOOLS.sv[0]) / (TOOLS.sv[1] - TOOLS.sv[0])) * (W - L - 6);
  const Tm = (x) => TOOLS.sv[0] + ((x - L) / (W - L - 6)) * (TOOLS.sv[1] - TOOLS.sv[0]);
  const draw = () => {
    const [a, b] = TOOLS.sv; let ctx; [ctx, W] = setupCanvas(c, H);
    $("#sv-range", host).textContent = `showing ${fmtS(a)} → ${fmtS(b)} (${fmtS(b - a)})${a === S.w0 && b === S.w1 ? " · the drilldown window" : ""}`;
    ctx.font = `10.5px ${cssv("--font-mono")}`; ctx.textBaseline = "middle";
    // ---- calls waiting, stacked by tool, with the running count and the pool size
    const nb = Math.max(20, Math.floor((W - L - 6) / 3)), cols = [], run = [];
    let ymax = sl.cap;
    for (let k = 0; k <= nb; k++) { const t = a + ((b - a) * k) / nb, w = waitingAt(t); cols.push(w); run.push(runningAt(t)); ymax = Math.max(ymax, w.reduce((x, y) => x + y, 0)); }
    const Y = (v) => AH - 4 - (v / ymax) * (AH - 18);
    ctx.fillStyle = cssv("--soft"); ctx.fillRect(L, 0, W - L - 6, AH);
    const acc = new Array(nb + 1).fill(0);
    T.names.forEach((nm, j) => {
      if (!sl.byName[j].q.length) return;
      ctx.beginPath();
      for (let k = 0; k <= nb; k++) ctx.lineTo(L + ((W - L - 6) * k) / nb, Y(acc[k] + cols[k][j]));
      for (let k = nb; k >= 0; k--) ctx.lineTo(L + ((W - L - 6) * k) / nb, Y(acc[k]));
      ctx.closePath(); ctx.fillStyle = toolColor(j); ctx.globalAlpha = 0.85; ctx.fill(); ctx.globalAlpha = 1;
      for (let k = 0; k <= nb; k++) acc[k] += cols[k][j];
    });
    ctx.strokeStyle = cssv("--ink"); ctx.lineWidth = 1.5; ctx.beginPath();
    for (let k = 0; k <= nb; k++) { const x = L + ((W - L - 6) * k) / nb; k ? ctx.lineTo(x, Y(run[k])) : ctx.moveTo(x, Y(run[k])); }
    ctx.stroke(); ctx.lineWidth = 1;
    if (tl.limit) { ctx.setLineDash([4, 3]); ctx.globalAlpha = 0.6; ctx.beginPath(); ctx.moveTo(L, Y(tl.limit)); ctx.lineTo(W - 6, Y(tl.limit)); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1; }
    ctx.fillStyle = cssv("--muted");
    ctx.fillText(fmtI(ymax), 4, Y(ymax) + 4);   // the axis top; "calls" is in the title next to it
    if (tl.limit) { const lb = `${tl.limit} slots`; ctx.fillStyle = cssv("--ink"); ctx.fillText(lb, W - 10 - ctx.measureText(lb).width, Y(tl.limit) - 7); }
    else ctx.fillText("0", 4, Y(0) - 2);
    ctx.fillStyle = cssv("--ink"); ctx.fillText("calls waiting for a slot, by tool (area) · calls running (line)", L + 6, 9);
    // ---- slots
    const top = AH + GAP;
    ctx.fillStyle = cssv("--ink"); ctx.fillText(`${tl.pools ? tl.pools.map((q) => `${q.size} ${q.name} slots`).join(" + ") : tl.limit ? "the pool's " + tl.limit + " slots" : "calls running at once"}: what runs in each`, L + 6, top - 9);
    hits = [];
    for (let r = 0; r < nrows; r++) {
      const y = top + r * RH;
      ctx.fillStyle = cssv("--soft"); ctx.fillRect(L, y + 1, W - L - 6, RH - 2);
      ctx.fillStyle = cssv("--muted"); if (RH >= 12 || r % 4 === 0) ctx.fillText(sl.labels[r], 4, y + RH / 2);
      const row = sl.rows[r];
      let lo = 0, hi = row.length; while (lo < hi) { const m = (lo + hi) >> 1; if (T.t1[row[m]] < a) lo = m + 1; else hi = m; }
      for (let j = Math.max(0, lo - 2); j < row.length; j++) {
        const i = row[j]; if (T.t0[i] > b) break; if (T.t1[i] < a) continue;
        const x0 = Math.max(L, X(T.t0[i])), x1 = Math.min(W - 6, X(T.t1[i])), ww = Math.max(1, x1 - x0);
        ctx.fillStyle = toolColor(T.name[i]); ctx.globalAlpha = T.ok[i] ? 0.92 : 0.55; ctx.fillRect(x0, y + 1.5, ww, RH - 3); ctx.globalAlpha = 1;
        if (ww > 70 && RH >= 12) { const at = A(i), lbl = `${T.names[T.name[i]]}${at.db ? " · " + at.db : ""}`, mc = Math.floor((ww - 6) / 6.4); ctx.fillStyle = cssv("--panel"); ctx.fillText(lbl.length > mc ? lbl.slice(0, Math.max(0, mc - 1)) + "…" : lbl, x0 + 3, y + RH / 2 + 0.5); }
      }
    }
    // calls that take every slot. Collecting periods (several such calls can queue behind each other) are merged
    // and drawn as one light hatched overlay, so the calls still running under it stay visible; then each one's run.
    const col = [];
    for (const i of sl.excl) if (T.t0[i] > T.tq[i] && T.t0[i] >= a && T.tq[i] <= b) col.push([T.tq[i], T.t0[i]]);
    col.sort((u, v) => u[0] - v[0]);
    const merged = [];
    for (const iv of col) { const m = merged[merged.length - 1]; if (m && iv[0] <= m[1]) m[1] = Math.max(m[1], iv[1]); else merged.push([...iv]); }
    for (const [u, v] of merged) {
      const x0 = Math.max(L, X(u)), x1 = Math.min(W - 6, X(v));
      ctx.globalAlpha = 0.5; ctx.fillStyle = hatch(ctx, cssv("--heat3")); ctx.fillRect(x0, top, Math.max(1, x1 - x0), nrows * RH); ctx.globalAlpha = 1;
      ctx.strokeStyle = cssv("--heat3"); ctx.strokeRect(x0 + 0.5, top + 0.5, Math.max(1, x1 - x0 - 1), nrows * RH - 1);
    }
    for (const i of sl.excl) {
      if (T.t1[i] < a || T.tq[i] > b) continue;
      const xq = Math.max(L, X(T.tq[i])), x0 = Math.min(W - 6, Math.max(L, X(T.t0[i]))), x1 = Math.min(W - 6, X(T.t1[i]));
      ctx.fillStyle = toolColor(T.name[i]); ctx.fillRect(x0, top + 1, Math.max(1.5, x1 - x0), nrows * RH - 2);
      if (x1 - x0 > 150) { ctx.fillStyle = cssv("--ink"); ctx.fillText(`${T.names[T.name[i]]}${A(i).db ? " · " + A(i).db : ""}: holds all ${nrows} slots`, x0 + 4, top + (nrows * RH) / 2); }
      hits.push({ i, xq, x0, x1: Math.max(x1, x0 + 1.5) });
    }
    for (const [u, v] of merged) {
      const x0 = Math.max(L, X(u)), x1 = Math.min(W - 6, X(v)), txt = "a call is collecting every slot: nothing else can start";
      if (x1 - x0 > ctx.measureText(txt).width + 16) { ctx.fillStyle = cssv("--panel"); ctx.globalAlpha = 0.9; ctx.fillRect(x0 + 3, top + nrows * RH - 17, ctx.measureText(txt).width + 8, 14); ctx.globalAlpha = 1; ctx.fillStyle = cssv("--heat3"); ctx.fillText(txt, x0 + 7, top + nrows * RH - 10); }
    }
    // axis
    ctx.fillStyle = cssv("--muted"); const yb = top + nrows * RH + 11, e = fmtS(b);
    ctx.fillText(fmtS(a), L, yb); ctx.fillText(e, W - 6 - ctx.measureText(e).width, yb);
    const mid = fmtS((a + b) / 2); ctx.fillText(mid, (L + W - 6) / 2 - ctx.measureText(mid).width / 2, yb);
    const pin = TOOLS.svMark; if (pin != null && pin >= a && pin <= b) { ctx.strokeStyle = cssv("--ink"); ctx.setLineDash([2, 2]); ctx.beginPath(); ctx.moveTo(X(pin), 0); ctx.lineTo(X(pin), top + nrows * RH); ctx.stroke(); ctx.setLineDash([]); }
  };
  const at = (ev) => {
    const bb = c.getBoundingClientRect(), x = ev.clientX - bb.left, y = ev.clientY - bb.top, t = Tm(x), top = AH + GAP;
    if (x < L) return { x, y, t };
    if (y < AH) return { x, y, t, area: true };
    const r = Math.floor((y - top) / RH);
    if (r < 0 || r >= nrows) return { x, y, t };
    for (const h of hits) if (x >= h.x0 && x <= h.x1) return { x, y, t, call: h.i, excl: true };   // running with every slot
    const row = sl.rows[r]; let lo = 0, hi = row.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (T.t0[row[m]] <= t) lo = m + 1; else hi = m; }
    for (let j = lo - 1; j >= Math.max(0, lo - 3); j--) if (T.t1[row[j]] >= t - (TOOLS.sv[1] - TOOLS.sv[0]) / (W - L)) return { x, y, t, call: row[j] };
    for (const h of hits) if (x >= h.xq && x < h.x0) return { x, y, t, call: h.i, excl: true };              // collecting, nothing under the cursor
    return { x, y, t, row: r };
  };
  const setRange = (a, b) => { const lo = 0, hi = R.T; a = Math.max(lo, a); b = Math.min(hi, b); if (b - a < 0.05) return; TOOLS.sv = [a, b]; draw(); };
  let drag = null;
  c.onmousedown = (ev) => { const h = at(ev); if (h.x >= L) drag = { x: h.x, t: h.t, moved: false }; };
  c.onmousemove = (ev) => {
    const h = at(ev);
    if (drag) {
      if (Math.abs(h.x - drag.x) > 4) drag.moved = true;
      if (drag.moved) { sel.hidden = false; sel.style.left = Math.min(drag.x, h.x) + "px"; sel.style.width = Math.abs(h.x - drag.x) + "px"; hideTip(); return; }
    }
    if (h.call != null) return showTip(ev, callTip(h.call) + (h.excl ? `<br><b>It takes every slot.</b> Hatched: ${fmtS(T.t0[h.call] - T.tq[h.call])} collecting them, during which no other call can start. Solid: ${fmtS(T.t1[h.call] - T.t0[h.call])} running with all of them.` : ""));
    if (h.area) { const w = waitingAt(h.t), tot = w.reduce((x, y) => x + y, 0); return showTip(ev, `<span class="mono">${fmtS(h.t)}</span><br><b>${fmtI(tot)} calls waiting</b>, ${fmtI(runningAt(h.t))} running${tl.limit ? ` (pool of ${tl.limit})` : ""}` + w.map((v, j) => (v ? `<br>${SW(toolColor(j))}${esc(T.names[j])}: <b>${fmtI(v)}</b> waiting` : "")).join("")); }
    if (h.row != null) return showTip(ev, `<span class="mono">${esc(sl.labels[h.row])} · ${fmtS(h.t)}</span><br>free at this moment`);
    hideTip();
  };
  c.onmouseleave = () => { hideTip(); };
  addEventListener("mouseup", function up(ev) {
    if (!c.isConnected) return removeEventListener("mouseup", up);
    if (!drag) return;
    const d = drag; drag = null; sel.hidden = true;
    const h = at(ev);
    if (d.moved) return setRange(Math.min(d.t, h.t), Math.max(d.t, h.t));
    if (ev.target === c && h.call != null) { TOOLS.sub = "calls"; TOOLS.jump = h.call; TOOLS.scrollToFocus = true; paneTools(pane); }
  });
  c.ondblclick = () => setRange(S.w0, S.w1);
  c.onwheel = (ev) => { ev.preventDefault(); const h = at(ev), f = ev.deltaY < 0 ? 0.7 : 1 / 0.7, [a, b] = TOOLS.sv; setRange(h.t - (h.t - a) * f, h.t + (b - h.t) * f); };
  const zoom = (f) => { const [a, b] = TOOLS.sv, m = (a + b) / 2, hw = ((b - a) / 2) * f; setRange(m - hw, m + hw); };
  $("#sv-in", host).onclick = () => zoom(0.5); $("#sv-out", host).onclick = () => zoom(2); $("#sv-reset", host).onclick = () => { TOOLS.svMark = null; setRange(S.w0, S.w1); };
  draw();
  return { draw, setRange };
}
// the 15 longest waits in the window (toolsOverviewData), with what each waited behind
function longestWaits(host, view, O) {
  const top = O.waits, names = toolsHead().names;
  if (!top.length) { host.innerHTML = `<p class="small">No call waited in this window.</p>`; return; }
  const wbCol = top.some((w) => w[5]);
  host.innerHTML = `<table class="ttab"><thead><tr><th>Asked at</th><th>Call</th><th>Waited</th><th>Ran</th>${wbCol ? "<th>Waited behind</th>" : ""}<th></th></tr></thead><tbody>${top.map(([tq, t0, t1, nm, db, wb], k) => {
    return `<tr><td class="mono">${fmtS(tq)}</td><td>${SW(toolColor(nm))}${esc(names[nm])}${db ? ` <span class="small">on ${esc(String(db))}</span>` : ""}</td><td class="mono"><b class="r">${fmtS(t0 - tq)}</b></td><td class="mono">${fmtS(t1 - t0)}</td>${wbCol ? `<td>${wb ? esc(wbText(wb, names)) : ""}</td>` : ""}<td><button data-i="${k}">Show</button></td></tr>`;
  }).join("")}</tbody></table>`;
  $$("button[data-i]", host).forEach((b) => (b.onclick = () => {
    const [tq, t0, t1] = top[+b.dataset.i], pad = Math.max(3, (t1 - tq) * 0.25);
    if (!view) { TOOLS.pin = { tq, t0, t1 }; setView(tq - pad, t1 + pad, true); return; }   // no slot view (no limit, or the calls not read): show it on the timeline
    TOOLS.svMark = tq; view.setRange(tq - pad, t1 + pad);
    $("#sv-c").scrollIntoView({ block: "center", behavior: "smooth" });
  }));
}
