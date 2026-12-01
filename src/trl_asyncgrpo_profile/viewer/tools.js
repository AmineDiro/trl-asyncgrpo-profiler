// ---------------------------------------------------------------- tool calls: lane, drilldown tab, finding
// R.tools: column arrays (tq = asked for, t0 = started running, t1 = done, name index, ok, ro = rollout id, g = group,
// turn, attr index) + names, attrs, limits. R.rollouts: one row per rollout with its generation turns.
const TOOLCOL = ["--c-score", "--c-fwd", "--c-bwd", "--c-opt", "--c-xfer", "--c-collate", "--c-pause", "--c-gen"];
const fmtI = (v) => (v == null ? "–" : Math.abs(v) >= 10000 ? fmtN(v) : String(Math.round(v)));
const toolColor = (i) => cssv(TOOLCOL[i % TOOLCOL.length]);
const TOOLS = { sub: "overview", sort: "run", desc: true, fName: "", fOut: "", ro: null, cpuAll: false, cpuKey: null, open: new Set() };

function prepTools() {
  const T = R.tools;
  if (!T || !T.tq?.length) { R.tl = null; return; }
  const n = T.tq.length, A = (i) => (T.attr[i] ? T.attrs[T.attr[i] - 1] || {} : {});
  R.tl = { n, T, A, limit: Math.max(0, ...Object.values(T.limits || {})) || null, byRo: new Map() };
  for (let i = 0; i < n; i++) { const r = T.ro[i]; if (r >= 0) { if (!R.tl.byRo.has(r)) R.tl.byRo.set(r, []); R.tl.byRo.get(r).push(i); } }
  const S = R.series.tools || {};
  R.tl.maxWait = Math.max(1, ...(S.waiting || []).map((v) => v || 0));
  R.tl.cap = R.tl.limit || Math.max(1, ...(S.slots_held || []).map((v) => v || 0));
  R.tl.outcome = (i) => A(i).outcome || (T.ok[i] ? "ok" : "error");
}
// calls that overlap the window, as indices
function toolsIn(w0, w1) { const { T, n } = R.tl, out = []; for (let i = 0; i < n; i++) if (T.t1[i] >= w0 && T.tq[i] <= w1) out.push(i); return out; }
// where rollout wall time went in the window: generate, waiting for a tool slot, running tools, other
function toolShare(w0, w1) {
  const Ro = R.rollouts; if (!Ro?.t0?.length) return null;
  let wall = 0, gen = 0, wait = 0, run = 0, n = 0;
  for (let i = 0; i < Ro.t0.length; i++) {
    if (Ro.t1[i] < w0 || Ro.t0[i] > w1) continue;
    n++; wall += Ro.t1[i] - Ro.t0[i]; gen += Ro.gen_s[i]; wait += Ro.wait_s[i]; run += Ro.run_s[i];
  }
  if (!wall) return null;
  return { n, wall, gen: gen / wall, wait: wait / wall, run: run / wall, other: Math.max(0, wall - gen - wait - run) / wall };
}

// ---------------------------------------------------------------- timeline lane
// Upper strip: calls waiting for a slot (darker = more). Lower area: pool slots in use against the pool size.
function drawToolsLane(ctx, X, r, v0, v1, clipL, w) {
  const S = R.series.tools, tl = R.tl; if (!S || !tl) return;
  const stripH = 14, top = r.y + 14 + stripH + 3, hh = r.y + r.h - 4 - top, base = top + hh;
  const [i0, i1] = idxRange(v0, v1), a = Math.max(0, i0 - 1), b = Math.min(R.st.length, i1 + 1);
  for (let k = a; k < b - 1; k++) {
    const v = S.waiting[k]; if (!v) continue;
    ctx.fillStyle = cssv("--c-wait"); ctx.globalAlpha = 0.2 + 0.8 * Math.min(1, v / tl.maxWait);
    ctx.fillRect(X(R.st[k]), r.y + 14, Math.max(0.8, X(R.st[k + 1]) - X(R.st[k])), stripH);
  }
  ctx.globalAlpha = 1;
  let open = false;
  ctx.beginPath();
  for (let k = a; k < b; k++) {
    const v = S.slots_held[k];
    if (v == null) { if (open) { ctx.lineTo(X(R.st[k - 1]), base); open = false; } continue; }
    if (!open) { ctx.moveTo(X(R.st[k]), base); open = true; }
    ctx.lineTo(X(R.st[k]), base - clamp(v / tl.cap, 0, 1) * hh);
    if (k === b - 1) ctx.lineTo(X(R.st[k]), base);
  }
  ctx.fillStyle = cssv("--c-score"); ctx.globalAlpha = 0.85; ctx.fill(); ctx.globalAlpha = 1;
  ctx.strokeStyle = cssv("--ink"); ctx.globalAlpha = 0.55; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(clipL, top + 0.5); ctx.lineTo(w - 8, top + 0.5); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
  ctx.fillStyle = cssv("--muted"); ctx.font = `11px ${cssv("--font-mono")}`;
  ctx.fillText(`${tl.limit ? fmtN(tl.limit) + " tool slots" : "tool calls running"} · strip above: calls waiting (up to ${fmtN(tl.maxWait)})`, clipL + 4, r.y + 10);
  const p = TOOLS.pin;
  if (p && p.t1 >= v0 && p.tq <= v1) { ctx.strokeStyle = cssv("--ink"); ctx.lineWidth = 1.5; ctx.strokeRect(X(p.tq), r.y + 13, Math.max(2, X(p.t1) - X(p.tq)), r.h - 15); ctx.lineWidth = 1; }
}
function toolsLaneTip(card, t, k) {
  const S = R.series.tools, tl = R.tl; if (!S || !tl) return "";
  const run = Math.round(S.running[k] ?? NaN), wait = Math.round(S.waiting[k] ?? 0), held = Math.round(S.slots_held[k] ?? 0);
  if (Number.isNaN(run)) return card(cssv("--soft"), "no tool call recorded here", "");
  const excl = held > run ? ` One of them holds ${fmtN(held - run + 1)} slots by itself (an exclusive retry), which keeps the others out.` : "";
  if (wait > 0) return card(cssv("--c-wait"), `${fmtN(wait)} tool calls waiting, ${fmtN(run)} running`, `${tl.limit ? `${fmtN(held)} of ${fmtN(tl.limit)} slots are in use.` : ""}${excl} Waiting calls keep their rollouts from continuing. Red strip = calls waiting; green area = slots in use.`);
  return card(cssv("--c-score"), `${fmtN(run)} tool calls running, none waiting`, tl.limit ? `${fmtN(held)} of ${fmtN(tl.limit)} slots in use.${excl}` : "");
}

// ---------------------------------------------------------------- drilldown tab
function paneTools(p) {
  const tl = R.tl;
  if (!tl) { p.innerHTML = `<p class="small">Tool calls were not captured in this run. Wrap tool code in <code>tool_span()</code>, or use TRL's stock tool calling, to record them.</p>`; return; }
  const subs = [["overview", "Overview"], ["flame", "Tool time flame"], ["cpu", "CPU stacks in tool code"], ["calls", "Calls"], ["rollout", "One rollout"]];
  p.innerHTML = `<div class="seg" id="tool-sub" style="margin:10px 0">${subs.map(([k, l]) => `<button data-k="${k}" aria-pressed="${k === TOOLS.sub}">${l}</button>`).join("")}</div><div id="tool-pane"></div>`;
  $$("#tool-sub button", p).forEach((b) => (b.onclick = () => { TOOLS.sub = b.dataset.k; paneTools(p); }));
  const q = $("#tool-pane", p);
  ({ overview: toolOverview, flame: toolFlame, cpu: toolCpu, calls: toolCalls, rollout: toolRollout })[TOOLS.sub](q);
}
const quant = (v, q) => { if (!v.length) return null; const s = [...v].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };
const hatchCss = (c) => `repeating-linear-gradient(135deg, ${c} 0 2px, color-mix(in srgb, ${c} 25%, transparent) 2px 6px)`;

function toolOverview(p) {
  const { T, A } = R.tl, S = STATS, idx = toolsIn(S.w0, S.w1), sh = toolShare(S.w0, S.w1);
  const by = T.names.map(() => ({ wait: [], run: [], fail: 0 }));
  for (const i of idx) { const b = by[T.name[i]]; b.wait.push(T.t0[i] - T.tq[i]); b.run.push(T.t1[i] - T.t0[i]); if (!T.ok[i]) b.fail++; }
  const sum = (v) => v.reduce((a, b) => a + b, 0);
  const maxTot = Math.max(1e-9, ...by.map((b) => sum(b.wait) + sum(b.run)));
  let h = "";
  if (sh) {
    const seg = [["generating (waiting for vLLM)", sh.gen, stageColor("generating"), false], ["waiting for a tool slot", sh.wait, cssv("--c-wait"), true], ["running tools", sh.run, cssv("--c-score"), false], ["other (prompting, parsing, queueing)", sh.other, cssv("--c-other"), false]];
    h += `<h4 class="th">Where rollout time goes <span class="small">${fmtN(sh.n)} rollouts in the window, ${fmtS(sh.wall / sh.n)} each on average</span></h4>
      <div class="tbar">${seg.map(([l, v, c, hat]) => (v > 0.002 ? `<i style="flex:${v};background:${hat ? hatchCss(c) : c}" data-tip="${esc(l)}: ${pct(v, 1)} of rollout wall time"></i>` : "")).join("")}</div>
      <div class="legend" style="border:0;padding:4px 0 0">${seg.map(([l, v, c, hat]) => `<span><i style="background:${hat ? hatchCss(c) : c}"></i>${l} <b>${pct(v, 1)}</b></span>`).join("")}</div>`;
  }
  h += `<h4 class="th">By tool <span class="small">${fmtN(idx.length)} calls in the window. Hatched = waiting for a slot, solid = running.</span></h4><table class="ttab"><thead><tr><th>Tool</th><th>Calls</th><th>Failed</th><th>Wait p50</th><th>Wait p90</th><th>Wait max</th><th>Run p50</th><th>Run p90</th><th>Run max</th><th style="width:30%">Total time</th></tr></thead><tbody>`;
  T.names.forEach((nm, k) => {
    const b = by[k]; if (!b.run.length) return;
    const w = sum(b.wait), r = sum(b.run), c = toolColor(k);
    h += `<tr><td>${SW(c)}${esc(nm)}</td><td>${fmtN(b.run.length)}</td><td>${b.fail ? `<b class="r">${fmtN(b.fail)}</b>` : "0"}</td><td>${fmtS(quant(b.wait, 0.5))}</td><td>${fmtS(quant(b.wait, 0.9))}</td><td>${fmtS(Math.max(...b.wait))}</td><td>${fmtS(quant(b.run, 0.5))}</td><td>${fmtS(quant(b.run, 0.9))}</td><td>${fmtS(Math.max(...b.run))}</td>
      <td><div class="tbar s" style="width:${Math.max(2, (100 * (w + r)) / maxTot)}%"><i style="flex:${w};background:${hatchCss(c)}" data-tip="waiting ${fmtS(w)} in total"></i><i style="flex:${r};background:${c}" data-tip="running ${fmtS(r)} in total"></i></div><span class="small mono">${fmtS(w)} waiting · ${fmtS(r)} running</span></td></tr>`;
  });
  h += `</tbody></table><h4 class="th">Calls over time <span class="small">one row per call, sorted by when it was asked for. Hatched = waiting, solid = running. Hover for the call, click to open it in the table.</span></h4><canvas id="tool-gantt" style="width:100%"></canvas>
    <h4 class="th">Slowest rollouts in the window <span class="small">click one to read it turn by turn</span></h4><div id="tool-slow"></div>`;
  p.innerHTML = h;
  tipify(p);
  // gantt
  const c = $("#tool-gantt", p), MAXR = 300;
  const rows = idx.length > MAXR ? idx.filter((_, j) => j % Math.ceil(idx.length / MAXR) === 0) : idx;
  const rh = Math.max(1, Math.min(7, 300 / Math.max(1, rows.length)));
  const [ctx, w] = setupCanvas(c, Math.max(60, rows.length * rh + 18));
  const X = (t) => ((t - S.w0) / (S.w1 - S.w0)) * w;
  rows.forEach((i, j) => {
    const col = toolColor(T.name[i]), y = 2 + j * rh;
    if (T.t0[i] > T.tq[i]) { ctx.fillStyle = hatch(ctx, col); ctx.fillRect(X(T.tq[i]), y, Math.max(0.5, X(T.t0[i]) - X(T.tq[i])), Math.max(0.6, rh - 0.4)); }
    ctx.fillStyle = col; ctx.globalAlpha = T.ok[i] ? 0.9 : 0.5; ctx.fillRect(X(T.t0[i]), y, Math.max(0.8, X(T.t1[i]) - X(T.t0[i])), Math.max(0.6, rh - 0.4)); ctx.globalAlpha = 1;
  });
  ctx.fillStyle = cssv("--muted"); ctx.font = `10.5px ${cssv("--font-mono")}`; ctx.fillText(fmtS(S.w0), 2, rows.length * rh + 14); const e = fmtS(S.w1); ctx.fillText(e, w - ctx.measureText(e).width - 2, rows.length * rh + 14);
  if (rows.length < idx.length) ctx.fillText(`showing ${rows.length} of ${fmtN(idx.length)} calls`, w / 2 - 70, rows.length * rh + 14);
  const at = (ev) => rows[Math.floor((ev.clientY - c.getBoundingClientRect().top - 2) / rh)];
  c.onmousemove = (ev) => { const i = at(ev); if (i == null) return hideTip(); showTip(ev, callTip(i)); };
  c.onmouseleave = hideTip;
  c.onclick = (ev) => { const i = at(ev); if (i == null) return; TOOLS.sub = "calls"; TOOLS.focus = i; paneTools(p.parentElement); };
  // slowest rollouts
  const Ro = R.rollouts, cand = [];
  if (Ro?.t0) for (let i = 0; i < Ro.t0.length; i++) if (Ro.t1[i] >= S.w0 && Ro.t0[i] <= S.w1) cand.push(i);
  cand.sort((a, b) => Ro.t1[b] - Ro.t0[b] - (Ro.t1[a] - Ro.t0[a]));
  const top = cand.slice(0, 12), mx = Math.max(1e-9, ...top.map((i) => Ro.t1[i] - Ro.t0[i]));
  $("#tool-slow", p).innerHTML = top.length ? top.map((i) => {
    const wall = Ro.t1[i] - Ro.t0[i], sp = Ro.split[i] || {}, segs = [[`generating ${fmtS(Ro.gen_s[i])}`, Ro.gen_s[i], stageColor("generating"), false]];
    for (const k in sp) { segs.push([`${T.names[k]}: waiting ${fmtS(sp[k][0])}`, sp[k][0], toolColor(+k), true]); segs.push([`${T.names[k]}: running ${fmtS(sp[k][1])}`, sp[k][1], toolColor(+k), false]); }
    const used = segs.reduce((a, s) => a + s[1], 0); segs.push([`other ${fmtS(Math.max(0, wall - used))}`, Math.max(0, wall - used), cssv("--c-other"), false]);
    return `<div class="trow" data-ro="${Ro.id[i]}"><span class="mono small">rollout ${Ro.id[i]} · group ${Ro.g[i]} · ${fmtS(wall)}</span><div class="tbar s" style="width:${(100 * wall) / mx}%">${segs.map(([l, v, c, hat]) => (v > 0 ? `<i style="flex:${v};background:${hat ? hatchCss(c) : c}" data-tip="${esc(l)}"></i>` : "")).join("")}</div></div>`;
  }).join("") : `<p class="small">No rollout record in this window.</p>`;
  tipify($("#tool-slow", p));
  $$("#tool-slow .trow", p).forEach((d) => (d.onclick = () => { TOOLS.ro = +d.dataset.ro; TOOLS.sub = "rollout"; paneTools(p.parentElement); }));
}
function tipify(root) { $$("[data-tip]", root).forEach((e) => { e.onmousemove = (ev) => showTip(ev, e.dataset.tip); e.onmouseleave = hideTip; }); }
function callTip(i) {
  const { T, A } = R.tl, a = A(i), wait = T.t0[i] - T.tq[i], run = T.t1[i] - T.t0[i];
  return `${SW(toolColor(T.name[i]))}<b>${esc(T.names[T.name[i]])}</b>${a.db ? ` on <b>${esc(String(a.db))}</b>` : ""}<br>waited <b>${fmtS(wait)}</b> for a slot, ran <b>${fmtS(run)}</b>, ${esc(R.tl.outcome(i))}${a.slots > 1 ? ` · held ${a.slots} slots` : ""}<br><span class="mono">asked at ${fmtS(T.tq[i])}${T.ro[i] >= 0 ? ` · rollout ${T.ro[i]}` : ""}${T.turn[i] >= 0 ? ` · after turn ${T.turn[i]}` : ""}${a.rows != null ? ` · ${fmtI(a.rows)} rows` : ""}</span>${a.fp ? `<br><span class="muted mono">${esc(String(a.fp).slice(0, 140))}</span>` : ""}`;
}

// tool wall-time flame: tool -> phase -> db -> query shape. Width = seconds summed over calls.
function toolFlame(p) {
  const { T, A } = R.tl, S = STATS, idx = toolsIn(S.w0, S.w1);
  const mk = (name, extra = {}) => ({ name, v: 0, n: 0, mx: 0, ch: new Map(), ...extra });
  const root = mk("tool calls");
  const add = (path, v) => { let cur = root; cur.v += v; cur.n++; for (const [name, extra] of path) { if (!cur.ch.has(name)) cur.ch.set(name, mk(name, extra)); cur = cur.ch.get(name); cur.v += v; cur.n++; cur.mx = Math.max(cur.mx, v); } };
  for (const i of idx) {
    const a = A(i), k = T.name[i], wait = T.t0[i] - T.tq[i], run = T.t1[i] - T.t0[i];
    const tail = [];
    if (a.db != null) tail.push([String(a.db), { k }]);
    tail.push([a.fp ? String(a.fp) : R.tl.outcome(i), { k }]);
    if (wait > 0) add([[T.names[k], { k }], ["waiting for a slot", { k, wait: true }], ...tail.map(([n, e]) => [n, { ...e, wait: true }])], wait);
    if (run > 0) add([[T.names[k], { k }], ["running", { k }], ...tail], run);
  }
  const fin = (n) => { n.ch = [...n.ch.values()].sort((a, b) => b.v - a.v); n.ch.forEach(fin); return n; };
  fin(root);
  p.innerHTML = `<div class="small">Wall seconds of every tool call in the window, summed: tool → waiting or running → database → query shape (literals removed). ${fmtN(idx.length)} calls, ${fmtS(root.v)} in total. Hatched = waiting for a slot. Click to zoom, click the top bar to zoom out.</div><div class="crumbs"></div><canvas class="flame"></canvas>`;
  if (!root.v) { p.innerHTML += `<p class="small">No tool call in this window.</p>`; return; }
  new Flame($("canvas", p), root, {
    color: (n) => (n === root ? cssv("--c-other") : toolColor(n.k ?? 0)), hatch: (n) => n.wait, fmt: (v) => fmtS(v),
    kind: (n) => (n === root ? "" : n.wait ? "time before the call got a slot" : "time the call was running"),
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
  p.innerHTML = `<div class="seg" style="margin:0 8px 8px 0">${keys.map((k) => `<button data-key="${k}" aria-pressed="${k === TOOLS.cpuKey}">${/native/.test(k) ? "with native frames" : "Python frames"}</button>`).join("")}</div>
    <div class="seg" style="margin:0 0 8px"><button data-all="0" aria-pressed="${!TOOLS.cpuAll}">Tool code only</button><button data-all="1" aria-pressed="${TOOLS.cpuAll}">Whole process</button></div>
    <div class="small">py-spy on the rollout worker and its threads, ${fmtN(total)} samples at ${F.rate_hz} Hz over ${fmtS(F.window[1] - F.window[0])} (t = ${fmtS(F.window[0])} → ${fmtS(F.window[1])}). ${TOOLS.cpuAll ? "Every stack of the process." : `<b>${pct(kept / Math.max(1, total), 1)}</b> of the samples pass through tool code (${fmtN(kept)}); each stack starts at its first tool frame.`} Hatched red frames are blocking calls (locks, waits, sleeps).</div>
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

// sortable table of individual calls
function toolCalls(p) {
  const { T, A } = R.tl, S = STATS;
  let idx = toolsIn(S.w0, S.w1);
  const outcomes = [...new Set(idx.map((i) => R.tl.outcome(i)))].sort();
  if (TOOLS.fName !== "") idx = idx.filter((i) => T.name[i] === +TOOLS.fName);
  if (TOOLS.fOut) idx = idx.filter((i) => R.tl.outcome(i) === TOOLS.fOut);
  const key = { start: (i) => T.tq[i], wait: (i) => T.t0[i] - T.tq[i], run: (i) => T.t1[i] - T.t0[i], tool: (i) => T.name[i], db: (i) => String(A(i).db ?? ""), out: (i) => R.tl.outcome(i), ro: (i) => T.ro[i], turn: (i) => T.turn[i], rows: (i) => A(i).rows ?? -1 }[TOOLS.sort];
  idx.sort((a, b) => { const x = key(a), y = key(b); return (x < y ? -1 : x > y ? 1 : 0) * (TOOLS.desc ? -1 : 1); });
  const MAX = 200, shown = idx.slice(0, MAX);
  if (TOOLS.focus != null && !shown.includes(TOOLS.focus)) shown.unshift(TOOLS.focus);
  const cols = [["start", "Asked at"], ["tool", "Tool"], ["db", "Database"], ["wait", "Waited"], ["run", "Ran"], ["out", "Outcome"], ["ro", "Rollout / group"], ["turn", "Turn"], ["rows", "Rows"]];
  p.innerHTML = `<div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:8px">
      <label class="small">Tool <select id="tc-name"><option value="">all</option>${T.names.map((n, k) => `<option value="${k}" ${String(k) === TOOLS.fName ? "selected" : ""}>${esc(n)}</option>`).join("")}</select></label>
      <label class="small">Outcome <select id="tc-out"><option value="">all</option>${outcomes.map((o) => `<option ${o === TOOLS.fOut ? "selected" : ""}>${esc(o)}</option>`).join("")}</select></label>
      <span class="small">${fmtN(idx.length)} calls in the window${idx.length > MAX ? `, first ${MAX} by the current sort shown` : ""}. Click a column to sort, a row to show the call on the timeline, the query to expand it.</span></div>
    <div style="overflow-x:auto"><table class="ttab calls"><thead><tr>${cols.map(([k, l]) => `<th data-k="${k}" class="sortable">${l}${TOOLS.sort === k ? (TOOLS.desc ? " ↓" : " ↑") : ""}</th>`).join("")}<th>Query</th></tr></thead><tbody>
    ${shown.map((i) => { const a = A(i), o = R.tl.outcome(i), q = a.q ?? a.fp ?? ""; return `<tr data-i="${i}" class="${i === TOOLS.focus ? "cur" : ""}"><td class="mono">${fmtS(T.tq[i])}</td><td>${SW(toolColor(T.name[i]))}${esc(T.names[T.name[i]])}</td><td>${esc(String(a.db ?? "–"))}</td><td class="mono">${fmtS(T.t0[i] - T.tq[i])}</td><td class="mono">${fmtS(T.t1[i] - T.t0[i])}</td><td>${o === "ok" ? "ok" : `<b class="r">${esc(o)}</b>`}</td><td class="mono">${T.ro[i] >= 0 ? T.ro[i] : "–"} / ${T.g[i] >= 0 ? T.g[i] : "–"}</td><td class="mono">${T.turn[i] >= 0 ? T.turn[i] : "–"}</td><td class="mono">${a.rows != null ? fmtI(a.rows) : "–"}</td><td class="q mono${TOOLS.open.has(i) ? " open" : ""}" title="${esc(String(q))}">${esc(String(q))}${a.error ? `<br><span class="r">${esc(String(a.error))}</span>` : ""}</td></tr>`; }).join("")}
    </tbody></table></div>`;
  $("#tc-name", p).onchange = (e) => { TOOLS.fName = e.target.value; toolCalls(p); };
  $("#tc-out", p).onchange = (e) => { TOOLS.fOut = e.target.value; toolCalls(p); };
  $$("th.sortable", p).forEach((th) => (th.onclick = () => { if (TOOLS.sort === th.dataset.k) TOOLS.desc = !TOOLS.desc; else { TOOLS.sort = th.dataset.k; TOOLS.desc = true; } toolCalls(p); }));
  $$("tbody tr", p).forEach((tr) => (tr.onclick = (ev) => {
    const i = +tr.dataset.i;
    if (ev.target.closest("td.q")) { TOOLS.open.has(i) ? TOOLS.open.delete(i) : TOOLS.open.add(i); ev.target.closest("td.q").classList.toggle("open"); return; }
    TOOLS.focus = i; TOOLS.pin = { tq: T.tq[i], t0: T.t0[i], t1: T.t1[i] };
    const pad = Math.max(2, (T.t1[i] - T.tq[i]) * 0.5);
    setView(T.tq[i] - pad, T.t1[i] + pad, true);
    $$("tbody tr", p).forEach((x) => x.classList.toggle("cur", x === tr));
  }));
}

// one rollout, start to finish
function toolRollout(p) {
  const { T, A } = R.tl, Ro = R.rollouts, S = STATS;
  if (!Ro?.t0?.length) { p.innerHTML = `<p class="small">Rollouts were not recorded in this run.</p>`; return; }
  let k = Ro.id.indexOf(TOOLS.ro);
  if (k < 0) { let best = -1; for (let i = 0; i < Ro.t0.length; i++) if (Ro.t1[i] >= S.w0 && Ro.t0[i] <= S.w1 && (best < 0 || Ro.t1[i] - Ro.t0[i] > Ro.t1[best] - Ro.t0[best])) best = i; k = Math.max(0, best); TOOLS.ro = Ro.id[k]; }
  const a = Ro.t0[k], b = Ro.t1[k], gen = Ro.gen?.[k] || [], calls = (R.tl.byRo.get(Ro.id[k]) || []).slice().sort((x, y) => T.tq[x] - T.tq[y]);
  const lanes = [["generate", cssv("--c-gen")], ...[...new Set(calls.map((i) => T.name[i]))].map((n) => [T.names[n], toolColor(n), n])];
  p.innerHTML = `<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:6px"><label class="small">Rollout <input id="ro-id" type="number" value="${Ro.id[k]}" style="width:90px"></label><button id="ro-prev">‹ previous</button><button id="ro-next">next ›</button><button id="ro-show">Show on the timeline</button>
    <span class="small">group ${Ro.g[k]} · ${fmtS(a)} → ${fmtS(b)} (${fmtS(b - a)}) · ${gen.length / 2} generation turn${gen.length === 2 ? "" : "s"} (${fmtS(Ro.gen_s[k])}) · ${calls.length} tool calls (waited ${fmtS(Ro.wait_s[k])}, ran ${fmtS(Ro.run_s[k])})</span></div>
    <canvas id="ro-gantt" style="width:100%"></canvas>
    <div class="legend" style="border:0;padding:4px 0"><span><i style="background:${cssv("--c-gen")}"></i>generating</span><span><i style="background:${hatchCss(cssv("--c-wait"))}"></i>hatched: waiting for a slot</span><span><i style="background:${cssv("--c-score")}"></i>solid: tool running</span></div>
    <table class="ttab"><thead><tr><th>At</th><th>What</th><th>Waited</th><th>Took</th><th>Detail</th></tr></thead><tbody id="ro-list"></tbody></table>`;
  const c = $("#ro-gantt", p), RH = 24, [ctx, w] = setupCanvas(c, lanes.length * RH + 20), L = 170;
  const X = (t) => L + ((t - a) / Math.max(1e-9, b - a)) * (w - L - 6);
  ctx.font = `11.5px ${cssv("--font-mono")}`; ctx.textBaseline = "middle";
  lanes.forEach(([name], j) => { ctx.fillStyle = cssv("--soft"); ctx.fillRect(L, j * RH + 3, w - L - 6, RH - 6); ctx.fillStyle = cssv("--ink"); ctx.fillText(name.length > 24 ? name.slice(0, 23) + "…" : name, 2, j * RH + RH / 2); });
  const hits = [];
  for (let j = 0; j < gen.length; j += 2) { ctx.fillStyle = cssv("--c-gen"); const x = X(gen[j]), ww = Math.max(1, X(gen[j + 1]) - x); ctx.fillRect(x, 4, ww, RH - 8); hits.push([x, 0, ww, `${SW(cssv("--c-gen"))}<b>generation turn ${j / 2 + 1}</b><br>${fmtS(gen[j + 1] - gen[j])} waiting for vLLM<br><span class="mono">${fmtS(gen[j])} → ${fmtS(gen[j + 1])}</span>`]); }
  for (const i of calls) {
    const row = lanes.findIndex((l) => l[2] === T.name[i]), col = toolColor(T.name[i]), y = row * RH + 4;
    if (T.t0[i] > T.tq[i]) { ctx.fillStyle = hatch(ctx, col); ctx.fillRect(X(T.tq[i]), y, Math.max(1, X(T.t0[i]) - X(T.tq[i])), RH - 8); }
    ctx.fillStyle = col; ctx.fillRect(X(T.t0[i]), y, Math.max(1.5, X(T.t1[i]) - X(T.t0[i])), RH - 8);
    hits.push([X(T.tq[i]), row, Math.max(2, X(T.t1[i]) - X(T.tq[i])), callTip(i)]);
  }
  ctx.fillStyle = cssv("--muted"); ctx.font = `10.5px ${cssv("--font-mono")}`; ctx.fillText(fmtS(a), L, lanes.length * RH + 10); const e = fmtS(b); ctx.fillText(e, w - ctx.measureText(e).width - 6, lanes.length * RH + 10);
  c.onmousemove = (ev) => { const bb = c.getBoundingClientRect(), x = ev.clientX - bb.left, row = Math.floor((ev.clientY - bb.top) / RH); const h = hits.find((q) => q[1] === row && x >= q[0] - 1 && x <= q[0] + q[2] + 1); h ? showTip(ev, h[3]) : hideTip(); };
  c.onmouseleave = hideTip;
  const ev = [];
  for (let j = 0; j < gen.length; j += 2) ev.push([gen[j], `<tr><td class="mono">${fmtS(gen[j])}</td><td>${SW(cssv("--c-gen"))}generation turn ${j / 2 + 1}</td><td>–</td><td class="mono">${fmtS(gen[j + 1] - gen[j])}</td><td></td></tr>`]);
  for (const i of calls) { const at = A(i); ev.push([T.tq[i], `<tr><td class="mono">${fmtS(T.tq[i])}</td><td>${SW(toolColor(T.name[i]))}${esc(T.names[T.name[i]])}</td><td class="mono">${fmtS(T.t0[i] - T.tq[i])}</td><td class="mono">${fmtS(T.t1[i] - T.t0[i])}</td><td class="q mono" title="${esc(String(at.q ?? at.fp ?? ""))}">${at.db ? esc(String(at.db)) + " · " : ""}${esc(R.tl.outcome(i))}${at.rows != null ? ` · ${fmtI(at.rows)} rows` : ""}${at.fp ? " · " + esc(String(at.fp)) : ""}</td></tr>`]); }
  $("#ro-list", p).innerHTML = ev.sort((x, y) => x[0] - y[0]).map((x) => x[1]).join("");
  const go = (id) => { if (Ro.id.includes(id)) { TOOLS.ro = id; toolRollout(p); } };
  $("#ro-id", p).onchange = (e2) => go(+e2.target.value);
  $("#ro-prev", p).onclick = () => go(Ro.id[Math.max(0, k - 1)]);
  $("#ro-next", p).onclick = () => go(Ro.id[Math.min(Ro.id.length - 1, k + 1)]);
  $("#ro-show", p).onclick = () => { TOOLS.pin = { tq: a, t0: a, t1: b }; const pad = Math.max(2, (b - a) * 0.3); setView(a - pad, b + pad, true); };
}

// auto-finding: rollouts spend a notable share of their time waiting on tools
function toolFinding(S) {
  if (!R.tl) return null;
  const sh = toolShare(S.w0, S.w1); if (!sh) return null;
  const v = sh.wait + sh.run; if (v <= 0.05) return null;
  const lim = R.tl.limit ? ` The pool has ${fmtN(R.tl.limit)} slots.` : "";
  const h = sh.wait >= sh.run ? `Rollouts spend ${pct(sh.wait)} of their time waiting for a tool slot` : `Rollouts spend ${pct(sh.run)} of their time running tools`;
  return [v, { h, p: `Of each rollout's wall time in this window, ${pct(sh.gen)} is generation, ${pct(sh.wait, 1)} is waiting for a tool slot and ${pct(sh.run, 1)} is tools running.${lim} A rollout that waits on a tool holds its place among the running rollouts without generating.`, go: { node: "rollout", tab: "tools" }, btn: "Show the tool calls" }];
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
