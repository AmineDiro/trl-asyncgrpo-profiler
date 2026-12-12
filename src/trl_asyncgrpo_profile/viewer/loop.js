// ---------------------------------------------------------------- event-loop stalls (build/stalls.py)
// One loop's stalls with the loop thread's stacks: the rollout worker's (extra/loop_stalls.json) and each OpenEnv
// server's (`stalls` of extra/envsrv.json). A stall is a 100 ms heartbeat woken 50 ms or more late; a watchdog thread
// sampled the loop thread's stack every 20 ms while it lasted and split it into on CPU / waiting for a core / off CPU,
// and a companion process ran py-spy on it once it began, GIL or not (`dump`; `gil`: the thread py-spy saw holding it).
const LOOP_PARTS = [["cpu", "on CPU", "--c-fwd"], ["rq", "waiting for a core", "--c-pause"], ["off", "off CPU (sleep, I/O, GIL or a lock)", "--c-opt"]];
const LOOP_COLS = ["--c-wait", "--c-gen", "--c-score", "--c-bp", "--c-bwd", "--c-xfer"];   // the six causes with the most blocked time; the rest --c-other
const LOOPV = {};   // per pane id: {sel: index of the stall open, fn: the cause shown}

// the stalls of a bundle from anyone: numbers where numbers are drawn, strings where strings are shown
function prepStalls(x) {
  if (!x || typeof x !== "object" || !Array.isArray(x.stalls) || !x.stalls.length) return null;
  const n = (v) => (typeof v === "number" && isFinite(v) ? v : null), str = (v) => (typeof v === "string" ? v : "");
  const frames = Array.isArray(x.frames) ? x.frames.map(str) : [];
  const stacks = (Array.isArray(x.stacks) ? x.stacks : []).map((s) => (Array.isArray(s) && Array.isArray(s[0]) ? [s[0].filter((i) => Number.isInteger(i) && i >= 0 && i < frames.length), n(s[1]) ?? 0, n(s[2]) ?? -1] : [[], 0, -1]));
  const dumpRows = (d) => (Array.isArray(d) ? d : []).filter((v) => Array.isArray(v) && Number.isInteger(v[2]) && v[2] >= 0 && v[2] < stacks.length).map((v) => [str(v[0]), str(v[1]), v[2]]);
  const stalls = x.stalls.map((s, i) => [s, i]).filter(([s]) => s && n(s.t) != null && n(s.d) != null).map(([s, i]) => ({ i,
    t: s.t, d: s.d, win: n(s.win), cpu: n(s.cpu), rq: n(s.rq), off: n(s.off), oth: n(s.oth), n: n(s.n) || 0, task: s.task == null ? null : str(s.task),
    tasks: (Array.isArray(s.tasks) ? s.tasks : []).filter((v) => Array.isArray(v)).map((v) => [str(v[0]), n(v[1]) || 0]),
    busy: Array.isArray(s.busy) && n(s.busy[1]) != null ? [str(s.busy[0]), s.busy[1]] : null,
    st: (Array.isArray(s.st) ? s.st : []).filter((v) => Array.isArray(v) && Number.isInteger(v[0]) && v[0] >= 0 && v[0] < stacks.length && n(v[1])),
    dump: dumpRows(s.dump), nd: n(s.nd),
    pd: Array.isArray(s.pd) && n(s.pd[0]) != null && n(s.pd[1]) != null ? s.pd : null,
    gil: typeof s.gil === "string" ? s.gil : null, gst: Number.isInteger(s.gst) && s.gst >= 0 && s.gst < stacks.length ? s.gst : null,
    gc: Array.isArray(s.gc) && s.gc.length === 3 ? s.gc.map((v) => n(v) || 0) : null,
  })).sort((a, b) => a.t - b.t);
  // a bundle keeps each stall's whole dump in chunks (bundlefile.write_extra), the stall only its first row: read when
  // the stall's dump is opened
  const dumps = Array.isArray(x.dumps) ? x.dumps : null, per = n(x.dump_rows) || 1;
  const fullDump = (s) => (s.nd == null || !dumps ? Promise.resolve(s.dump) : R.member(dumps[Math.floor(s.i / per)]).then((c) => (s.dump = dumpRows(c?.[s.i % per]), s.nd = null, s.dump)));
  return stalls.length ? { loop: str(x.loop), frames, stacks, stalls, fullDump } : null;
}
// "name (file:line)" -> "name (file)"
const loopFn = (label) => label.replace(/:\d+\)$/, ")");
// what a sampled stack was blocked in: its innermost callback frame outside the standard library, else its innermost
// callback frame, else (no callback running) its innermost frame
function loopBlocker(L, k) {
  const [ids, b, f] = L.stacks[k];
  if (f >= 0 && f < ids.length) return loopFn(L.frames[ids[f]]);
  if (ids.length > b) return loopFn(L.frames[ids[ids.length - 1]]);
  return ids.length ? `inside the loop, no Python callback (${loopFn(L.frames[ids[ids.length - 1]]).split(" (")[0]})` : "no frame";
}
// a stack's innermost frame outside the standard library, else its innermost frame
const loopLeaf = (L, k) => { const [ids, , f] = L.stacks[k]; return ids.length ? loopFn(L.frames[ids[f >= 0 && f < ids.length ? f : ids.length - 1]]) : "no frame"; };
// the stacks a stall is counted on, [[stack index, weight]]: the GIL holder's when another thread held the GIL, else the
// loop thread's samples, else the loop thread in the py-spy dump
const loopStacks = (s) => (s.gil != null && s.gst != null ? [[s.gst, 1]] : s.st.length ? s.st : s.dump[0]?.[0].startsWith("loop: ") ? [[s.dump[0][2], 1]] : []);
// the loop thread's name in the py-spy dumps (the rollout worker's flame has one root per thread)
const loopThread = (L) => L.stalls.find((s) => s.dump[0]?.[0].startsWith("loop: "))?.dump[0][0].slice(6) || "MainThread";
// a stall's length split by cause, {cause: seconds}: "[GIL: thread] frame" when another thread held the GIL, else each
// sampled stack's blocker (by its share of the samples), else the loop thread's frame in the dump
function loopSplit(L, s) {
  const ks = loopStacks(s), tot = ks.reduce((a, v) => a + v[1], 0), out = {};
  if (s.gil != null) out[`[GIL: ${s.gil.startsWith("agprof-") ? `profiler thread ${s.gil}` : s.gil}] ${s.gst != null ? loopLeaf(L, s.gst) : "no Python frame"}`] = s.d;
  else if (!tot) out["no stack recorded"] = s.d;
  else for (const [k, c] of ks) { const f = s.st.length ? loopBlocker(L, k) : loopLeaf(L, k); out[f] = (out[f] || 0) + (s.d * c) / tot; }
  return out;
}
function loopBar(s, w = 120) {
  if (s.cpu == null) return `<span class="small">CPU split not measured</span>`;
  return `<span style="display:inline-flex;width:${w}px;height:10px;border-radius:3px;overflow:hidden;background:var(--soft);vertical-align:-1px">${LOOP_PARTS.map(([k, , c]) => `<i style="width:${100 * s[k]}%;background:var(${c})"></i>`).join("")}</span> ${LOOP_PARTS.map(([k, l]) => `${l.split(" (")[0]} <b class="mono">${pct(s[k])}</b>`).join(", ")}`;
}
// the pane: one line of totals, blocked time by cause (click: only its stalls), the stalls on the window's time axis
// (height = length, colour = cause), and one stall open
function paneStalls(p, L, id) {
  if (!L) { p.innerHTML = `<p class="small">No stall recorded.</p>`; return; }
  const S = STATS, V = (LOOPV[id] ||= { sel: null, fn: null }), span = Math.max(1e-9, S.w1 - S.w0);
  const inW = L.stalls.map((s, i) => [s, i]).filter(([s]) => s.t + s.d >= S.w0 && s.t <= S.w1), fns = {}, top = {}, agg = { d: 0, w: 0, m: 0, cpu: 0, rq: 0, off: 0 };
  for (const [s, i] of inW) {
    const sp = Object.entries(loopSplit(L, s)).sort((a, b) => b[1] - a[1]); top[i] = sp[0][0];
    for (const [f, v] of sp) { const e = (fns[f] ||= { s: 0, ids: new Map() }); e.s += v; e.ids.set(i, v); }   // ids: stall -> its seconds in this cause
    agg.d += s.d; agg.w += Math.min(S.w1, s.t + s.d) - Math.max(S.w0, s.t); if (s.cpu != null) { agg.m += s.d; for (const [k] of LOOP_PARTS) agg[k] += s.d * s[k]; }
  }
  const rows = Object.entries(fns).sort((a, b) => b[1].s - a[1].s), ci = new Map(rows.map(([f], k) => [f, LOOP_COLS[k] || "--c-other"]));
  if (V.fn && !fns[V.fn]) V.fn = null;
  const on = (i) => !V.fn || fns[V.fn].ids.has(i), shown = inW.filter(([, i]) => on(i));
  // the stall open: the one clicked, else the one with the most time in the cause shown, else the longest
  const w = (i) => (V.fn ? fns[V.fn].ids.get(i) : L.stalls[i].d);
  if (!shown.some(([, i]) => i === V.sel)) V.sel = shown.length ? shown.reduce((a, b) => (w(b[1]) > w(a[1]) ? b : a))[1] : null;
  const cause = V.sel == null ? null : V.fn || top[V.sel];
  const dmax = arrMax(inW.map(([s]) => s.d), 0) || 1, H = 44, sw = (c) => `<i style="display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px;background:var(${c})"></i>`;
  const strip = inW.map(([s, i]) => { const h = Math.max(4, ((H - 4) * s.d) / dmax); return `<rect data-i="${i}" x="${(1000 * (s.t - S.w0)) / span}" y="${H - h}" width="${Math.max(3, (1000 * s.d) / span)}" height="${h}" vector-effect="non-scaling-stroke" style="fill:var(${ci.get(top[i])});${on(i) ? "" : "opacity:.15;"}${i === V.sel ? "stroke:var(--ink);stroke-width:2" : ""}"${on(i) ? "" : ' class="off"'}><title>${fmtS(s.t)}: blocked ${fmtS(s.d)} in ${esc(top[i])}</title></rect>`; }).join("");
  p.innerHTML = `<p style="margin:10px 0 4px"><b class="mono">${fmtI(inW.length)}</b> stalls in the window, <b class="mono">${fmtS(agg.d)}</b> blocked (${pct(agg.w / span, 1)} of the window), longest <b class="mono">${fmtS(inW.length ? dmax : 0)}</b>. <span class="small">A stall: the loop woke a 100 ms timer 50 ms or more late.</span></p>
  ${agg.m ? `<p class="small" style="margin:0">While blocked: ${loopBar({ cpu: agg.cpu / agg.m, rq: agg.rq / agg.m, off: agg.off / agg.m })}</p>` : ""}
  ${rows.length ? `<h4 style="margin:12px 0 2px;font-size:14px">Blocked time by cause</h4>
  <p class="small" style="margin:0">Cause: the innermost frame of the running callback outside the standard library, or <span class="mono">[GIL: thread] frame</span> when another thread held the GIL. ${V.fn ? `<button class="lnk loop-fn-clear">show all</button>` : "Click one to show only its stalls."}</p>
  <table class="ttab calls loop-fns"><tbody>${rows.slice(0, 12).map(([f, e]) => `<tr data-fn="${esc(f)}"${V.fn === f ? ' class="cur"' : ""}><td class="mono" style="font-size:12px;overflow-wrap:anywhere">${sw(ci.get(f))}${esc(f)}</td><td style="width:160px"><span style="display:inline-block;height:8px;border-radius:2px;background:var(${ci.get(f)});width:${(150 * e.s) / rows[0][1].s}px"></span></td><td class="n mono">${fmtS(e.s)}</td><td class="n small">${fmtI(e.ids.size)} stall${e.ids.size > 1 ? "s" : ""}</td></tr>`).join("")}</tbody></table>
  <h4 style="margin:12px 0 2px;font-size:14px">Stalls over the window</h4>
  <svg class="loop-strip" viewBox="0 0 1000 ${H}" preserveAspectRatio="none" style="display:block;width:100%;height:${H}px;background:var(--soft);border-radius:4px;cursor:pointer">${strip}</svg>
  <div class="small" style="display:flex;justify-content:space-between"><span>${fmtS(S.w0)}</span><span>height = length · click a stall to open it</span><span>${fmtS(S.w1)}</span></div>
  ${cause != null ? loopStall(L, L.stalls[V.sel], cause, ci.get(cause)) : ""}` : `<p class="small">No stall in the window.</p>`}`;
  const again = () => paneStalls(p, L, id);
  $$(".loop-fns tr[data-fn]", p).forEach((tr) => (tr.onclick = () => { V.fn = V.fn === tr.dataset.fn ? null : tr.dataset.fn; V.sel = null; again(); }));
  const clr = $(".loop-fn-clear", p); if (clr) clr.onclick = () => { V.fn = null; again(); };
  $$(".loop-strip rect", p).forEach((r) => (r.onclick = () => { V.sel = +r.dataset.i; again(); }));
  $$(".loop-at", p).forEach((b) => (b.onclick = () => { const t = +b.dataset.t, d = +b.dataset.d; zoomTo(t - Math.max(2, 4 * d), t + d + Math.max(2, 4 * d)); }));
  const cv = $(".loop-flame", p); if (cv) loopFlame(cv, L, L.stalls[V.sel], cause, ci.get(cause));
  if (cause != null) loopDumpWire(p, L, L.stalls[V.sel]);
}
// the stall open: its numbers, its tasks, the stack it is counted on as a flame (the cause frame in the cause's colour),
// and every thread of the py-spy dump with its innermost frame
function loopStall(L, s, cause, col) {
  const tot = loopStacks(s).reduce((a, v) => a + v[1], 0);
  const facts = [`${fmtS(s.t)} → ${fmtS(s.t + s.d)}, blocked <b class="mono">${fmtS(s.d)}</b>`, loopBar(s, 90), s.gil != null ? `GIL held by <b>${esc(s.gil)}</b>` : "",
    s.oth != null ? `other threads on CPU <b class="mono">${s.oth.toFixed(2)}</b> cores${s.busy ? ` (most: ${esc(s.busy[0])})` : ""}` : "", s.gc?.some((v) => v) ? `garbage collections ${s.gc.join(" / ")} (generation 0 / 1 / 2)` : ""];
  return `<div class="loop-open" style="margin:10px 0 0;padding:8px 10px;border:1px solid var(--line);border-left:4px solid var(${col});border-radius:4px">
    <p class="small" style="margin:0">${facts.filter(Boolean).join(" · ")} <button class="lnk loop-at" data-t="${s.t}" data-d="${s.d}">show on the timeline</button></p>
    <p class="small" style="margin:4px 0 0">Cause <b class="mono">${esc(cause)}</b> · tasks: ${s.tasks.length ? s.tasks.map(([t, c]) => `<span class="mono">${esc(t)}</span> (${fmtI(c)})`).join(", ") : "–"}</p>
    <p class="small" style="margin:6px 0 2px">${!tot ? "No stack recorded for this stall." : s.gil != null ? `${esc(s.gil)}'s stack in the py-spy dump` : s.st.length ? `The loop thread's stack, ${fmtI(tot)} samples (the loop's own outer frames left out)` : "The loop thread's stack in the py-spy dump"}</p>
    ${tot ? `<canvas class="flame loop-flame"></canvas>` : ""}
    ${s.nd ?? s.dump.length ? `<details class="loop-dump" style="margin:6px 0 0"><summary class="small">Every thread in the py-spy dump (${s.nd ?? s.dump.length})${s.pd ? `, ${fmtS(s.pd[0])} after the stall began` : ""}</summary>${s.nd != null ? `<p class="small faint">Loading…</p>` : loopDump(L, s.dump)}</details>` : ""}</div>`;
}
const loopDump = (L, d) => d.map(([n, st, k]) => `<div class="small mono"${st.includes("gil") ? ' style="font-weight:600"' : ""}>${esc(n)} · ${esc(st)} · ${esc(loopLeaf(L, k))}</div>`).join("");
// the opened stall's whole dump, read when its details are first opened
function loopDumpWire(p, L, s) {
  const d = $(".loop-dump", p); if (!d || s.nd == null) return;
  d.ontoggle = () => { if (d.open) L.fullDump(s).then((rows) => { if (d.isConnected) d.innerHTML = d.firstElementChild.outerHTML + loopDump(L, rows); }, (e) => { d.lastElementChild.textContent = "Could not load the dump: " + e.message; }); };
}
function loopFlame(cv, L, s, cause, col) {
  const ks = loopStacks(s), tot = ks.reduce((a, v) => a + v[1], 0), fr = cause.replace(/^\[GIL: .*?\] /, "").replace(/^inside the loop, no Python callback \((.*)\)$/, "$1"), st = {};
  for (const [k, c] of ks) { const [ids, b] = L.stacks[k], key = ids.slice(Math.min(b, ids.length - 1)).map((i) => L.frames[i]).join(";"); if (ids.length) st[key] = (st[key] || 0) + c; }
  new Flame(cv, stacksToTree(st, s.gil != null ? `thread ${s.gil}` : "event loop thread"), { color: (n) => cssv(loopFn(n.name) === fr || n.name.split(" (")[0] === fr ? col : "--c-collate"), fmt: (v) => (s.st.length && s.gil == null ? `${fmtI(v)} of ${fmtI(tot)} samples` : "py-spy dump") });
}
