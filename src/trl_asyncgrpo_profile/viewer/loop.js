// ---------------------------------------------------------------- event-loop stalls (build/stalls.py)
// One loop's stalls with the loop thread's stacks: the rollout worker's (extra/loop_stalls.json) and each OpenEnv
// server's (`stalls` of extra/envsrv.json). A stall is a 100 ms heartbeat woken 50 ms or more late; a watchdog thread
// sampled the loop thread's stack every 20 ms while it lasted and split it into on CPU / waiting for a core / off CPU,
// and a companion process ran py-spy on it once it began, GIL or not (`dump`; `gil`: the thread py-spy saw holding it).
const LOOP_PARTS = [["cpu", "on CPU", "--c-fwd"], ["rq", "waiting for a core", "--c-pause"], ["off", "off CPU (sleep, I/O, GIL or a lock)", "--c-opt"]];
const LOOPV = {};   // per pane id: {sel: index of the stall open, fn: function filter}

// the stalls of a bundle from anyone: numbers where numbers are drawn, strings where strings are shown
function prepStalls(x) {
  if (!x || typeof x !== "object" || !Array.isArray(x.stalls) || !x.stalls.length) return null;
  const n = (v) => (typeof v === "number" && isFinite(v) ? v : null), str = (v) => (typeof v === "string" ? v : "");
  const frames = Array.isArray(x.frames) ? x.frames.map(str) : [];
  const stacks = (Array.isArray(x.stacks) ? x.stacks : []).map((s) => (Array.isArray(s) && Array.isArray(s[0]) ? [s[0].filter((i) => Number.isInteger(i) && i >= 0 && i < frames.length), n(s[1]) ?? 0, n(s[2]) ?? -1] : [[], 0, -1]));
  const stalls = x.stalls.filter((s) => s && n(s.t) != null && n(s.d) != null).map((s) => ({
    t: s.t, d: s.d, win: n(s.win), cpu: n(s.cpu), rq: n(s.rq), off: n(s.off), oth: n(s.oth), n: n(s.n) || 0, task: s.task == null ? null : str(s.task),
    tasks: (Array.isArray(s.tasks) ? s.tasks : []).filter((v) => Array.isArray(v)).map((v) => [str(v[0]), n(v[1]) || 0]),
    busy: Array.isArray(s.busy) && n(s.busy[1]) != null ? [str(s.busy[0]), s.busy[1]] : null,
    st: (Array.isArray(s.st) ? s.st : []).filter((v) => Array.isArray(v) && Number.isInteger(v[0]) && v[0] >= 0 && v[0] < stacks.length && n(v[1])),
    dump: (Array.isArray(s.dump) ? s.dump : []).filter((v) => Array.isArray(v) && Number.isInteger(v[2]) && v[2] >= 0 && v[2] < stacks.length).map((v) => [str(v[0]), str(v[1]), v[2]]),
    pd: Array.isArray(s.pd) && n(s.pd[0]) != null && n(s.pd[1]) != null ? s.pd : null,
    gil: typeof s.gil === "string" ? s.gil : null, gst: Number.isInteger(s.gst) && s.gst >= 0 && s.gst < stacks.length ? s.gst : null,
    gc: Array.isArray(s.gc) && s.gc.length === 3 ? s.gc.map((v) => n(v) || 0) : null,
  })).sort((a, b) => a.t - b.t);
  return stalls.length ? { loop: str(x.loop), frames, stacks, stalls } : null;
}
// a task label in a table cell: its name and the last three coroutines of its chain
const loopTask = (t) => { const i = t.indexOf(": "), c = i < 0 ? [] : t.slice(i + 2).split(" > "); return c.length > 3 ? `${t.slice(0, i)}: … > ${c.slice(-3).join(" > ")}` : t; };
// "name (file:line)" -> "name (file)"
const loopFn = (label) => label.replace(/:\d+\)$/, ")");
// what a stack was blocked in: its innermost callback frame outside the standard library, else its innermost callback
// frame, else (no callback running) its innermost frame
function loopBlocker(L, k) {
  const [ids, b, f] = L.stacks[k];
  if (f >= 0 && f < ids.length) return loopFn(L.frames[ids[f]]);
  if (ids.length > b) return loopFn(L.frames[ids[ids.length - 1]]);
  return ids.length ? `no callback running: ${loopFn(L.frames[ids[ids.length - 1]])}` : "no frame";
}
// a stack's innermost frame outside the standard library, else its innermost frame
const loopLeaf = (L, k) => { const [ids, , f] = L.stacks[k]; return ids.length ? loopFn(L.frames[ids[f >= 0 && f < ids.length ? f : ids.length - 1]]) : "no frame"; };
// a stall's length split by its blockers: {blocker: seconds}. A stall with the GIL held by another thread is that
// thread's innermost frame in the py-spy dump; else the samples' blockers; with no sample, the loop thread's stack in the
// dump; with neither, one "no sample" part
function loopSplit(L, s) {
  const tot = s.st.reduce((a, v) => a + v[1], 0), out = {};
  if (s.gil != null) { out[`[${s.gil}] ${s.gst != null ? loopLeaf(L, s.gst) : "no Python frame"}`] = s.d; return out; }
  if (!tot && s.dump.length && s.dump[0][0].startsWith("loop: ")) { out[loopLeaf(L, s.dump[0][2])] = s.d; return out; }
  if (!tot) { out["no sample (the watchdog did not get the GIL during the stall)"] = s.d; return out; }
  for (const [k, c] of s.st) { const f = loopBlocker(L, k); out[f] = (out[f] || 0) + (s.d * c) / tot; }
  return out;
}
function loopBar(s, w = 120) {
  if (s.cpu == null) return `<span class="small">not measured</span>`;
  const t = LOOP_PARTS.map(([k, l]) => `${l} ${pct(s[k])}`).join(", ");
  return `<span title="${esc(t)}" style="display:inline-flex;width:${w}px;height:10px;border-radius:3px;overflow:hidden;background:var(--soft);vertical-align:-1px">${LOOP_PARTS.map(([k, , c]) => `<i style="width:${100 * s[k]}%;background:var(${c})"></i>`).join("")}</span>`;
}
// the pane: totals and the split over the window, blocked time by function, the stalls (longest first), one open
function paneStalls(p, L, id) {
  const V = (LOOPV[id] ||= { sel: null, fn: null }), S = STATS;
  const inW = L.stalls.map((s, i) => [s, i]).filter(([s]) => s.t + s.d >= S.w0 && s.t <= S.w1);
  const tot = inW.reduce((a, [s]) => a + s.d, 0), parts = {};
  for (const [k] of LOOP_PARTS) parts[k] = inW.reduce((a, [s]) => a + (s.cpu == null ? 0 : s.d * s[k]), 0);
  const fns = {};
  for (const [s, i] of inW) for (const [f, v] of Object.entries(loopSplit(L, s))) { const e = (fns[f] ||= { s: 0, n: 0, ids: new Set() }); e.s += v; if (!e.ids.has(i)) { e.ids.add(i); e.n++; } }
  const fnRows = Object.entries(fns).sort((a, b) => b[1].s - a[1].s).slice(0, 15);
  const list = inW.filter(([, i]) => !V.fn || fns[V.fn]?.ids.has(i)).sort((a, b) => b[0].d - a[0].d).slice(0, 60);
  const legend = LOOP_PARTS.map(([, l, c]) => `<span style="margin-right:12px"><i style="display:inline-block;width:10px;height:10px;border-radius:2px;background:var(${c});vertical-align:-1px"></i> ${l}</span>`).join("");
  const top = (s) => { const e = Object.entries(loopSplit(L, s)).sort((a, b) => b[1] - a[1])[0]; return e[0].startsWith("no sample") ? `<span class="small">no sample</span>` : esc(e[0]); };
  p.innerHTML = `<h4 style="margin:10px 0 2px;font-size:14px">Stalls with stacks</h4>
  <p class="small">${L.loop ? `${esc(L.loop)} loop. ` : ""}In the window: <b class="mono">${fmtI(inW.length)}</b> stalls, blocked <b class="mono">${fmtS(tot)}</b>${tot ? `: on CPU <b class="mono">${fmtS(parts.cpu)}</b>, waiting for a core <b class="mono">${fmtS(parts.rq)}</b>, off CPU <b class="mono">${fmtS(parts.off)}</b>` : ""}. A watchdog thread sampled the loop thread's stack every 20 ms during each stall and read its scheduler counters at the start and end.</p>
  <p class="small">${legend}</p>
  <h4 style="margin:10px 0 2px;font-size:14px">Blocked time by function</h4>
  <p class="small">Innermost frame of the running callback outside the standard library; each stall's length is split by its samples. A stall while another thread held the GIL counts under that thread's innermost frame, as <span class="mono">[thread] function</span>.${V.fn ? ` Showing the stalls in <b>${esc(V.fn)}</b> <button class="lnk loop-fn-clear">show all</button>` : " Click a row to list only its stalls."}</p>
  ${fnRows.length ? `<table class="ttab calls loop-fns"><thead><tr><th>function</th><th class="n">blocked</th><th class="n">stalls</th><th></th></tr></thead><tbody>${fnRows.map(([f, e]) => `<tr data-fn="${esc(f)}"${V.fn === f ? ' class="cur"' : ""}><td class="mono" style="font-size:12px;overflow-wrap:anywhere">${esc(f)}</td><td class="n mono">${fmtS(e.s)}</td><td class="n mono">${fmtI(e.n)}</td><td style="width:130px"><span style="display:inline-block;height:8px;border-radius:2px;background:var(--c-wait);width:${(120 * e.s) / fnRows[0][1].s}px"></span></td></tr>`).join("")}</tbody></table>` : `<p class="small">No stall in the window.</p>`}
  <h4 style="margin:10px 0 2px;font-size:14px">Stalls, longest first</h4>
  ${list.length ? `<table class="ttab calls loop-stalls"><thead><tr><th class="n">at</th><th class="n">length</th><th>CPU split</th><th>task</th><th>blocked in</th></tr></thead><tbody>${list.map(([s, i]) => `<tr data-i="${i}"${V.sel === i ? ' class="cur"' : ""}><td class="n mono">${fmtS(s.t)}</td><td class="n mono">${fmtS(s.d)}</td><td>${loopBar(s)}</td><td class="mono" style="font-size:12px;overflow-wrap:anywhere" title="${esc(s.task ?? "")}">${s.task == null ? "–" : esc(loopTask(s.task))}</td><td class="mono" style="font-size:12px;overflow-wrap:anywhere">${top(s)}</td></tr>${V.sel === i ? `<tr class="loop-open"><td colspan="5">${loopStall(L, s)}</td></tr>` : ""}`).join("")}</tbody></table>${inW.length > list.length ? `<p class="small">The ${fmtI(list.length)} longest of ${fmtI(inW.length)}.</p>` : ""}` : `<p class="small">No stall in the window.</p>`}`;
  $$(".loop-fns tr[data-fn]", p).forEach((tr) => (tr.onclick = () => { V.fn = V.fn === tr.dataset.fn ? null : tr.dataset.fn; V.sel = null; paneStalls(p, L, id); }));
  const clr = $(".loop-fn-clear", p); if (clr) clr.onclick = () => { V.fn = null; paneStalls(p, L, id); };
  $$(".loop-stalls tr[data-i]", p).forEach((tr) => (tr.onclick = () => { V.sel = V.sel === +tr.dataset.i ? null : +tr.dataset.i; paneStalls(p, L, id); }));
  $$(".loop-at", p).forEach((b) => (b.onclick = (e) => { e.stopPropagation(); const t = +b.dataset.t, d = +b.dataset.d; zoomTo(t - Math.max(2, 4 * d), t + d + Math.max(2, 4 * d)); }));
}
// one stall: its numbers, its tasks, then each sampled stack root to leaf (the loop's own frames faint, the frame it
// is counted under in bold)
function loopStall(L, s) {
  const sec = (k) => (s.cpu == null ? "–" : fmtS(s.d * s[k]));
  const nums = s.cpu == null ? "No scheduler counters (no /proc schedstat)." : `${LOOP_PARTS.map(([k, l]) => `${l} <b class="mono">${pct(s[k])}</b> (${sec(k)})`).join(" · ")}${s.win != null && s.win > s.d + 0.03 ? ` · measured over ${fmtS(s.win)}: the watchdog could not read the counters at the stall's start, so the window starts at the heartbeat's sleep` : ""}`;
  const oth = s.oth != null ? `Other threads of the process on CPU: <b class="mono">${s.oth.toFixed(2)}</b> cores${s.busy ? `, busiest <b>${esc(s.busy[0])}</b> ${fmtS(s.busy[1])}` : ""}.` : "";
  const tot = s.st.reduce((a, v) => a + v[1], 0);
  const stacks = s.st.slice().sort((a, b) => b[1] - a[1]).map(([k, c]) => {
    const [ids, b, f] = L.stacks[k], cf = f >= 0 ? f : ids.length - 1;
    return `<div style="margin:6px 0 0"><div class="small"><b class="mono">${fmtI(c)}</b> of ${fmtI(tot)} samples</div><ol class="mono" style="margin:2px 0 0;padding-left:28px;font-size:12px;line-height:1.45">${ids.map((fi, j) => `<li${j < b ? ' style="color:var(--muted);opacity:.75"' : ""}>${j === cf ? `<b>${esc(L.frames[fi])}</b>` : esc(L.frames[fi])}</li>`).join("")}</ol></div>`;
  }).join("");
  return `<div style="padding:4px 0 8px">
    <p class="small" style="margin:0">${fmtS(s.t)} → ${fmtS(s.t + s.d)}, ${fmtS(s.d)}. ${nums}</p>
    ${oth ? `<p class="small" style="margin:2px 0 0">${oth}</p>` : ""}
    <p class="small" style="margin:2px 0 0">Task: ${s.tasks.length ? s.tasks.map(([t, c]) => `<span class="mono">${esc(t)}</span> (${fmtI(c)})`).join(", ") : "–"} <button class="lnk loop-at" data-t="${s.t}" data-d="${s.d}">show on the timeline</button></p>
    ${s.gil != null ? `<p class="small" style="margin:2px 0 0">GIL held by <b>${esc(s.gil)}</b> when py-spy looked.</p>` : ""}
    ${s.gc && s.gc.some((v) => v) ? `<p class="small" style="margin:2px 0 0">Garbage collections from the heartbeat before the stall to just after it: ${s.gc.map((v, g) => `generation ${g} <b class="mono">${fmtI(v)}</b>`).join(", ")}.</p>` : ""}
    ${stacks || `<p class="small">No stack sample: the watchdog thread did not get the GIL while the stall lasted.</p>`}
    ${s.dump.length ? `<h5 style="margin:10px 0 2px;font-size:13px">Every thread, py-spy dump from outside the process${s.pd ? ` ${fmtS(s.pd[0])} after the stall began (took ${fmtS(s.pd[1])})` : ""}</h5>${loopDump(L, s.dump)}` : ""}
    <p class="small" style="margin:6px 0 0">Faint: the loop's own frames. Bold: the frame the stall is counted under.</p></div>`;
}
// one py-spy dump: each thread's stack root to leaf with py-spy's status, the loop thread first, the GIL holder marked
function loopDump(L, d) {
  return d.map(([name, status, k]) => {
    const [ids, , f] = L.stacks[k], cf = f >= 0 ? f : ids.length - 1, hold = status.includes("gil");
    return `<div style="margin:6px 0 0"><div class="small"><b>${esc(name)}</b> <span class="mono"${hold ? ' style="color:var(--c-wait)"' : ""}>${esc(status)}${hold ? ", holds the GIL" : ""}</span></div>${ids.length ? `<ol class="mono" style="margin:2px 0 0;padding-left:28px;font-size:12px;line-height:1.45">${ids.map((fi, j) => `<li>${j === cf ? `<b>${esc(L.frames[fi])}</b>` : esc(L.frames[fi])}</li>`).join("")}</ol>` : `<p class="small mono" style="margin:2px 0 0">no Python frame</p>`}</div>`;
  }).join("");
}
