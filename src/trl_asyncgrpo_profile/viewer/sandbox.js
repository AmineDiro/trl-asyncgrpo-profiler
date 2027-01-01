// ---------------------------------------------------------------- sandboxes: what a rollout's sandbox did, inside and out
// R.sandboxes: one row per sandbox (columns). R.sbcmds: commands run inside (nested by parent pid), on the host clock.
// R.sbprocs: processes seen inside (the longest per sandbox; the rest folded by name). R.sbstacks: py-spy samples of the
// Python processes inside sampled sandboxes, one row per (chunk, stack), frames interned. docs/SANDBOX.md has the columns.
// Nothing here draws a value the bundle does not have: a sandbox with no inside records has no command rows.
//
// Colors: phases (a sandbox's lifecycle) are muted --ph-* (All rollouts' bars, the headline bar, the waterfall's bands);
// kinds of work are saturated --k-* (the turn track, the waterfall's bars); flame frames have their own --f-*; --fail is
// for exit code != 0 and errors only.
//
// A phase's seconds (r.ph) are the rollout's wall cut in time order (sbPhaseSegs): every instant of [t0, t1] counts once,
// to the phase running then, else to the time before, between or after the sandbox's phases. So a rollout's phases and
// its time outside them add up to its wall, and the list, the Where bar, the headline and the waterfall give one number.
// after: a harness with no verification event, its calls after its last model call (agent or verifier, not known)
const SB_PH =["start", "setup", "agent", "after", "download", "grade", "teardown"];
const SB_PH_LABEL = { start: "start", setup: "agent install", agent: "agent run", after: "after last model call", download: "download", grade: "verifier", teardown: "stop" };
const LEVEL_TXT = { full: "everything", "no-cgroup": "commands and processes, no per-sandbox CPU and memory counters (no cgroup of its own)", durations: "commands and processes with true lengths; where they sit in time is a guess",
  host: "commands seen from outside the box: the host's exec calls into it, as the in-box kit was not installed", open: "still running when the capture ended", partial: "inside records cut", lost: "inside records lost" };
const LEVEL_ICON = { full: "●", "no-cgroup": "◐", durations: "◌", partial: "◔", lost: "○", host: "▫", open: "◑" };
const SBV_DEFAULT = () => ({ sub: "all", sort: "wall", desc: true, lvl: null, at: null, page: 0, cur: null, rows: null, sel: null, range: null, showSrv: false, fpath: null, pend: null, tz: "agent", turn: null, trange: null, blocks: null, lane: 0 });
let SBV = SBV_DEFAULT();
const SB_PAGE = 50;   // All rollouts lists this many a page

function prepSandbox() {
  // every column a number (or null) but these text ones, which the templates escape
  const S = numCols(R.sandboxes, ["trial", "role", "backend", "image", "err", "ready_at", "clk", "level", "why", "stk_how", "stk_why", "stk_skip"]);
  numCols(R.sbcmds, ["name", "src"]); numCols(R.sbprocs?.folded, ["comm"]); numCols(R.sbprocs, ["comm", "folded"]); numCols(R.sbstacks, ["frames"]);
  if (!S?.sb?.length) { R.sbx = null; return; }
  const X = (R.sbx = { S, C: R.sbcmds || null, P: R.sbprocs || null, K: R.sbstacks || null, row: new Map(), cmds: new Map(), all: new Map(), kids: new Map(), procs: new Map(), loose: new Map(), calls: new Map(), stk: new Map(), ext: new Map(), usual: new Map(), ros: [], byRo: new Map(), srv: new Map(), trk: new Map() });
  S.sb.forEach((g, i) => X.row.set(g, i));
  const C = X.C, P = X.P, push = (m, k, v) => { if (!m.has(k)) m.set(k, []); m.get(k).push(v); };
  if (C && !C.t1_hi) C.t1_hi = [];   // bundles built before f1df1e9 have no end bound on commands
  if (C) for (let i = 0; i < C.sb.length; i++) {
    push(X.all, C.sb[i], i);
    if (C.parent[i] == null) push(X.cmds, C.sb[i], i); else push(X.kids, C.parent[i], i);
  }
  if (P) for (let i = 0; i < P.sb.length; i++) { if (P.cmd[i] == null) push(X.loose, P.sb[i], i); else push(X.procs, P.cmd[i], i); }
  if (X.K) for (let i = 0; i < X.K.sb.length; i++) push(X.stk, X.K.sb[i], i);
  // host calls per sandbox (start, exec, upload, stop), from the tool table; a phase runs from its first call asked for
  // to its last call done
  if (R.tl) {
    const { T, A } = R.tl;
    for (let i = 0; i < R.tl.n; i++) { const a = A(i); if (a.src === "sandbox") for (const k of ["sb", "x", "rc", "in_ms"]) if (k in a) a[k] = numOnly(a[k]); if (a.src === "sandbox" && a.sb != null && SB_PH.includes(a.phase)) push(X.calls, a.sb, i); }
    for (const [g, js] of X.calls) { const e = {}; for (const j of js) { const v = (e[A(j).phase] ||= [Infinity, -Infinity]); v[0] = Math.min(v[0], T.tq[j]); v[1] = Math.max(v[1], T.t1[j]); } X.ext.set(g, e); }
  }
  // the usual wall of a program (and of a host call, by name) across the run, for the "N times its usual" flag
  const med = new Map();
  if (C) for (let i = 0; i < C.sb.length; i++) if (!C.run[i] && C.t1[i] != null) push(med, C.name[i], sbWall(i));
  if (R.tl) for (const js of X.calls.values()) for (const j of js) push(med, "host:" + R.tl.T.names[R.tl.T.name[j]], R.tl.T.t1[j] - R.tl.T.t0[j]);
  for (const [k, v] of med) X.usual.set(k, { p50: quant(v, 0.5), n: v.length });
  // one row per rollout that had a sandbox: its first sandbox, its counts, and its phases in seconds from its wall cut
  // (see the top of this file), with `out` the time outside them
  const Ro = R.rollouts;
  // no inside records: the host's exec calls into a sandbox are its commands, seen from outside the box
  const hc = new Map(), hostCmds = (g) => hc.get(g) || hc.set(g, (X.calls.get(g) || []).filter((j) => R.tl.T.names[R.tl.T.name[j]].startsWith("exec"))).get(g);
  X.hostCmds = !C && R.tl ? hostCmds : null;
  // a phase of several sandboxes runs from the first one's start of it to the last one's end
  const extOf = (gs) => { const e = {}; for (const g of gs) for (const [p, v] of Object.entries(X.ext.get(g) || {})) { const w = (e[p] ||= [Infinity, -Infinity]); w[0] = Math.min(w[0], v[0]); w[1] = Math.max(w[1], v[1]); } return e; };
  const phOf = (r) => { r.ph = { wait: 0, out: 0, ...Object.fromEntries(SB_PH.map((p) => [p, 0])) }; for (const s of sbPhaseSegs(r, sbTrack(r))) r.ph[SB_GAP[s.k] && s.k !== "wait" ? "out" : s.k] += s.v; };
  if (Ro?.id) for (let k = 0; k < Ro.id.length; k++) {
    const gs = (Ro.sb?.[k] || []).filter((x) => X.row.has(x)), g = gs[0]; if (g == null) continue;
    const i = X.row.get(g), cm = gs.flatMap((x) => X.all.get(x) || []), gen = Ro.gen?.[k] || [];
    let modelS = 0; for (let q = 0; q + 1 < gen.length; q += 2) modelS += gen[q + 1] - gen[q];
    const base = Math.min(Ro.t0[k], ...gs.map((x) => S.t_ask[X.row.get(x)] ?? Ro.t0[k])), end = Math.max(Ro.t1[k], ...gs.map((x) => S.t_down1[X.row.get(x)] ?? Ro.t1[k]));
    const r = { k, id: Ro.id[k], g, i, gs, ext: extOf(gs), t0: Ro.t0[k], t1: Ro.t1[k], base, end, wall: Ro.t1[k] - Ro.t0[k], gen, modelS,
      nCmd: C ? cm.filter((c) => !C.run[c]).length : null, nFail: C && cm.some((c) => C.rc[c] != null) ? cm.filter((c) => C.rc[c] !== 0 && C.rc[c] != null).length : null, nOpen: C ? cm.filter((c) => C.t1[c] == null).length : 0,
      nModel: gen.length / 2, level: S.level[i], trial: Ro.trial?.[k], lanes: null, sw: S.start_wait[i], ask: S.t_ask[i], nl: 0 };
    if (X.hostCmds) { const hs = gs.flatMap(X.hostCmds); r.nCmd = hs.length; r.nFail = hs.filter((j) => sbHostFail(j)).length; }
    phOf(r);
    // sandboxes of two or more agents (capture `actor`): one lane per agent, with its sandboxes and its model calls
    const subs = [...new Set(gs.map((x) => S.sub?.[X.row.get(x)]).filter((v) => v != null))].sort((a, b) => a - b), gsub = Ro.gen_sub?.[k] || [];
    if (subs.length > 1) r.lanes = subs.map((sub, ln) => {
      const mine = gs.filter((x) => S.sub[X.row.get(x)] === sub), lg = [];
      let ms = 0; for (let q = 0; q < gsub.length; q++) if (gsub[q] === sub) { lg.push(gen[2 * q], gen[2 * q + 1]); ms += gen[2 * q + 1] - gen[2 * q]; }
      const l = { ...r, key: `${r.id}:${sub}`, ln, sub, name: String(Ro.names?.[k]?.[sub] ?? `agent ${sub + 1}`), g: mine[0], i: X.row.get(mine[0]), gs: mine, ext: extOf(mine), gen: lg, modelS: ms, nModel: lg.length / 2, lanes: null };
      if (X.hostCmds) { const hs = mine.flatMap(X.hostCmds); l.nCmd = hs.length; l.nFail = hs.filter((j) => sbHostFail(j)).length; }
      // an agent's phases are read only in its rollout's view: worked out then (a team run has thousands of agents)
      return Object.defineProperty(l, "ph", { configurable: true, enumerable: true, get() { delete this.ph; phOf(this); return this.ph; } });
    });
    r.nl = r.lanes?.length || 0;
    X.ros.push(r); X.byRo.set(r.id, r);
  }
  X.caps = R.meta?.summary?.sandbox?.caps || {};
  X.capsBy = R.meta?.summary?.sandbox?.caps_by || {};   // each server's cap, when there are several (caps holds their sum)
  X.steps = sbSteps();
}
// The All rollouts list, the page's finding and the timeline's lane from the bundle's sandbox_overview
// (build/sandbox_overview.py: the same numbers, a few hundred KB) until the tables are read: one rollout, the details and
// the pinned strip read them (the call table, tens of MB in a long run).
function prepSbxLite() {
  const O = R.sandbox_overview; if (R.sbx || !O) return;
  const L = O.lane;
  // the lane: the steps sampled once a bucket over the run, and the steps themselves in time chunks for a zoomed window
  const steps = L.starting.map((_, k) => ({ t: k * L.dt, starting: L.starting[k], waiting: L.waiting[k], stopping: L.stopping[k], up: L.up[k], busy: L.busy[k] }));
  R.sbx = { lite: true, head: O.head, S: null, C: null, ros: null, byRo: null, hostCmds: true, steps, laneDt: L.dt, chunks: O.steps, max: O.head.max,
    caps: R.meta?.summary?.sandbox?.caps || {}, capsBy: R.meta?.summary?.sandbox?.caps_by || {} };
}
// the list's rows (the overview's `ros` member), read when the Sandboxes view is opened
function prepSbxRows(c) {
  const X = R.sbx; if (!X?.lite || !c) return;
  const ros = [], byRo = new Map();
  for (let q = 0; q < c.id.length; q++) {
    const ph = {}, ext = {}, tt = c.tot[q];
    for (const k in c.ph) ph[k] = c.ph[k][q];
    for (const p in c.ext) if (c.ext[p][q]) ext[p] = c.ext[p][q];
    const r = { id: c.id[q], g: c.g[q], nl: c.nl[q], level: c.level[q], t0: c.t0[q], t1: c.t1[q], base: c.base[q], end: c.end[q], wall: c.t1[q] - c.t0[q], sw: c.sw[q], ask: c.ask[q],
      nCmd: c.n_cmd[q], nFail: c.n_fail[q], nOpen: 0, nModel: c.n_model[q], ph, ext, tot: tt && { win: tt[0], model: tt[1], tools: tt[2], own: tt[3], startup: tt[4], between: tt[5], wrapup: tt[6], noend: tt[7] } };
    ros.push(r); byRo.set(r.id, r);
  }
  X.ros = ros; X.byRo = byRo;
}
// the list's head: the overview's, else from the sandboxes table
function sbHead() {
  const X = R.sbx; if (X.head) return X.head;
  const S = X.S;
  return (X.head = { n_sb: S.sb.length, levels: Object.entries(countBy(S.level)), backends: Object.keys(countBy(S.backend.map((b) => b || "?"))).join(", "), alive: S.alive_at_end.filter(Boolean).length,
    lost: S.level.filter((l) => l === "lost" || l === "partial").length, waited: S.start_wait.filter((v) => v > 0.01).length, all_host: S.level.every((l) => l === "host" || l === "open") });
}
const sbHostFail = (j) => !R.tl.T.ok[j] || (R.tl.A(j).rc ?? 0) !== 0;
const sbFail = (c) => R.sbx.C.rc[c] != null && R.sbx.C.rc[c] !== 0;
// a bash command's end is known to one poller tick, [t1, t1_hi]: its wall in tallies and flags is the middle of that
const sbEnd = (c) => { const C = R.sbx.C, a = C.t1[c], b = C.t1_hi[c]; return a == null ? null : b != null && b > a ? (a + b) / 2 : a; };
const sbWall = (c) => (R.sbx.C.t1[c] == null ? null : sbEnd(c) - R.sbx.C.t0[c]);
// a command's wall as every view prints it: that middle, ± half the tick
const sbWallTxt = (c) => { const C = R.sbx.C, w = sbWall(c), h = C.t1_hi[c] != null && C.t1_hi[c] > C.t1[c] ? (C.t1_hi[c] - C.t1[c]) / 2 : 0; return w == null ? "no end recorded" : h > 0.0005 ? `${fmtS(w)} ±${fmtS(h)}` : fmtS(w); };
// rc null on a command that ended: bash alone ran it (no EXIT trap), so its exit code is unknown, not 0 and not failed
const RC_UNK = "exit code not recorded for commands run by bash alone";
const sbRcUnk = (c) => { const C = R.sbx.C; return C.rc[c] == null && C.t1[c] != null && C.src[c] === "sh"; };
const sbRcCell = (c) => { const rc = R.sbx.C.rc[c]; return rc == null ? (sbRcUnk(c) ? `<span data-tip="${RC_UNK}">–</span>` : "–") : rc ? `<b class="fl">exit ${rc}</b>` : "0"; };
function sbClock(i) {
  const S = R.sbx.S, clk = S.clk[i];
  if (clk === "sb") return `sandbox clock aligned to ±${Math.max(1, Math.round(((S.clk_hi[i] - S.clk_lo[i]) / 2) * 1000))} ms from ${S.clk_n[i]} pull${S.clk_n[i] === 1 ? "" : "s"}`;
  if (clk === "dur") return "durations only: the sandbox clock could not be aligned, positions inside are a guess";
  return "same clock as the host";
}
// why a sandbox has no stacks record (stk null), and how to get its stacks next time
function sbStkNone(i) {
  const S = R.sbx.S, n = R.meta?.summary?.sandbox?.stacks_every, set = "Set AGPROF_SANDBOX_STACKS=1 to sample every sandbox.";
  if (S.role[i] && S.role[i] !== "env") return "No CPU stacks for this sandbox: only agent sandboxes are sampled, never a verifier box.";
  if (n === 0) return `No CPU stacks for this sandbox: sandbox stacks were off in this run (AGPROF_SANDBOX_STACKS unset). ${set}`;
  if (n === 1) return "No CPU stacks for this sandbox: this run sampled every sandbox (AGPROF_SANDBOX_STACKS=1), but this one left no stacks record.";
  if (n > 1) return `No CPU stacks for this sandbox: this run sampled 1 sandbox in ${n} (AGPROF_SANDBOX_STACKS=${n}). ${set}`;
  return `No CPU stacks for this sandbox: this run sampled some sandboxes or none (AGPROF_SANDBOX_STACKS=N samples 1 in N). ${set}`;
}
const lvlChip = (l, n) => `<span class="sbx-lvl" data-tip="level ${esc(l)}: ${esc(LEVEL_TXT[l] || l)}">${LEVEL_ICON[l] || "·"} ${esc(l)}${n != null ? ` <b>${n}</b>` : ""}</span>`;
const sbProcsFolded = (g) => { const F = R.sbx.P?.folded; if (!F?.sb) return 0; let n = 0; for (let i = 0; i < F.sb.length; i++) if (F.sb[i] === g) n += F.count[i]; return n; };

// ---------------------------------------------------------------- the drilldown's Sandboxes section: every rollout, or one
const sbxEl = () => $("#d-pane");
// open the Sandboxes section of the drilldown on "all" (every rollout) or "ro" (one rollout), and scroll to it
function sbxShow(sub, scroll = true) {
  SBV.sub = sub; selNode = "sandboxes"; DRILL.tab = sub;
  for (const k in MAP.nodes) MAP.nodes[k].g.classList.remove("sel");
  hideTip();
  renderDrill(true);
  if (scroll) $("#drill").scrollIntoView({ block: "start" });
}
// open one rollout's view (from the list, the commands list, the timeline, the Tools tab)
function sbxOpen(id, cmd) {
  if (R.sbx?.lite && !R.sbx.ros) { need("sbxros").then(() => sbxOpen(id, cmd)); return true; }   // the list's rows first
  const r = R.sbx?.byRo?.get(id); if (!r) return false;
  if (R.sbx.lite) { SBV.want = [id, cmd]; sbxShow("ro"); return true; }   // read the tables first (sbxTabsFor)
  SBV.cur = r; SBV.rows = null; SBV.sel = null; SBV.range = null; SBV.fpath = null; SBV.pend = cmd ?? null; SBV.turn = null; SBV.trange = null;
  sbxShow("ro");
  return true;
}
// from the timeline's sandboxes lane: the rollouts alive at t
function sbxAlive(t) { SBV.at = t; SBV.page = 0; sbxShow("all"); }
function sbxRender() {
  if (!R.sbx?.ros || selNode !== "sandboxes") return;
  SBV.w = innerWidth;   // a resize that keeps the width (a taller window) does not redraw
  if (SBV.sub === "ro" && SBV.cur) sbxRollout(sbxEl()); else sbxAll(sbxEl());
}
// the drilldown's tabs for the section: the list of rollouts, and one rollout (when none was opened yet, the first in the
// list's order with CPU stacks, else the first)
function sbxTabsFor(T) {
  if (!R.sbx.ros) return T("all", "All rollouts", waitPane("sbxros"));
  T("all", "All rollouts", (p) => { SBV.sub = "all"; SBV.w = innerWidth; sbxAll(p); });
  if (R.sbx.lite) return T("ro", "One rollout", (p) => {   // one rollout reads the tables, then the page again in their place
    p.innerHTML = `<p class="small ld">Loading…</p>`;
    need("sbx").then(() => {
      if (selNode !== "sandboxes" || DRILL.tab !== "ro" || !p.querySelector(".ld")) return;
      const w = SBV.want, r = w && R.sbx?.byRo.get(w[0]); SBV.want = null;
      if (r) Object.assign(SBV, { cur: r, rows: null, sel: null, range: null, fpath: null, pend: w[1] ?? null, turn: null, trange: null });
      renderHeader(); refresh();
    });
  });
  T("ro", SBV.cur ? `Rollout ${SBV.cur.id}` : "One rollout", (p) => {
    if (!SBV.cur) { const l = sbxList(); if (!l.length) { p.innerHTML = `<p class="small">No rollout is joined to a sandbox in this capture.</p>`; return; } SBV.cur = l.find((r) => R.sbx.S.stk?.[r.i] && R.sbx.S.stk_n[r.i]) || l[0]; SBV.rows = null; SBV.sel = null; SBV.range = null; SBV.fpath = null; }
    SBV.sub = "ro"; SBV.w = innerWidth; sbxRollout(p);
  });
}

// ---------------------------------------------------------------- the entry view: every rollout, by phase
function sbxList() {
  const X = R.sbx, key = { id: (r) => r.id, wall: (r) => r.wall, start: (r) => r.ph.start + r.ph.wait, setup: (r) => r.ph.setup, agent: (r) => r.ph.agent, after: (r) => r.ph.after, grade: (r) => r.ph.grade, out: (r) => r.ph.out, cmd: (r) => r.nCmd ?? -1, fail: (r) => r.nFail ?? -1, model: (r) => r.nModel }[SBV.sort] || ((r) => r.wall);
  let rs = X.ros;
  if (SBV.lvl) rs = rs.filter((r) => r.level === SBV.lvl);
  if (SBV.at != null) rs = rs.filter((r) => r.base <= SBV.at && r.end >= SBV.at);
  const d = SBV.desc ? -1 : 1;
  return rs.slice().sort((a, b) => (key(a) - key(b)) * d || a.id - b.id);
}
function sbxAll(el) {
  const X = R.sbx, H = sbHead(), ros = X.ros, n = ros.length;
  if (!n) { el.innerHTML = `<div class="sbx"><p class="small">No rollout is joined to a sandbox in this capture: ${H.n_sb} sandboxes without a rollout. The timeline's sandboxes lane shows them.</p></div>`; return; }
  const walls = ros.map((r) => r.wall), p50 = quant(walls, 0.5), p90 = quant(walls, 0.9);
  const lv = H.levels, nCmd = X.C ? X.C.sb.length : X.hostCmds ? ros.reduce((a, r) => a + r.nCmd, 0) : null, nFail = X.C ? X.C.rc.filter((x) => x != null && x !== 0).length : X.hostCmds ? ros.reduce((a, r) => a + r.nFail, 0) : null, nModel = ros.reduce((a, r) => a + r.nModel, 0);
  const { alive, lost, backends } = H;
  const opens = X.C ? X.C.t1.filter((t) => t == null).length : 0;
  let h = `<div class="sbx">`;
  h += `<div class="sbx-head"><span class="small">${n} rollout${n === 1 ? "" : "s"} in ${H.n_sb} sandbox${H.n_sb === 1 ? "" : "es"} (${esc(backends)}) · rollout wall p50 <b class="mono">${fmtS(p50)}</b> · p90 <b class="mono">${fmtS(p90)}</b> · ${fmtI(nModel)} model calls${nCmd != null ? ` · ${fmtI(nCmd)} ${X.C ? "commands inside the boxes" : "exec calls into the boxes (commands seen from outside)"}${nFail ? `, <b class="fl">${fmtI(nFail)} exit ≠ 0</b>` : ""}` : ""}</span></div>`;
  h += `<div class="chips sbx-chips"><span class="small">capture level</span>${lv.map(([l, c]) => `<button class="sbx-lvlb" data-l="${esc(l)}" aria-pressed="${SBV.lvl === l}">${lvlChip(l, c)}</button>`).join("")}`
    + `${X.hostCmds ? `<span class="small">· <b>▫ host</b> = commands seen from outside the box: the host's exec calls into it, nothing recorded inside (the in-box kit was not installed)</span>` : ""}${alive ? `<span class="chip warn">${alive} left running at the end</span>` : ""}${lost ? `<span class="chip warn">${lost} with inside records cut or lost</span>` : ""}${opens ? `<span class="chip warn">${opens} command${opens === 1 ? "" : "s"} with no end recorded</span>` : ""}${sbxCapNote()}</div>`;
  const stkWarn = R.meta?.summary?.sandbox?.stacks_cost?.warn;
  if (stkWarn) h += `<p class="small sbx-cov"><span class="chip warn">stacks cost</span> ${esc(stkWarn[0].toUpperCase() + stkWarn.slice(1))}. Sample fewer sandboxes (AGPROF_SANDBOX_STACKS=N) or at a lower rate (AGPROF_SANDBOX_STACKS_RATE) when these timings matter.</p>`;
  for (const f of sbSlowStart()) h += `<p class="small sbx-cov"><span class="chip warn">slow start</span> ${f}.</p>`;
  h += sbxWhere(ros);
  // ---- all rollouts
  const list = sbxList(), pages = Math.max(1, Math.ceil(list.length / SB_PAGE));
  SBV.page = Math.min(Math.max(0, SBV.page || 0), pages - 1);
  const shown = list.slice(SBV.page * SB_PAGE, (SBV.page + 1) * SB_PAGE), mx = arrMax(ros.map((r) => r.end - r.base), 1e-9);
  const step = niceStep(mx, 380), ticks = []; for (let t = 0; t <= mx + 1e-9; t += step) ticks.push(t);
  const p50x = (100 * p50) / mx;   // the wall p50, from the axis' 0
  const aft = ros.some((r) => r.ph.after > 0), cols = [["start", (r) => r.ph.start + r.ph.wait], ["setup", (r) => r.ph.setup], ["agent", (r) => r.ph.agent], ["after", (r) => r.ph.after], ["grade", (r) => r.ph.grade], ["out", (r) => r.ph.out], ["wall", (r) => r.wall], ["cmd", (r) => r.nCmd], ["model", (r) => r.nModel]];
  const hi = Object.fromEntries(cols.map(([k, f]) => { const v = ros.map(f).filter((x) => x != null); return [k, n >= 5 ? [quant(v, 0.9), quant(v, 0.5)] : [Infinity, 0]]; }));
  const shade = (k, v) => (v != null && v >= hi[k][0] && v > 1.1 * hi[k][1] && v > 0 ? ' class="n hi"' : ' class="n"');
  const th = (k, l, cls = "n", tip = "") => `<th class="${cls}" aria-sort="${SBV.sort === k ? (SBV.desc ? "descending" : "ascending") : "none"}"><button class="sbx-sort" data-s="${k}"${tip ? ` data-tip="${tip}"` : ""}>${l}${SBV.sort === k ? (SBV.desc ? " ↓" : " ↑") : ""}</button></th>`;
  h += `<h3 class="sbx-h">All rollouts <span class="small">one bar per rollout, split by phase at its real place, on one axis from the rollout's start. A phase's seconds are its share of the rollout's wall, each instant counted once; outside is the rest (before, between and after the phases). Shaded cells are at or above the run's p90 for that column (and over 1.1 × its median). Click a row, or Enter on it, to open the rollout.</span></h3>`;
  if (SBV.at != null || SBV.lvl) h += `<div class="small" style="margin:2px 0 6px">Showing ${list.length} of ${n}: ${SBV.at != null ? `rollouts alive at <b class="mono">${fmtS(SBV.at)}</b> into the run` : ""}${SBV.at != null && SBV.lvl ? " and " : ""}${SBV.lvl ? `level <b>${esc(SBV.lvl)}</b>` : ""} <button class="sbx-clear">show all</button></div>`;
  h += `<div class="sbx-scroll"><table class="ttab sbx-ro"><thead><tr>${th("id", "Rollout", "")}<th>Sandbox</th><th class="axis"><div class="pax">${ticks.map((t) => `<span style="left:${(100 * t) / mx}%">${t ? fmtAxis(t, step) : "0 s"}</span>`).join("")}</div></th>${th("wall", "wall")}${th("start", "start")}${th("setup", "install")}${th("agent", "agent")}${aft ? th("after", "after model", "n", SB_PH_LABEL.after + ": no verification event was recorded, so these calls may be the agent's or the verifier's") : ""}${th("grade", "verifier")}${th("out", "outside", "n", "the rollout's time outside its sandbox's phases: before the sandbox, between phases and after the last one")}${th("cmd", "cmds", "n", X.C ? "commands inside the box, at every level" : "the host's exec calls into the box: no inside records, so these are the commands, seen from outside")}${th("fail", "exit ≠ 0")}${th("model", "model calls")}</tr></thead><tbody>`;
  for (const r of shown) {
    h += `<tr data-ro="${r.id}" tabindex="0"><td class="mono">${r.id}</td><td class="nowrap">${LEVEL_ICON[r.level] || "·"} <span class="mono small">${r.nl ? `${r.nl} agents` : `sb ${r.g}`}</span></td><td class="pb">${sbxPhaseBar(r, mx)}<i class="p50" style="left:${p50x}%"></i></td>`
      + `<td${shade("wall", r.wall)}><b>${fmtS(r.wall)}</b></td><td${shade("start", r.ph.start + r.ph.wait)}>${fmtS(r.ph.start + r.ph.wait)}</td><td${shade("setup", r.ph.setup)}>${fmtS(r.ph.setup)}</td><td${shade("agent", r.ph.agent)}>${fmtS(r.ph.agent)}</td>${aft ? `<td${shade("after", r.ph.after)}>${fmtS(r.ph.after)}</td>` : ""}<td${shade("grade", r.ph.grade)}>${fmtS(r.ph.grade)}</td><td${shade("out", r.ph.out)}>${fmtS(r.ph.out)}</td>`
      + `<td${shade("cmd", r.nCmd)}>${r.nCmd ?? "–"}</td><td class="n">${r.nFail == null ? "–" : r.nFail ? `<b class="fl">${r.nFail}</b>` : `<span class="faint">0</span>`}${r.nOpen ? ` <span class="small" data-tip="${r.nOpen} command(s) with no end recorded">+${r.nOpen}?</span>` : ""}</td><td${shade("model", r.nModel)}>${r.nModel}</td></tr>`;
  }
  h += `</tbody><tfoot><tr><td></td><td></td><td class="pb"><div class="pax"><span class="p50l" style="left:${p50x}%">wall p50 ${fmtS(p50)}</span></div></td><td colspan="${aft ? 10 : 9}"></td></tr></tfoot></table></div>`;
  if (pages > 1) h += `<div class="sbx-pager" style="display:flex;gap:8px;align-items:center;margin-top:6px"><button class="sbx-pg" data-p="${SBV.page - 1}" ${SBV.page > 0 ? "" : "disabled"}>‹ previous</button><span class="small">rollouts <b>${SBV.page * SB_PAGE + 1}–${SBV.page * SB_PAGE + shown.length}</b> of ${list.length} · page ${SBV.page + 1} of ${pages}</span><button class="sbx-pg" data-p="${SBV.page + 1}" ${SBV.page < pages - 1 ? "" : "disabled"}>next ›</button></div>`;
  h += `<div class="legend sbx-leg"><b>Phase</b>${SB_PH.map((p) => `<span><i style="background:var(--ph-${p})"></i>${SB_PH_LABEL[p]}</span>`).join("")}${H.waited ? `<span><i class="hw"></i>waiting for a start slot</span>` : ""}<span><i style="background:var(--slow-bg);border:1px solid var(--line)"></i>at or above the run's p90</span><span>${lv.map(([l]) => LEVEL_ICON[l] || "·").join(" ")} capture level, hover a chip above</span></div>`;
  h += sbxCommands();
  // the details read the tables: when opened, then the list again with them open
  h += `<details class="sbx-det"${SBV.det ? " open" : ""}><summary>Details: start breakdown, programs, host calls${alive ? ", left running" : ""}</summary>${X.lite ? `<p class="small">Loading…</p>` : sbxDetails()}</details>`;
  h += `</div>`;
  el.innerHTML = h;
  tipify(el);
  $$("tr[data-ro]", el).forEach((tr) => { tr.onclick = () => sbxOpen(+tr.dataset.ro); tr.onkeydown = (e) => { if (e.key === "Enter") sbxOpen(+tr.dataset.ro); }; });
  $$("tr[data-c]", el).forEach((tr) => (tr.onclick = () => sbxOpen(+tr.dataset.r, +tr.dataset.c)));
  $$(".sbx-sort", el).forEach((t) => (t.onclick = () => { if (SBV.sort === t.dataset.s) SBV.desc = !SBV.desc; else { SBV.sort = t.dataset.s; SBV.desc = t.dataset.s !== "id"; } SBV.page = 0; sbxAll(el); $(`.sbx-sort[data-s="${t.dataset.s}"]`, el)?.focus(); }));
  $$(".sbx-lvlb", el).forEach((b) => (b.onclick = () => { SBV.lvl = SBV.lvl === b.dataset.l ? null : b.dataset.l; SBV.page = 0; sbxAll(el); }));
  const cl = $(".sbx-clear", el); if (cl) cl.onclick = () => { SBV.lvl = null; SBV.at = null; SBV.page = 0; sbxAll(el); };
  $$(".sbx-pg", el).forEach((b) => (b.onclick = () => { SBV.page = +b.dataset.p; sbxAll(el); }));
  const det = $(".sbx-det", el);
  det.ontoggle = () => { SBV.det = det.open; if (det.open && X.lite) need("sbx").then(() => { if (det.isConnected && det.open && !R.sbx.lite) sbxAll(el); }); };
  $$("a[data-ro]", el).forEach((a) => (a.onclick = (e) => { e.preventDefault(); sbxOpen(+a.dataset.ro); }));
  srvWire(el);
}
function sbxCapNote() {
  const cap = sbCap(); if (!cap.envs && !cap.starts) return "";
  const waited = sbHead().waited;
  return `<span class="chip">${cap.envs ? (cap.several ? esc(cap.envsTxt) : `MAX_CONCURRENT_ENVS <b>${cap.envs}</b>`) : ""}${cap.envs && cap.starts ? " · " : ""}${cap.starts ? esc(cap.startsTxt) : ""}${waited ? ` · <b>${waited}</b> waited for a start slot` : ""}</span>`;
}
const fmtAxis = (t, step) => (step >= 1 ? t.toFixed(0) : t.toFixed(Math.min(3, Math.ceil(-Math.log10(step) - 1e-9)))) + " s";
// one rollout's phases at their real places on [r.base, r.base + mx], as positioned spans (no layout math in JS)
function sbxPhaseBar(r, mx) {
  const e = r.ext, L = (t) => (100 * (t - r.base)) / mx;
  let h = `<div class="pbar"><i class="wl" style="left:${L(r.t0)}%;width:${Math.max(0.2, L(r.t1) - L(r.t0))}%"></i>`;
  const sw = r.sw || 0;
  if (sw > 0.01) h += `<i class="hw" style="left:${L(r.ask)}%;width:${Math.max(0.3, (100 * sw) / mx)}%" data-tip="waiting for a start slot: ${fmtS(sw)}"></i>`;
  for (const p of SB_PH) {
    if (!e[p]) continue;
    const a = Math.max(e[p][0], (r.ask ?? -Infinity) + sw), w = L(e[p][1]) - L(a);
    h += `<i style="left:${L(a)}%;width:${Math.max(0.35, w)}%;background:var(--ph-${p})" data-tip="${SB_PH_LABEL[p]}: ${fmtS(e[p][1] - a)} (+${fmtS(a - r.base)} → +${fmtS(e[p][1] - r.base)})">${p === "agent" && w > 9 ? `<em>${fmtS(e[p][1] - e[p][0])}</em>` : ""}</i>`;
  }
  return h + `</div>`;
}
// where sandbox time goes: one bar, mean seconds per rollout by phase (r.ph, so the parts add up to the mean wall)
function sbxWhere(ros) {
  const n = ros.length, m = (f) => ros.reduce((a, r) => a + f(r), 0) / n, wall = m((r) => r.wall);
  const seg = [["wait", "waiting for a start slot", "var(--muted)", true], ...SB_PH.map((p) => [p, SB_PH_LABEL[p], `var(--ph-${p})`]), ["out", "outside any phase", "var(--soft)"]]
    .map(([k, l, c, hat]) => ({ k, l, c, hat, v: m((r) => r.ph[k]) })).filter((s) => s.v > 0.0005 && (s.k !== "out" || s.v > 0.01 * wall));
  const tot = seg.reduce((a, s) => a + s.v, 0);
  let h = `<h3 class="sbx-h">Where sandbox time goes <span class="small">mean per rollout, ${fmtS(wall)} of wall time each</span></h3><div class="sbx-where">${seg.map((s) => {
    const f = s.v / tot, lbl = `${s.l} ${fmtS(s.v)}`;
    return `<i style="flex:${s.v};background:${s.hat ? "" : s.c}" class="${s.hat ? "hw" : ""}" data-tip="${esc(s.l)}: ${fmtS(s.v)} per rollout, ${pct(f, 1)} of rollout wall time">${f > 0.13 ? `<em>${esc(lbl)}</em>` : f > 0.07 ? `<em>${fmtS(s.v)}</em>` : ""}</i>`;
  }).join("")}</div><div class="legend sbx-leg">${seg.map((s) => `<span><i class="${s.hat ? "hw" : ""}" style="background:${s.hat ? "" : s.c}"></i>${s.l} <b class="mono">${fmtS(s.v)}</b> <span class="faint">${pct(s.v / tot, s.v / tot < 0.1 ? 1 : 0)}</span></span>`).join("")}</div>`;
  // inside the agent run, as One rollout splits it (sbTrack): model calls, tool commands, the agent's own time
  const tks = ros.map((r) => (r.tot !== undefined ? r.tot && { tot: r.tot } : sbTrack(r))).filter(Boolean), split = tks.filter((T) => T.tot.tools != null), use = split.length ? split : tks;
  if (use.length) {
    const mm = (k) => use.reduce((a, T) => a + T.tot[k], 0) / use.length;
    const of = use.length < n ? ` over the ${use.length} of ${n} rollouts with ${split.length ? "inside records" : "an agent run"}` : "";
    h += `<p class="small sbx-agent"><b>The agent run phase, split</b> (${fmtS(mm("win"))} on average${of}): <i class="kd" style="background:var(--k-model)"></i>model calls <b class="mono" data-part="model" data-s="${mm("model")}">${fmtS(mm("model"))}</b>`
      + (split.length ? ` · <i class="kd" style="background:var(--k-cmd)"></i>${R.sbx.hostCmds ? "exec calls into the box (seen from outside)" : "tool commands"} <b class="mono" data-part="tools" data-s="${mm("tools")}">${fmtS(mm("tools"))}</b> · <i class="kd hw-own"></i>agent's own time <b class="mono" data-part="own" data-s="${mm("own")}">${fmtS(mm("own"))}</b> (${sbOwnParts({ startup: mm("startup"), between: mm("between"), wrapup: mm("wrapup"), noend: mm("noend") })})`
        : ` · no model call in flight <b class="mono" data-part="own" data-s="${mm("own")}">${fmtS(mm("own"))}</b> (no inside records, so tool commands and the agent's own time are not split)`) + `.</p>`;
  }
  return h;
}
// run-wide: the commands that never ended, the longest ones, and the ones that exited non-zero (did a tool hang?)
function sbxCommands() {
  const X = R.sbx, C = X.C; if (!C) return `<h3 class="sbx-h">Commands</h3><p class="small">No command was recorded inside any sandbox: ${sbHead().all_host ? "the in-box kit was not installed (level host), so only the host's calls to each sandbox are known" : "the sandboxes reported none"}.${X.hostCmds ? " Each rollout's exec calls count as its commands, seen from outside the box: the cmds column above, One rollout's lane and turns, and Details below by name." : ""}</p>`;
  const roOf = (c) => X.ros.find((r) => r.gs.includes(C.sb[c]));
  const wall = sbWall;
  const cpu = (c) => { const w = wall(c), u = C.u[c] != null || C.s[c] != null ? (C.u[c] || 0) + (C.s[c] || 0) : null; return w && u != null ? pct(clamp(u / w, 0, 9.99)) : "–"; };
  const ids = C.sb.map((_, i) => i);
  const open = ids.filter((c) => C.t1[c] == null).sort((a, b) => C.t0[a] - C.t0[b]).slice(0, 12);
  const longest = ids.filter((c) => !C.run[c] && C.t1[c] != null).sort((a, b) => wall(b) - wall(a)).slice(0, 10);
  const byFail = new Map();
  for (const c of ids) if (sbFail(c)) { const k = `${C.name[c]}\u0001${C.rc[c]}`; if (!byFail.has(k)) byFail.set(k, []); byFail.get(k).push(c); }
  const fails = [...byFail.values()].sort((a, b) => b.length - a.length).slice(0, 10);
  const row = (c, note, extra = "") => { const r = roOf(c); return `<tr ${r ? `data-r="${r.id}" data-c="${c}"` : ""}><td class="mono">${esc(C.name[c])}${C.run[c] ? ' <span class="small">the agent run</span>' : ""}</td><td class="mono">${r ? r.id : "–"}</td><td class="n">${wall(c) == null ? "–" : sbWallTxt(c)}</td><td class="n">${cpu(c)}</td><td class="n">${sbRcCell(c)}</td><td class="small">${note}${extra}</td></tr>`; };
  const grp = (t) => `<tr class="grp"><td colspan="6">${t}</td></tr>`;
  let h = `<h3 class="sbx-h">Long, open and failed commands <span class="small">across the run: did a tool hang? Click a row to open its rollout with the command selected.</span></h3><div class="sbx-scroll"><table class="ttab sbx-cmds"><thead><tr><th>Command</th><th>Rollout</th><th class="n">wall</th><th class="n">CPU</th><th class="n">exit</th><th>Note</th></tr></thead><tbody>`;
  if (open.length) h += grp(`No end recorded (${C.t1.filter((t) => t == null).length})`) + open.map((c) => row(c, "no end recorded: still running when the sandbox stopped, killed, or it replaced its shell")).join("");
  h += grp(`Longest single commands`) + longest.map((c) => { const u = X.usual.get(C.name[c]), sl = sbSlow(C.name[c], wall(c)); return row(c, sl ? `▲ ${sl.toFixed(1)}× the usual ${esc(C.name[c])} here (p50 ${fmtS(u.p50)} of ${u.n})` : ""); }).join("");
  if (fails.length) h += grp(`Exit code ≠ 0, by program`) + fails.map((cs) => row(cs[0], `${cs.length} time${cs.length === 1 ? "" : "s"}, in ${new Set(cs.map((c) => C.sb[c])).size} of ${X.ros.length} rollouts`)).join("");
  return h + `</tbody></table></div>`;
}
// collapsed: the start breakdown, commands by program, host calls by name, sandboxes left running
function sbxDetails() {
  const X = R.sbx, S = X.S, n = S.sb.length, ready = [];
  for (let i = 0; i < n; i++) if (S.ready_s[i] != null) ready.push(i);
  let h = "";
  const why = countBy(S.level.map((l, i) => (S.why[i] ? `${l}: ${S.why[i]}` : null)).filter(Boolean));
  if (Object.keys(why).length) h += `<p class="small">Why the capture level is not <b>full</b>: ${Object.entries(why).map(([k, v]) => `${esc(k)} (${v} sandbox${v === 1 ? "" : "es"})`).join("; ")}.</p>`;
  if (ready.length) {
    const v = ready.map((i) => S.ready_s[i]), p50 = quant(v, 0.5), p90 = quant(v, 0.9);
    const parts = [["start_wait", "waiting for a start slot"], ["ask_box", "box process starting"], ["box_healthy", "bootstrap until it answered"], ["start", "starting (not split)"], ["up_setup", "agent install"], ["setup_agent", "install done → agent start"]];
    const val = (k, i) => (k === "start" ? (S.ask_box[i] == null ? Math.max(0, (S.ask_up[i] ?? 0) - (S.start_wait[i] || 0)) : 0) : k === "ask_box" && S.ask_box[i] != null ? Math.max(0, S.ask_box[i] - (S.start_wait[i] || 0)) : S[k][i] || 0);
    const buckets = [["up to p50", ready.filter((i) => S.ready_s[i] <= p50)], ["p50 to p90", ready.filter((i) => S.ready_s[i] > p50 && S.ready_s[i] <= p90)], ["slowest tenth", ready.filter((i) => S.ready_s[i] > p90)]].filter((x) => x[1].length);
    const used = parts.filter(([k]) => ready.some((i) => val(k, i) > 0));
    h += `<h4 class="th">Becoming ready <span class="small">asked for → ready for the agent, ${ready.length} sandboxes: p50 <b>${fmtS(p50)}</b>, p90 <b>${fmtS(p90)}</b>, max <b>${fmtS(arrMax(v))}</b>; ${S.cold.filter(Boolean).length} cold (the first start of an image in this run)</span></h4>`
      + `<div class="sbx-scroll"><table class="ttab"><thead><tr><th>Bucket</th><th class="n">Sandboxes</th><th class="n">Cold</th><th class="n">Mean</th>${used.map(([, l]) => `<th class="n">${l}</th>`).join("")}</tr></thead><tbody>${buckets.map(([lb, ids]) => {
        const m = (k) => ids.reduce((s, i) => s + val(k, i), 0) / ids.length;
        return `<tr><td class="nowrap">${lb}</td><td class="n">${ids.length}</td><td class="n">${ids.filter((i) => S.cold[i]).length}</td><td class="n">${fmtS(ids.reduce((s, i) => s + S.ready_s[i], 0) / ids.length)}</td>${used.map(([k]) => `<td class="n">${fmtS(m(k))}</td>`).join("")}</tr>`;
      }).join("")}</tbody></table></div>`;
    const imgs = [...new Set(S.image.filter((x) => x != null))], [imgRows, imgBar] = pgRows("sb-img", imgs);
    if (imgs.length) h += `<div class="sbx-scroll"><table class="ttab" style="margin-top:6px"><thead><tr><th>Image (hash)</th><th class="n">Starts</th><th class="n">Cold</th><th class="n">Ready p50</th><th class="n">Ready p90</th><th class="n">Failed</th></tr></thead><tbody>${imgRows.map((im) => {
      const ids = S.sb.map((_, i) => i).filter((i) => S.image[i] === im), rv = ids.map((i) => S.ready_s[i]).filter((x) => x != null), bad = ids.filter((i) => S.ok[i] === false).length;
      return `<tr><td class="mono">${esc(im)}</td><td class="n">${ids.length}</td><td class="n">${ids.filter((i) => S.cold[i]).length}</td><td class="n">${fmtS(quant(rv, 0.5))}</td><td class="n">${fmtS(quant(rv, 0.9))}</td><td class="n">${bad ? `<b class="fl">${bad}</b>` : 0}</td></tr>`;
    }).join("")}</tbody></table></div>${imgBar}`;
  }
  // programs: self time = wall minus the wall of the commands it started, so a bash that waits on its sleep is not counted twice
  const C = X.C;
  if (C) {
    const by = new Map();
    for (let i = 0; i < C.sb.length; i++) {
      if (C.run[i]) continue;
      const nm = C.name[i]; if (!by.has(nm)) by.set(nm, { n: 0, fail: 0, rc: 0, wall: [], self: 0, cpu: 0, cw: 0 });
      const b = by.get(nm), w = sbWall(i);
      b.n++; if (sbFail(i)) b.fail++; if (C.rc[i] != null) b.rc++;
      if (w != null) {
        b.wall.push(w);
        b.self += Math.max(0, w - (X.kids.get(i) || []).reduce((a, k) => a + (sbWall(k) ?? 0), 0));
        if (C.u[i] != null || C.s[i] != null) { b.cpu += (C.u[i] || 0) + (C.s[i] || 0); b.cw += w; }
      }
    }
    const [rows, bar] = pgRows("sb-prog", [...by.entries()].sort((x, y) => y[1].self - x[1].self));
    h += `<h4 class="th">Programs <span class="small">every command the agent ran, by program, ${fmtI(C.sb.length)} commands. Self time leaves out the commands a command started. CPU = on-CPU time over wall time.</span></h4><div class="sbx-scroll"><table class="ttab"><thead><tr><th>Program</th><th class="n">Calls</th><th class="n">Exit ≠ 0</th><th class="n">Wall p50</th><th class="n">Wall p90</th><th class="n">Longest</th><th class="n">Self time</th><th class="n">CPU</th></tr></thead><tbody>${rows.map(([nm, b]) =>
      `<tr><td class="mono">${esc(nm)}</td><td class="n">${fmtI(b.n)}</td><td class="n">${b.fail ? `<b class="fl">${b.fail}</b>` : b.rc ? 0 : "–"}</td><td class="n">${fmtS(quant(b.wall, 0.5))}</td><td class="n">${fmtS(quant(b.wall, 0.9))}</td><td class="n">${b.wall.length ? fmtS(arrMax(b.wall)) : "–"}</td><td class="n">${fmtS(b.self)}</td><td class="n">${b.cw > 0 ? pct(b.cpu / b.cw) : "–"}</td></tr>`).join("")}</tbody></table></div>${bar}`;
  }
  // host calls into the sandboxes, by name
  if (R.tl) {
    const { T, A } = R.tl, by = new Map();
    for (const js of X.calls.values()) for (const j of js) { const nm = T.names[T.name[j]]; if (!by.has(nm)) by.set(nm, { w: [], q: [], fail: 0 }); const b = by.get(nm); b.w.push(T.t1[j] - T.t0[j]); b.q.push(T.t0[j] - T.tq[j]); if (!T.ok[j] || (A(j).rc ?? 0) !== 0) b.fail++; }
    const [rows, bar] = pgRows("sb-host", [...by.entries()].sort((x, y) => y[1].w.reduce((a, v) => a + v, 0) - x[1].w.reduce((a, v) => a + v, 0)));
    h += `<h4 class="th">Host calls into the sandboxes <span class="small">the host's calls (start, exec, upload, stop), from the OpenEnv server or the harness, by name</span></h4><div class="sbx-scroll"><table class="ttab"><thead><tr><th>Call</th><th class="n">Calls</th><th class="n">Failed</th><th class="n">p50</th><th class="n">p90</th><th class="n">Longest</th><th class="n">Waited, longest</th></tr></thead><tbody>${rows.map(([nm, b]) =>
      `<tr><td class="mono">${esc(nm === "exec ?" ? "exec (unnamed)" : nm)}</td><td class="n">${fmtI(b.w.length)}</td><td class="n">${b.fail ? `<b class="fl">${b.fail}</b>` : 0}</td><td class="n">${fmtS(quant(b.w, 0.5))}</td><td class="n">${fmtS(quant(b.w, 0.9))}</td><td class="n">${fmtS(arrMax(b.w))}</td><td class="n">${fmtS(arrMax(b.q))}</td></tr>`).join("")}</tbody></table></div>${bar}`;
  }
  const alive = S.sb.map((_, i) => i).filter((i) => S.alive_at_end[i]), [aliveRows, aliveBar] = pgRows("sb-alive", alive);
  if (alive.length) h += `<h4 class="th">Left running <span class="small">no stop recorded when the capture ended (still running, or the OpenEnv server died with them)</span></h4><div class="sbx-scroll"><table class="ttab"><thead><tr><th>Sandbox</th><th>Rollout</th><th>Backend</th><th class="n">Asked at</th><th class="n">Age at the end</th><th class="n">Last inside record</th><th>Level</th></tr></thead><tbody>${aliveRows.map((i) =>
    `<tr><td>${S.sb[i]}</td><td>${S.ro[i] >= 0 && R.sbx.byRo.has(S.ro[i]) ? `<a href="#" data-ro="${S.ro[i]}">${S.ro[i]}</a>` : "–"}</td><td>${esc(S.backend[i] || "?")}</td><td class="n">${fmtS(S.t_ask[i])}</td><td class="n">${fmtS(R.T - (S.t_ask[i] ?? R.T))}</td><td class="n">${S.t_last_pull[i] != null ? fmtS(S.t_last_pull[i]) : "–"}</td><td class="small">${esc(S.level[i])}${S.why[i] ? ": " + esc(S.why[i]) : ""}</td></tr>`).join("")}</tbody></table></div>${aliveBar}`;
  return h;
}
function countBy(arr) { const o = {}; for (const x of arr) o[x] = (o[x] || 0) + 1; return o; }

// ---------------------------------------------------------------- one rollout: rows of the waterfall
// row: {id, depth, kind, label, note, t0, t1, children, open, sel, ...}; kinds: life, phase, host, ticks, state, cmd, proc, model
function sbSlow(key, wall) { const u = R.sbx.usual.get(key); return u && u.n >= 4 && wall != null && wall > 0.1 && wall > 2 * u.p50 ? wall / u.p50 : null; }
// the waterfall's rows: per sandbox of the rollout (of each agent's lane, in lane order), then numbered in order
function sbRows(r) {
  const rows = r.lanes ? r.lanes.flatMap((l) => l.gs.map((g) => sbBoxRows(l, g))) : r.gs.map((g) => sbBoxRows(r, g));
  let id = 0; const num = (x) => { x.id = id++; x.children.forEach(num); }; rows.forEach(num);
  return rows;
}
function sbBoxRows(r, g) {
  const X = R.sbx, S = X.S, C = X.C, P = X.P, tl = R.tl, T = tl?.T, A = tl?.A;
  const mk = (o) => ({ id: 0, depth: 0, children: [], open: true, ln: r.ln, ...o });
  const i = X.row.get(g), ext = X.ext.get(g) || {}, calls = (X.calls.get(g) || []).slice().sort((a, b) => T.tq[a] - T.tq[b]);
  const life0 = S.t_ask[i] ?? r.base, life1 = S.t_down1[i] ?? r.end, durs = S.clk[i] === "dur";
  const life = mk({ kind: "life", label: `sandbox ${g}${r.name ? ` · ${r.name}` : ""}`, note: `${S.backend[i] || "?"} · ${S.level[i]}`, t0: life0, t1: life1, g, sel: { type: "all", g } });
  const cm = X.all.get(g) || [], run = C ? cm.find((c) => C.run[c]) : null;
  const phs = SB_PH.filter((p) => ext[p]);
  // the phase a span belongs to: the one holding its middle, else the nearest
  const phaseOf = (a, b) => { const m = (a + b) / 2; let best = null, bd = Infinity; for (const p of phs) { const e = ext[p], d = m < e[0] ? e[0] - m : m > e[1] ? m - e[1] : 0; if (d < bd) { bd = d; best = p; } } return best; };
  const procRow = (p, note) => {
    const t0 = P.t0[p], t1 = P.t1[p], w = t0 != null && t1 != null ? t1 - t0 : null, cpu = P.u[p] != null ? (P.u[p] || 0) + (P.s[p] || 0) : null;
    return mk({ kind: "proc", label: P.comm[p] || "?", note: `${P.agent[p] ? "the agent · " : ""}pid ${P.pid[p]}${note ? " · " + note : ""}`, t0, t1, t1hi: P.t1_hi[p], open: false, cpu: w && cpu != null ? cpu / Math.max(1e-6, w) : null, sel: { type: "proc", p } });
  };
  const cmdRow = (c, d) => {
    const w = C.t1[c] != null ? C.t1[c] - C.t0[c] : null, cpu = C.u[c] != null || C.s[c] != null ? (C.u[c] || 0) + (C.s[c] || 0) : null;
    const row = mk({ kind: "cmd", label: C.name[c], t0: C.t0[c], t1: C.t1[c], t1hi: C.t1_hi[c], dur: sbWall(c), rcUnk: sbRcUnk(c), open: !!C.run[c] || (w != null && w >= 0.5), cpu: w && cpu != null ? cpu / Math.max(1e-6, w) : null, rc: C.rc[c], fail: sbFail(c), noEnd: C.t1[c] == null, durs, slow: C.run[c] ? null : sbSlow(C.name[c], sbWall(c)), sel: { type: "cmd", c } });
    for (const p of X.procs.get(c) || []) row.children.push(procRow(p, ""));
    if (d < 64) for (const k of (X.kids.get(c) || []).slice().sort((a, b) => C.t0[a] - C.t0[b])) row.children.push(cmdRow(k, d + 1));
    return row;
  };
  const hostRow = (j) => { const nm = T.names[T.name[j]], a = A(j), w = T.t1[j] - T.t0[j]; return mk({ kind: "host", label: nm === "exec ?" ? "exec (unnamed)" : nm, note: "host call", t0: T.t0[j], tq: T.tq[j], t1: T.t1[j], rc: a.rc ?? null, fail: !T.ok[j] || (a.rc ?? 0) !== 0, slow: sbSlow("host:" + nm, w), sel: { type: "host", j } }); };
  const gen = g === r.gs[0] ? r.gen : [];   // an agent's model calls go under its first sandbox
  const modelRow = gen.length ? mk({ kind: "model", label: "model calls", note: `${gen.length / 2} call${gen.length === 2 ? "" : "s"}`, t0: gen[0], t1: gen[gen.length - 1], gen, dur: r.modelS, sel: { type: "model" } }) : null;
  let modelPlaced = false;
  const loose = (X.loose.get(g) || []).slice(), roots = (X.cmds.get(g) || []).filter((c) => c !== run);
  // the agent run goes under the agent phase, else under the phase it overlaps (with no phase at all: under the sandbox)
  const runPh = run == null ? null : ext.agent ? "agent" : phaseOf(C.t0[run], C.t1[run] ?? C.t0[run]);
  for (const ph of phs) {
    // its wall: its seconds in the rollout's wall cut (r.ph), as in All rollouts' columns (start with its wait for a slot)
    const e = ext[ph], pr = mk({ kind: "phase", ph, label: SB_PH_LABEL[ph], t0: e[0], t1: e[1], dur: r.ph[ph] + (ph === "start" ? r.ph.wait : 0), g, sel: { type: "span", a: e[0], b: e[1] } });
    life.children.push(pr);
    // the host exec that ran the agent is the agent run command's own row
    const mine = calls.filter((j) => A(j).phase === ph && !(run != null && T.names[T.name[j]] === "exec " + C.name[run]));
    const small = mine.filter((j) => T.t1[j] - T.tq[j] < 0.3);
    for (const j of mine) if (small.length < 2 || !small.includes(j)) pr.children.push(hostRow(j));
    if (small.length >= 2) {
      const sum = small.reduce((s, j) => s + (T.t1[j] - T.t0[j]), 0), bad = small.filter((j) => !T.ok[j] || (A(j).rc ?? 0) !== 0).length;
      pr.children.push(mk({ kind: "ticks", label: `${small.length} short host calls`, note: `each under 0.3 s, ${fmtS(sum)} in all`, t0: arrMin(small.map((j) => T.tq[j])), t1: arrMax(small.map((j) => T.t1[j])), dur: sum, ticks: small, failIn: bad, sel: { type: "ticks", js: small } }));
    }
    if (ph === runPh) { const rr = cmdRow(run, 0); rr.note = "the agent process"; if (rr.children.length > 40) rr.open = false; pr.children.push(rr); }
    if (ph === "agent" && modelRow) { pr.children.push(modelRow); modelPlaced = true; }
    for (const c of roots) if (phaseOf(C.t0[c], C.t1[c] ?? C.t0[c]) === ph) pr.children.push(cmdRow(c, 0));
    // processes outside the agent's commands go under the phase they overlap most; whole-life ones (the box's init and
    // its exec server) under start
    for (const p of loose.slice()) {
      const p0 = P.t0[p] ?? life0, p1 = P.t1[p] ?? life1, whole = p1 - p0 > 0.6 * (life1 - life0);
      const best = whole && ext.start ? "start" : phaseOf(p0, p1);
      if (best !== ph) continue;
      pr.children.push(procRow(p, whole ? "in the box, whole life" : "in the box")); loose.splice(loose.indexOf(p), 1);
    }
    const rank = { model: 2 };
    pr.children.sort((x, y) => (rank[x.kind] ?? 1) - (rank[y.kind] ?? 1) || (x.kind === "proc") - (y.kind === "proc") || (x.t0 ?? 0) - (y.t0 ?? 0));
  }
  if (!phs.length) { if (run != null) life.children.push(cmdRow(run, 0)); for (const c of roots) life.children.push(cmdRow(c, 0)); for (const p of loose) life.children.push(procRow(p, "in the box")); }
  if (modelRow && !modelPlaced) life.children.push(modelRow);
  const nf = sbProcsFolded(g); if (nf) life.children.push(mk({ kind: "note", label: `${nf} shorter processes folded by name`, note: "the bundle keeps the 64 longest per sandbox", sel: null }));
  const bubble = (row) => { let f = row.kind === "ticks" ? row.failIn || 0 : row.fail ? 1 : 0; for (const c of row.children) f += bubble(c); if (row.kind !== "ticks") row.failIn = f - (row.fail ? 1 : 0); return f; };
  bubble(life);
  return life;
}
// ---------------------------------------------------------------- one rollout: the agent's loop
// The agent run (the host's exec of the agent, asked → done) second by second: a model call in flight, else a tool
// command running (a command the agent process started), else the agent's own time. A command whose end is known to one
// poller tick ([t1, t1_hi], bash alone) counts to the middle of that tick, cut at the next model call: the agent asks
// the model again only once its command is done. So model + tools + own time = the agent run, nothing counted twice.
const sbUnion = (iv) => { const out = []; for (const [a, b] of iv.filter((x) => x[1] > x[0]).sort((x, y) => x[0] - y[0])) { const l = out[out.length - 1]; if (l && a <= l[1]) l[1] = Math.max(l[1], b); else out.push([a, b]); } return out; };
const sbLen = (u) => u.reduce((s, x) => s + x[1] - x[0], 0);
const OWN_LBL = { startup: "agent start-up", between: "agent's own time", wrapup: "agent wrap-up", noend: "no end recorded", rest: "no model call" };
const OWN_TXT = { startup: "before its first model call: the exec into the box, the agent process starting, its imports and setup",
  between: "no model call and no tool command running: the agent's own Python (parsing the reply, building the next prompt, bookkeeping)",
  wrapup: "after its last model call or command: the agent finishing and exiting",
  noend: "after its last model call or command, and the agent run has no recorded end (still running when the sandbox stopped, or cut by the end of the capture): counted to the end of the rollout",
  rest: "no model call in flight; with no inside records, tool commands and the agent's own time are not split" };
function sbTrack(r) {
  const X = R.sbx, key = r.key ?? r.id; if (X.trk.has(key)) return X.trk.get(key);
  const C = X.C, ext = r.ext, run = C ? (X.all.get(r.g) || []).find((c) => C.run[c]) : null, gen = r.gen;
  const tok = (R.rollouts.gen_tok?.[r.k] || []).map(numOnly), st = R.rollouts.gen_st?.[r.k] || [];
  // the agent-phase host calls, else the agent run command (to the rollout's end when it has none), else the model calls
  let w = ext.agent || (run != null ? [C.t0[run], C.t1[run] ?? Math.max(r.end, C.t0[run])] : gen.length ? [gen[0], gen[gen.length - 1]] : null), noEnd = !ext.agent && run != null && C.t1[run] == null;
  // an agent on the host (no command inside holds it) runs from its first model call, which comes before its calls
  if (w && run == null && gen.length) w = [Math.min(w[0], gen[0]), Math.max(w[1], gen[gen.length - 1])];
  if (!w || !(w[1] > w[0])) { X.trk.set(key, null); return null; }
  const [w0, w1] = w, cl = (t) => clamp(t, w0, w1), items = [];
  for (let q = 0; q + 1 < gen.length; q += 2) items.push({ kind: "model", n: q / 2 + 1, t0: gen[q], t1: gen[q + 1], p: tok[q] ?? null, c: tok[q + 1] ?? null, st: st[q / 2] ?? null });
  const starts = items.map((m) => m.t0), ss = starts.slice().sort((a, b) => a - b);
  // model calls starting before t (or at it, with le): a binary search, so a team's thousands of calls stay cheap
  const nBefore = (t, le) => { let lo = 0, hi = ss.length; while (lo < hi) { const m = (lo + hi) >> 1; if (ss[m] < t || (le && ss[m] === t)) lo = m + 1; else hi = m; } return lo; };
  const top = run != null ? (X.kids.get(run) || []).filter((c) => C.t0[c] != null).sort((a, b) => C.t0[a] - C.t0[b]) : null;
  const host = !top && X.hostCmds ? r.gs.flatMap(X.hostCmds).filter((j) => R.tl.A(j).phase === "agent") : null;
  for (const j of host || []) { const T = R.tl.T, nm = T.names[T.name[j]]; items.push({ kind: "cmd", host: true, j, name: nm === "exec ?" ? "exec (unnamed)" : nm.slice(5), t0: T.t0[j], t1: T.t1[j], t1r: T.t1[j], tail: null, noEnd: false, fail: sbHostFail(j) }); }
  for (const c of top || []) {
    const t0 = C.t0[c], nx = ss[nBefore(t0)] ?? Infinity, t1 = C.t1[c], hi = C.t1_hi[c];
    items.push({ kind: "cmd", c, name: C.name[c], t0, t1: t1 == null ? Math.min(nx, w1) : Math.max(t1, Math.min(sbEnd(c), nx)), t1r: t1, tail: t1 != null && hi != null && hi > t1 ? Math.min(hi, Math.max(t1, nx)) : null, noEnd: t1 == null, fail: sbFail(c) });
  }
  items.sort((a, b) => a.t0 - b.t0 || (a.kind === "model") - (b.kind === "model"));
  const turnAt = (t) => nBefore(t + 1e-9, true);
  for (const it of items) it.turn = it.kind === "model" ? it.n : turnAt(it.t0);
  const M = sbUnion(items.filter((x) => x.kind === "model").map((x) => [cl(x.t0), cl(x.t1)])), A = sbUnion(items.map((x) => [cl(x.t0), cl(x.t1)]));
  const first = arrMin(starts, Infinity), last = A.length ? A[A.length - 1][1] : -Infinity, own = [];
  let t = w0;
  for (const [a, b] of [...A, [w1, w1]]) {
    if (a > t + 1e-9) own.push({ kind: "own", sub: !top && !host ? "rest" : a <= first + 1e-9 ? "startup" : t >= last - 1e-9 ? (noEnd ? "noend" : "wrapup") : "between", t0: t, t1: a, turn: turnAt(t) });
    t = Math.max(t, b);
  }
  const model = sbLen(M), busy = sbLen(A), sub = (k) => own.filter((o) => o.sub === k).reduce((s, o) => s + o.t1 - o.t0, 0);
  const tot = { win: w1 - w0, model, tools: top || host ? busy - model : null, own: w1 - w0 - busy, startup: sub("startup"), between: sub("between"), wrapup: sub("wrapup"), noend: sub("noend") };
  const seq = [...items, ...own].sort((a, b) => a.t0 - b.t0 || (a.kind === "own") - (b.kind === "own"));
  seq.forEach((x, k) => (x.i = k));
  const T = { w0, w1, noEnd, run, items, own, seq, tot, nM: gen.length / 2, nT: top ? top.length : host ? host.length : null, nFail: top ? top.filter((c) => sbFail(c)).length : host ? host.filter((j) => sbHostFail(j)).length : null, host: !!host };
  X.trk.set(key, T);
  return T;
}
function sbFlat(rows, out = [], d = 0) { for (const r of rows) { r.vd = d; out.push(r); if (r.open) sbFlat(r.children, out, d + 1); } return out; }

// ---------------------------------------------------------------- one rollout: the view
// A rollout with several agents: the agent Turn by turn and the detail panel show (SBV.lane), and that agent's track
const sbView = () => (SBV.cur.lanes ? SBV.cur.lanes[SBV.lane] || SBV.cur.lanes[0] : SBV.cur);
function sbLane(ln) { if (!SBV.cur?.lanes || ln == null || ln === SBV.lane) return; SBV.lane = ln; SBV.track = sbTrack(sbView()); SBV.turn = null; SBV.trange = null; }
function sbxRollout(el) {
  const X = R.sbx, S = X.S, r = SBV.cur, i = r.i;
  if (!SBV.rows) {
    SBV.rows = sbRows(r);
    const all = []; const walk = (rows, anc) => { for (const x of rows) { x.anc = anc; all.push(x); walk(x.children, [...anc, x]); } }; walk(SBV.rows, []);
    SBV.allRows = all;
    let sel = null;
    if (SBV.pend != null) { sel = all.find((x) => x.kind === "cmd" && x.sel.c === SBV.pend); if (sel) for (const a of sel.anc) a.open = true; }
    SBV.sel = sel || all.find((x) => x.kind === "cmd" && X.C.run[x.sel.c]) || all[0]; SBV.pend = null;
    SBV.lane = SBV.sel?.ln ?? 0;
  }
  const RT = sbTrack(r);   // the whole rollout's: the headline counts every agent's calls on one clock
  SBV.track = r.lanes ? sbTrack(sbView()) : RT;
  const list = sbxList(), pos = list.findIndex((x) => x.id === r.id);
  const nCmd = r.nCmd, ro = R.rollouts, T = RT, many = !!r.lanes;
  el.innerHTML = `<div class="sbx">
    <div class="sbx-nav"><button class="sbx-back">← All rollouts</button><span class="seg"><button class="sbx-prev" ${pos > 0 ? "" : "disabled"} title="the rollout before this one in the list's order">‹ previous</button><button class="sbx-next" ${pos >= 0 && pos < list.length - 1 ? "" : "disabled"} title="the rollout after this one in the list's order">next ›</button></span>${pos >= 0 ? `<span class="small">${pos + 1} of ${list.length} in the list, sorted by ${SBV.sort}</span>` : ""}<span class="grow"></span><button class="sbx-tl">Show on the timeline</button></div>
    <div class="sbx-head"><h3>Rollout ${r.id} <span class="mono">· ${fmtS(r.wall)}</span></h3>${lvlChip(r.level)}<span class="small">trial ${esc(r.trial || "?")} · ${many ? `${r.lanes.length} agents, ${r.gs.length} sandboxes` : r.gs.length > 1 ? `${r.gs.length} sandboxes` : `sandbox ${r.g}`} (${esc(S.backend[i] || "?")}) · ${sbTeam(r) ? "" : `${r.nModel} model call${r.nModel === 1 ? "" : "s"} · `}${X.hostCmds ? `${nCmd} exec call${nCmd === 1 ? "" : "s"} into the box (commands seen from outside)${T?.nT != null ? `, ${T.nT} of them in the agent run` : ""}` : `${nCmd ?? 0} command${nCmd === 1 ? "" : "s"} inside the box${T?.nT != null ? `, ${T.nT} of them tool commands the agent ran` : ""}`}${r.nFail ? `, <b class="fl">${r.nFail} exit ≠ 0</b>` : ""}${r.nOpen ? `, ${r.nOpen} with no end` : ""} · starts ${fmtS(r.t0)} into the run${ro.join?.[r.k] === "time" ? " · joined to its trial by time" : ""}${S.clk[i] === "dur" ? ` · <b>positions inside are approximate</b> (durations only)` : ""}</span></div>
    ${sbxSplit(r, T)}${many && !sbTeam(r) ? sbxAgents(r) : ""}
    <div${sbTeam(r) ? ' hidden' : ""}><h3 class="sbx-h">${many ? "The agents, one lane each" : "The agent run on one lane"} <span class="small">${T ? `the axis is seconds into the rollout: <i class="kd" style="background:var(--k-model)"></i>waiting on the model · <i class="kd" style="background:var(--k-cmd)"></i>${T.host ? "an exec call into the box (seen from outside)" : "a tool command running in the box"} · <i class="kd hw-own"></i>the agent's own time. Hover a segment for its details, click it for its CPU stacks below; ←/→ step through them.` : ""}</span></h3>
    ${T ? `<div class="sbx-zoom"><span class="seg"><button data-tz="agent" aria-pressed="${SBV.tz === "agent"}">Agent run</button><button data-tz="all" aria-pressed="${SBV.tz === "all"}">Whole rollout</button></span></div>` : ""}
    <div class="trkwrap" id="sbt"></div>
    ${T ? `<div class="legend sbx-leg"><span><i style="background:var(--k-model)"></i>model call (T3 = turn 3)</span><span><i style="background:var(--k-cmd)"></i>tool command</span><span><i style="background:var(--fail)"></i>exit code ≠ 0</span>${T.items.some((i) => i.kind === "cmd" && i.t1r != null && (i.t1 > i.t1r + 1e-6 || i.tail != null)) ? `<span><i style="background:var(--k-cmd);opacity:.3"></i>end known to one poller tick (bash alone)</span>` : ""}<span><i class="hw-own"></i>agent's own time</span><span>a run of the same command under one label: <b class="mono">echo ×5</b></span></div>` : ""}
    <section id="sbd" class="sbx-detail"></section>
    <div id="sbturns"></div></div>
    <div id="sbwd" class="sbx-sec"><h3 class="sbx-h">Processes and host calls <span class="small">the whole rollout, phase by phase: the host's calls into the sandbox, every command and process inside, with CPU and exit codes. The axis is seconds into the rollout.</span></h3>
    ${sbxHostSummary()}
    <div class="sbx-zoom"><span class="seg"><button data-z="all" aria-pressed="${!SBV.range}">Whole rollout</button>${r.ext.agent ? `<button data-z="agent">Agent run</button>` : ""}</span><span class="small">${SBV.range ? `showing +${fmtS(SBV.range[0] - r.base)} → +${fmtS(SBV.range[1] - r.base)} · ` : ""}drag across the time track to zoom in, double-click it to reset · click a row for its details and CPU stacks, its ▸ to fold</span></div>
    <div class="wfwrap" id="sbw"></div>
    <div class="legend sbx-leg" id="sbw-leg"></div></div></div>`;
  $(".sbx-back", el).onclick = () => { if (pos >= 0) SBV.page = Math.floor(pos / SB_PAGE); sbxShow("all", false); };   // back to the page that holds this rollout
  const go = (q) => { if (list[q]) sbxOpen(list[q].id); };
  $(".sbx-prev", el).onclick = () => go(pos - 1);
  $(".sbx-next", el).onclick = () => go(pos + 1);
  $(".sbx-tl", el).onclick = () => { TOOLS.pin = { tq: r.base, t0: r.t0, t1: r.end, ro: r.id }; const pad = Math.max(2, (r.end - r.base) * 0.3); setView(r.base - pad, r.end + pad, true); $("#tlcard").scrollIntoView({ block: "start" }); };
  $$(".sbx-zoom button[data-z]", el).forEach((b) => (b.onclick = () => { const e = r.ext.agent; SBV.range = b.dataset.z === "agent" && e ? [e[0] - (e[1] - e[0]) * 0.02, e[1] + (e[1] - e[0]) * 0.02] : null; sbxRollout(el); }));
  $$(".sbx-zoom button[data-tz]", el).forEach((b) => (b.onclick = () => { SBV.tz = b.dataset.tz; $$(".sbx-zoom button[data-tz]", el).forEach((x) => x.setAttribute("aria-pressed", String(x === b))); sbxTrack(); }));
  $$(".sbx-agents tr[data-ln]", el).forEach((tr) => (tr.onclick = () => { sbLane(+tr.dataset.ln); $$(".sbx-agents tr", el).forEach((x) => x.classList.toggle("cur", x === tr)); sbxTrack(); sbxDetail(); sbxTurns(); }));
  tipify(el);
  sbFitLabels(el);
  sbxTrack();
  sbxWaterfall();
  sbxDetail();
  sbxTurns();
}
// stacked-bar labels: the long one if it fits, else the short one, else none (the legend under the bar has every value)
function sbFitLabels(el) {
  for (const em of $$(".sbx-bar em", el)) {
    const box = em.parentElement.clientWidth;
    if (em.scrollWidth <= box) continue;
    const fit = [em.dataset.mid, em.dataset.short].find((s) => { if (!s) return false; em.textContent = s; return em.scrollWidth <= box; });
    if (!fit) em.remove();
  }
}
// the rollout's wall cut in time order: its sandbox's phases (the agent run is the track's window), the wait for a start
// slot, and the time before, between and after them, which is the rollout outside its sandbox. After the last phase is
// "after the sandbox stopped" only when its stop was recorded.
const SB_GAP = { wait: ["waiting for a start slot", "wait", "asked for a sandbox, waiting for a start slot (the OpenEnv server's cap)"], pre: ["before the sandbox", "before", "the rollout had started, its sandbox not asked for yet"],
  post: ["after the sandbox stopped", "after", "the sandbox was gone, the rollout not done: the env session's reply and the rollout loop finishing, no sandbox call"],
  tail: ["after its last recorded call", "after", "no sandbox call after this, and no stop recorded for the sandbox"],
  alive: ["still running at the end", "running", "the sandbox was still up when the capture ended, with no call running"], gap: ["between phases", "gap", "no sandbox call running"] };
const SB_SHORT = { start: "start", setup: "install", agent: "agent", after: "after model", download: "download", grade: "verifier", teardown: "stop" };
function sbPhaseSegs(r, T) {
  const S = R.sbx.S, ext = r.ext, a = r.t0, b = r.t1, sw = S.start_wait[r.i] || 0, iv = [];
  if (sw > 0.0005 && S.t_ask[r.i] != null) iv.push([S.t_ask[r.i], S.t_ask[r.i] + sw, "wait"]);
  if (T) iv.push([T.w0, T.w1, "agent"]);
  for (const p of SB_PH) if (ext[p] && !(p === "agent" && T)) iv.push([ext[p][0], ext[p][1], p]);
  const f = arrMin(iv.map((x) => x[0])), l = arrMax(iv.map((x) => x[1])), post = ext.teardown ? "post" : S.alive_at_end[r.i] ? "alive" : "tail", segs = [];
  const cuts = [...new Set([a, b, ...iv.flatMap((x) => [x[0], x[1]])])].filter((t) => t >= a && t <= b).sort((x, y) => x - y);
  for (let q = 0; q + 1 < cuts.length; q++) {
    const m = (cuts[q] + cuts[q + 1]) / 2, hit = iv.find((x) => x[0] <= m && m < x[1]), k = hit ? hit[2] : m < f ? "pre" : m > l ? post : "gap";
    const last = segs[segs.length - 1]; if (last && last.k === k) last.v += cuts[q + 1] - cuts[q]; else segs.push({ k, v: cuts[q + 1] - cuts[q] });
  }
  return segs.filter((s) => s.v > 0.0005).map((s) => SB_GAP[s.k] ? { ...s, l: SB_GAP[s.k][0], sh: SB_GAP[s.k][1], why: SB_GAP[s.k][2], hat: s.k === "wait" } : { ...s, l: SB_PH_LABEL[s.k], sh: SB_SHORT[s.k], c: `var(--ph-${s.k})` });
}
// the rollout by phase, and its agent run opened out under it: model calls, tool commands, the agent's own time
// a team rollout: more than one agent or sandbox (the Teams section has the per-agent view)
const sbTeam = (r) => (r.lanes?.length || 0) > 1 || r.gs.length > 1;
function sbxSplit(r, T) {
  const ph = sbPhaseSegs(r, T), tot = r.wall;
  // a team: its agents run in rounds on one clock, so one rollout-wide phase sentence would mix them; the Teams
  // section cuts each agent's time and the rounds
  if (sbTeam(r)) {
    const t = R.teams?.teams.find((x) => x.ro === r.id), nm = t ? t.n_model : r.nModel;
    const hasTeams = !!(R.teams || R.meta?.extras?.teams);
    return `<div class="sbx-split"><div class="small sbx-sum">A team of ${r.lanes?.length || r.gs.length} agents${t ? `: ${fmtS(t.wall)}${t.open ? " so far (still running when the capture ended)" : ""}, ${t.n_rounds} round${t.n_rounds === 1 ? "" : "s"}, ${nm} model calls` : ""}. The single-agent split (phases, start-up, own time) does not apply to a team: each agent's states, the round barriers and who held them are in ${t ? `<button class="tm-go" data-i="${t.i}">Drilldown → Teams, rollout ${r.id}</button>` : hasTeams ? "Drilldown → Teams" : "Drilldown → Teams (not in this capture)"}.</div></div>`;
  }
  const seg = (s, total, labels) => `<i style="flex:${s.v};${s.c ? `background:${s.c}` : ""}" class="${s.hat === "own" ? "hw-own" : s.hat ? "hw" : ""}" data-k="${s.k}" data-s="${s.v}" data-tip="${esc(`${s.l}: ${fmtS(s.v)}, ${pct(s.v / total, s.v / total < 0.1 ? 1 : 0)} of ${s.of}${s.why ? `. ${s.why}` : ""}`)}"><em data-mid="${esc(labels[1])}" data-short="${esc(labels[2])}">${esc(labels[0])}</em></i>`;
  let h = `<div class="sbx-split"><div class="small sbx-sum">${sbxSentence(r, T, ph)}</div>`;
  h += `<div class="sbx-bar sbx-phb">${ph.map((s) => seg({ ...s, of: "the rollout" }, tot, [`${s.l} ${fmtS(s.v)}`, `${s.sh} ${fmtS(s.v)}`, fmtS(s.v)])).join("")}</div>`;
  if (T) {
    // the agent segment's place on the phase bar, for the connector down to its split
    let a = 0; for (const s of ph) { if (s.k === "agent") break; a += s.v; }
    const L = (100 * a) / tot, Wd = (100 * (ph.find((s) => s.k === "agent")?.v || 0)) / tot, t = T.tot;
    h += `<svg class="sbx-con" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><polygon points="${f1(L)},0 ${f1(L + Wd)},0 100,10 0,10"/></svg>`;
    const parts = [{ k: "model", l: "model calls", c: "var(--k-model)", v: t.model }];
    if (t.tools != null) parts.push({ k: "tools", l: T.host ? "exec calls" : "tool commands", c: "var(--k-cmd)", v: t.tools }, { k: "startup", l: "agent start-up", hat: "own", v: t.startup }, { k: "own", l: "agent's own time", hat: "own", v: t.own - t.startup });
    else parts.push({ k: "rest", l: "no model call (not split)", hat: "own", v: t.own });
    h += `<div class="sbx-bar sbx-agb">${parts.filter((p) => p.v > 0).map((p) => seg({ ...p, of: "the agent run" }, t.win, [`${p.l} ${fmtS(p.v)}`, `${p.k === "startup" ? "start-up" : p.k === "own" ? "own time" : p.k} ${fmtS(p.v)}`, fmtS(p.v)])).join("")}</div>`;
    const P = (v) => `<span class="faint">${pct(v / t.win, v / t.win < 0.1 ? 1 : 0)}</span>`;
    h += `<div class="legend sbx-leg"><span><i class="kd" style="background:var(--k-model)"></i>model calls <b class="mono" data-part="model" data-s="${t.model}">${fmtS(t.model)}</b> ${P(t.model)} · ${T.nM} call${T.nM === 1 ? "" : "s"}</span>`
      + (t.tools != null ? `<span><i class="kd" style="background:var(--k-cmd)"></i>${T.host ? "exec calls into the box (seen from outside)" : "tool commands"} <b class="mono" data-part="tools" data-s="${t.tools}">${fmtS(t.tools)}</b> ${P(t.tools)} · ${T.nT} command${T.nT === 1 ? "" : "s"}${T.nFail ? `, <b class="fl">${T.nFail} exit ≠ 0</b>` : ""}</span>` : "")
      + `<span><i class="kd hw-own"></i>${t.tools != null ? "agent's own time" : "no model call, tools and own time not split (no inside records)"} <b class="mono" data-part="own" data-s="${t.own}">${fmtS(t.own)}</b> ${P(t.own)}${t.tools != null ? ` · ${sbOwnParts(t)}` : ""}</span>`
      + `<span class="faint">of the agent run <b class="mono" data-part="win" data-s="${t.win}">${fmtS(t.win)}</b>${T.noEnd ? " (no end recorded: counted to the end of the rollout)" : ""}</span></div>`;
  }
  return h + `</div>`;
}
// one row per agent: where its agent run went (each agent on its own clock: the parts add up to its run)
function sbxAgents(r) {
  const h = (T) => (k) => (T ? fmtS(T.tot[k] ?? 0) : "–");
  return `<table class="sbx-agents small"><thead><tr><th>agent</th><th>sandbox</th><th>agent run</th><th>model calls</th><th>${R.sbx.hostCmds ? "exec calls" : "tool commands"}</th><th>own time</th><th>calls / commands</th></tr></thead><tbody>${r.lanes.map((l) => {
    const T = sbTrack(l), f = h(T);
    return `<tr data-ln="${l.ln}"${l.ln === SBV.lane ? ' class="cur"' : ""}><td><b>${esc(l.name)}</b></td><td class="mono">${l.gs.join(", ")}</td><td class="mono">${f("win")}</td><td class="mono">${f("model")}</td><td class="mono">${T?.tot.tools != null ? f("tools") : "–"}</td><td class="mono">${f("own")}</td><td class="mono">${l.nModel} / ${T?.nT ?? "–"}${T?.nFail ? ` <b class="fl">${T.nFail} exit ≠ 0</b>` : ""}</td></tr>`;
  }).join("")}</tbody></table>`;
}
// the agent's own time by part: "start-up 9.84 s, between calls 139 ms, wrap-up 1.19 s"
const sbOwnParts = (t) => [["start-up", t.startup], ["between calls", t.between], ["wrap-up", t.wrapup], ["no end recorded", t.noend]].filter(([k, v]) => k === "between calls" || v > 0.0005).map(([k, v]) => `${k} ${fmtS(v)}`).join(", ");
// "35.0 s rollout = 12.1 s start + 11.0 s agent install + ...", then the agent run's three parts
function sbxSentence(r, T, ph) {
  const b = (v) => `<b class="mono">${fmtS(v)}</b>`;
  // one term per kind of time, in the order it first happens; the slivers between phases are left out under 10 ms
  const by = new Map(); for (const p of ph) by.set(p.k, { l: p.l, v: (by.get(p.k)?.v || 0) + p.v });
  let s = `${b(r.wall)} rollout = ${[...by.values()].filter((p) => p.v >= 0.01).map((p) => `${b(p.v)} ${esc(p.l)}`).join(" + ")}.`;
  if (!T) return s + " No agent run recorded.";
  const t = T.tot, run = `Agent run ${b(t.win)}${T.noEnd ? " (no end recorded: counted to the end of the rollout)" : ""}`, mc = T.nM ? `${b(t.model)} waiting on ${T.nM} model call${T.nM === 1 ? "" : "s"}` : "no model call";
  if (t.tools == null) return s + ` ${run}: ${mc}, ${b(t.own)} with no model call in flight (no inside records, so tool commands are not split out).`;
  return s + ` ${run}: ${mc}, ${b(t.tools)} running ${T.nT} ${T.host ? "exec call" : "tool command"}${T.nT === 1 ? "" : "s"}${T.host ? " into the box (seen from outside)" : ""}, ${b(t.own)} the agent's own time${t.startup > 0.0005 ? `, of which ${b(t.startup)} start-up before its first model call` : ""}.`;
}

// ---------------------------------------------------------------- the turn track (inline SVG, built as one string)
const sbTk = (it) => (it.kind === "model" ? "model" : it.kind === "cmd" ? (it.fail ? "fail" : "cmd") : "own");
function sbTrackLabel(it) {
  const d = it.t1 - it.t0;
  if (it.kind === "model") return [`turn ${it.n} · ${fmtS(d)}`, `${it.n} · ${fmtS(d)}`, String(it.n)];
  if (it.kind === "cmd") return [`${it.name} ${it.noEnd ? "no end" : fmtS(it.host ? d : sbWall(it.c))}`, it.name];
  return [`${OWN_LBL[it.sub]} ${fmtS(d)}`, it.sub === "startup" ? `start-up ${fmtS(d)}` : fmtS(d), it.sub === "startup" ? "start-up" : ""];
}
function sbxTrack() {
  const box = $("#sbt"); if (!box) return;
  const r = SBV.cur, many = !!r.lanes, lanes = many ? r.lanes.map((l) => [l, sbTrack(l)]) : [[r, SBV.track]], Ts = lanes.map((x) => x[1]).filter(Boolean);
  if (!Ts.length) { box.innerHTML = `<p class="small" style="padding:8px">No agent run recorded for this rollout: no host call in the agent phase, no command inside that holds the agent, and no model call.</p>`; return; }
  const w0 = arrMin(Ts.map((T) => T.w0)), w1 = arrMax(Ts.map((T) => T.w1));
  // one lane per agent (named on the left), else the agent run on one lane with a label band under it
  const W = Math.max(300, box.clientWidth || 860), L = many ? 104 : 10, RW = W - 10, axisH = 22, lh = many ? 30 : 40, gap = many ? 6 : 0, ly0 = axisH + 2;
  const by = ly0 + lanes.length * (lh + gap) - gap + 4, bl = 15, H = many ? by + 4 : by + 2 * bl + 8;
  const all = SBV.tz === "all", pad = (w1 - w0) * 0.015, [va, vb] = all ? [Math.min(r.base, w0), Math.max(r.end, w1)] : [w0 - pad, w1 + pad];
  const x = (t) => L + ((t - va) / (vb - va)) * (RW - L);
  const out = [`<svg class="wf trk" width="${W}" height="${H}" xmlns="${SVGNS}" tabindex="0" role="img" aria-label="${many ? "each agent's run, turn by turn" : "the agent run, turn by turn"}">`];
  const text = (x0, y, s, cls = "", extra = "") => out.push(`<text x="${f1(x0)}" y="${f1(y)}" class="${cls}" ${extra}>${esc(s)}</text>`);
  const step = niceStep(vb - va, RW - L);
  for (let t = Math.ceil((va - r.base) / step) * step; t <= vb - r.base + 1e-9; t += step) {
    const xx = x(r.base + t); out.push(`<line x1="${f1(xx)}" x2="${f1(xx)}" y1="${axisH - 6}" y2="${by - 4}" class="grid"/>`);
    if (xx > L + 16 && xx < RW - 16) text(xx, axisH - 9, (t >= 0 ? "+" : "−") + fmtAxis(Math.abs(t) < 1e-9 ? 0 : Math.abs(t), step), "mu m s11", 'text-anchor="middle"');
  }
  out.push(`<defs><clipPath id="trkclip"><rect x="${L}" y="0" width="${f1(RW - L)}" height="${H}"/></clipPath></defs>`);
  const geo = [], sel = sbTrackSel(), inBar = new Set();
  lanes.forEach(([lr, T], n) => {
    const ly = ly0 + n * (lh + gap), ext = lr.ext;
    if (many) text(L - 8, ly + lh / 2 + 4, clipT(lr.name, L - 14, 11.5, false), `s115 b${n === SBV.lane ? "" : " mu"}`, 'text-anchor="end"');
    out.push(`<rect x="${L}" y="${ly}" width="${f1(RW - L)}" height="${lh}" rx="3" class="tlane"/><g clip-path="url(#trkclip)">`);
    // the whole rollout: the other phases, muted, at their places
    if (all) for (const p of SB_PH) {
      const e = ext[p]; if (!e || p === "agent") continue;
      const a = x(e[0]), w = x(e[1]) - a; if (w <= 0) continue;
      out.push(`<g data-ph="${p}" data-tip="${esc(`${SB_PH_LABEL[p]}: ${fmtS(e[1] - e[0])} (+${fmtS(e[0] - r.base)} → +${fmtS(e[1] - r.base)})`)}"><rect x="${f1(a)}" y="${ly + 6}" width="${f1(Math.max(1, w))}" height="${lh - 12}" rx="2" style="fill:var(--ph-${p})" opacity=".75"/>`);
      if (w > twS(SB_PH_LABEL[p], 11) + 8) text(a + 4, ly + lh / 2 + 4, clipT(`${SB_PH_LABEL[p]} ${fmtS(e[1] - e[0])}`, w - 8, 11, false), "s11 phl");
      out.push(`</g>`);
    }
    if (!T) { out.push(`</g>`); text(L + 6, ly + lh / 2 + 4, "no agent run recorded", "mu s11"); return; }
    // own time under everything, then commands, then model calls on top; every segment at least 3 px wide
    const order = [...T.own, ...T.items.filter((i) => i.kind === "cmd"), ...T.items.filter((i) => i.kind === "model")];
    for (const it of order) {
      if (many) it.ln = n;
      const a = x(it.t0), b = x(it.t1), w = Math.max(it.kind === "own" ? 1 : 3, b - a), k = sbTk(it);
      const fill = k === "own" ? "url(#sbh-own)" : k === "model" ? "var(--k-model)" : k === "fail" ? "var(--fail)" : it.noEnd ? "url(#sbg-open)" : "var(--k-cmd)";
      // a command whose end is known to one poller tick: solid to its last sighting, pale with a dashed midline over the
      // uncertain end (the part counted, and any of the tick past the next model call)
      const unc = it.kind === "cmd" && it.t1r != null && (it.t1 > it.t1r + 1e-6 || it.tail != null), ws = unc ? Math.max(3, x(it.t1r) - a) : w;
      out.push(`<g class="ts ts-${k}${sel === it ? " sel" : ""}" data-i="${it.i}"><rect x="${f1(a)}" y="${ly + 3}" width="${f1(ws)}" height="${lh - 6}" rx="2" style="fill:${fill}"/>`);
      if (unc) { const e = x(Math.max(it.t1, it.tail ?? it.t1)), c = k === "fail" ? "var(--fail)" : "var(--k-cmd)"; if (e > a + ws + 0.5) out.push(`<rect x="${f1(a + ws)}" y="${ly + 3}" width="${f1(e - a - ws)}" height="${lh - 6}" style="fill:${c}" opacity=".3"/><line x1="${f1(a + ws)}" x2="${f1(e)}" y1="${ly + lh / 2}" y2="${ly + lh / 2}" style="stroke:${c}" stroke-dasharray="3 2"/>`); }
      const lbl = sbTrackLabel(it).find((s) => s && (k === "own" ? twS(s, 11.5) : twM(s, 11)) + 8 <= w);
      if (lbl) { inBar.add(it); text(a + 4, ly + lh / 2 + 4, lbl, k === "own" ? "s115 own b" : "m s11 onbar b"); }
      if (sel === it) out.push(`<rect x="${f1(a - 1.5)}" y="${ly + 1}" width="${f1(w + 3)}" height="${lh - 2}" rx="3" class="tsel"/>`);
      out.push(`</g>`);
      geo.push([a, a + w, it, ly]);
    }
    out.push(`</g>`);
    if (all) for (const t of [T.w0, T.w1]) out.push(`<line x1="${f1(x(t))}" x2="${f1(x(t))}" y1="${ly - 3}" y2="${ly + lh + 3}" class="wedge"/>`);
  });
  // the label band: what a segment too narrow for its own label was (a run of the same command folded into one label)
  if (!many) {
    const T = lanes[0][1], ly = ly0, lines = [[], []], cand = [];
    for (const it of T.items) {
      if (inBar.has(it)) continue;
      const xc = (x(it.t0) + Math.max(x(it.t1), x(it.t0) + 3)) / 2, prev = cand[cand.length - 1];
      if (prev && it.kind === "cmd" && prev.kind === "cmd" && prev.name === it.name && xc - prev.xc < 14) { prev.n++; prev.fail ||= it.fail; continue; }
      cand.push({ kind: it.kind, name: it.kind === "cmd" ? it.name : `T${it.n}`, xc, n: 1, fail: it.fail, i: it.i });
    }
    for (const c of cand) {
      const s = c.n > 1 ? `${c.name} ×${c.n}` : c.name, tw = twM(s, 10.5), x0 = clamp(c.xc - tw / 2, L, RW - tw);
      const ln = lines.findIndex((li) => li.every(([p, q]) => x0 > q + 6 || x0 + tw < p - 6)); if (ln < 0) continue;
      lines[ln].push([x0, x0 + tw]);
      const y = by + ln * bl + 10;
      out.push(`<line x1="${f1(c.xc)}" x2="${f1(c.xc)}" y1="${ly + lh - 2}" y2="${y - 9}" class="tick"/>`);
      text(x0, y, s, `m s105 ${c.kind === "model" ? "tm" : c.fail ? "fl" : "tc"}`, `data-i="${c.i}"`);
    }
  }
  out.push(`</svg>`);
  box.innerHTML = out.join("");
  SBV.tgeo = { geo, lh, x };
  sbxWireTrack(box);
}
// the track item behind the selection (a command's row, a model call, a stretch of own time)
function sbTrackSel() { const s = SBV.sel, T = SBV.track; if (!s || !T) return null; if (s.it) return s.it; return s.sel?.type === "cmd" ? T.items.find((i) => i.kind === "cmd" && i.c === s.sel.c) || null : s.sel?.type === "host" ? T.items.find((i) => i.host && i.j === s.sel.j) || null : null; }
function sbTrackTip(it) {
  const r = SBV.cur, T = SBV.track, rel = (t) => `+${fmtS(t - r.base)}`, d = it.t1 - it.t0, inRun = ` <span class="muted">(${fmtS(it.t0 - T.w0)} into the agent run)</span>`;
  if (it.kind === "model") return `${SW(cssv("--k-model"))}<b>model call · turn ${it.n}</b><br>${fmtS(d)} waiting on the model<br><span class="mono">${rel(it.t0)} → ${rel(it.t1)}</span> into the rollout${inRun}<br>tokens: ${it.p == null ? "–" : fmtI(it.p)} in (prompt) → ${it.c == null ? "–" : fmtI(it.c)} out (completion)${it.st != null ? `<br>status ${String(it.st) === "200" ? "200" : `<b class="fl">${esc(String(it.st))}</b>`}` : ""}`;
  if (it.kind === "cmd" && it.host) { const rc = R.tl.A(it.j).rc; return `${SW(cssv(it.fail ? "--fail" : "--k-cmd"))}<b>exec: ${esc(it.name)}</b> <span class="muted">after turn ${it.turn || "– (start-up)"}, seen from outside the box</span><br>${fmtS(d)}<br><span class="mono">${rel(it.t0)} → ${rel(it.t1)}</span> into the rollout${inRun}<br>exit code: ${rc == null ? "–" : rc ? `<b class="fl">${esc(rc)}</b>` : "0"}${R.tl.T.ok[it.j] ? "" : ` · <b class="fl">the call failed</b>`}`; }
  if (it.kind === "cmd") {
    const C = R.sbx.C, c = it.c, rc = C.rc[c];
    return `${SW(cssv(it.fail ? "--fail" : "--k-cmd"))}<b>tool command: ${esc(it.name)}</b> <span class="muted">after turn ${it.turn || "– (start-up)"}</span><br>${sbWallTxt(c)}${C.u[c] != null || C.s[c] != null ? `, ${fmtS((C.u[c] || 0) + (C.s[c] || 0))} on CPU` : ""}<br><span class="mono">${rel(it.t0)} → ${rel(it.t1)}</span> into the rollout${inRun}`
      + (it.tail != null ? `<br><span class="muted">ended between ${rel(it.t1r)} and ${rel(it.tail)} (one poller tick); counted to ${rel(it.t1)}</span>` : "")
      + `<br>exit code: ${rc == null ? (sbRcUnk(c) ? `– <span class="muted">(${RC_UNK})</span>` : "–") : rc ? `<b class="fl">${rc}</b>` : "0"}`;
  }
  const C = R.sbx.C, st = it.sub === "startup" && T.run != null ? `<br><span class="muted">exec asked ${rel(T.w0)} · agent process started ${rel(C.t0[T.run])}${T.items.length ? ` · first ${T.items[0].kind === "model" ? "model call" : "command"} ${rel(T.items[0].t0)}` : ""}</span>` : "";
  return `${SW(cssv("--k-own"))}<b>${OWN_LBL[it.sub]}</b> ${fmtS(d)}<br><span class="mono">${rel(it.t0)} → ${rel(it.t1)}</span> into the rollout${inRun}<br><span class="muted">${OWN_TXT[it.sub]}</span>${st}`;
}
function sbxWireTrack(box) {
  const svg = $("svg", box), G = SBV.tgeo, T = SBV.track;
  const pxOf = (e) => e.clientX - svg.getBoundingClientRect().left, pyOf = (e) => e.clientY - svg.getBoundingClientRect().top;
  // the item under the pointer: a labelled one, else the narrowest segment within 3 px (a 2 ms command beside a long gap)
  const hit = (e) => {
    const lab = e.target.closest?.("text[data-i]"); if (lab) return T.seq[+lab.dataset.i];
    const px = pxOf(e), py = pyOf(e);
    let best = null, bw = Infinity;
    for (const [a, b, it, ly] of G.geo) { if (py < ly - 4 || py > ly + G.lh + 4) continue; const pad = it.kind === "own" ? 0 : 3; if (px >= a - pad && px <= b + pad) { const w = (it.kind === "own" ? 1e6 : 0) + (b - a); if (w < bw) { bw = w; best = it; } } }
    return best;
  };
  svg.onpointermove = (e) => { const it = hit(e); if (it) showTip(e, sbTrackTip(it)); else { const p = e.target.closest?.("[data-tip]"); if (p) showTip(e, esc(p.getAttribute("data-tip"))); else hideTip(); } };
  svg.onpointerleave = hideTip;
  svg.onclick = (e) => { const it = hit(e); if (it) sbxPick(it); };
  svg.onkeydown = (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const cur = sbTrackSel(), k = cur ? cur.i + (e.key === "ArrowRight" ? 1 : -1) : 0;
    if (T.seq[k]) { sbxPick(T.seq[k]); $("#sbt svg")?.focus(); }
  };
}
// select a track item: a command selects its row (the waterfall and the detail panel follow), a model call or a stretch
// of own time gets a row of its own for the detail panel
function sbxPick(it) {
  sbLane(it.ln);
  if (it.kind === "cmd") {
    // a host exec is its own row, or one of a row of short host calls
    const row = it.host ? SBV.allRows.find((x) => (x.kind === "host" && x.sel.j === it.j) || (x.kind === "ticks" && x.ticks.includes(it.j))) : SBV.allRows.find((x) => x.kind === "cmd" && x.sel.c === it.c);
    if (row) { for (const a of row.anc) a.open = true; SBV.sel = row; }
  } else if (it.kind === "model") SBV.sel = { kind: "model1", label: `model call · turn ${it.n}`, t0: it.t0, t1: it.t1, it, children: [], sel: { type: "model1" } };
  else SBV.sel = { kind: "own", label: OWN_LBL[it.sub], t0: it.t0, t1: it.t1, it, children: [], sel: { type: "own" } };
  SBV.fpath = null; hideTip();
  sbxTrack(); sbxWaterfall(); sbxDetail(); sbxTurns();
}

// ---------------------------------------------------------------- the waterfall (inline SVG, built as one string)
const f1 = (v) => Math.round(v * 10) / 10;
const twM = (s, px) => s.length * px * 0.61, twS = (s, px) => s.length * px * 0.56;
const clipT = (s, w, px, mono) => { const n = Math.floor(w / (px * (mono ? 0.61 : 0.56))); return s.length <= n ? s : n <= 1 ? "" : s.slice(0, n - 1) + "…"; };
function sbxWaterfall() {
  const box = $("#sbw"); if (!box) return;
  const r = SBV.cur, X = R.sbx, S = X.S, ext = r.ext, T = R.tl?.T;
  let vis = sbFlat(SBV.rows); const cut = vis.length > 400 ? vis.length - 400 : 0; if (cut) vis = vis.slice(0, 400);
  // a narrow window (a phone) keeps the bars on screen: a shorter label column, and no CPU or status column
  const narrow = box.clientWidth < 640, W = narrow ? Math.max(320, box.clientWidth) : Math.max(860, box.clientWidth), LBL = narrow ? 116 : 300, DUR = narrow ? 56 : 72, CPU = narrow ? 0 : 64, ST = narrow ? 0 : 74;
  const X0 = LBL + DUR + CPU + ST, RW = W - 14, rh = 22, axisH = 46;
  const pad = (r.end - r.base) * 0.01, [va, vb] = SBV.range || [r.base - pad, r.end + pad];
  const x = (t) => X0 + ((t - va) / (vb - va)) * (RW - X0), xc = (t) => clamp(x(t), X0 - 2, RW + 2);
  const H = axisH + (vis.length + (cut ? 1 : 0)) * rh + 8;
  SBV.geo = { X0, RW, va, vb, axisH, rh, vis };
  const out = [];
  const rect = (x0, y, w, h, fill, extra = "") => out.push(`<rect x="${f1(x0)}" y="${f1(y)}" width="${f1(Math.max(0, w))}" height="${f1(h)}" style="fill:${fill}" ${extra}/>`);
  const text = (x0, y, s, cls = "", extra = "") => out.push(`<text x="${f1(x0)}" y="${f1(y)}" class="${cls}" ${extra}>${esc(s)}</text>`);
  out.push(`<svg class="wf" width="${W}" height="${H}" xmlns="${SVGNS}"><defs><clipPath id="wfclip"><rect x="${X0}" y="0" width="${RW - X0}" height="${H}"/></clipPath></defs>`);
  // phase bands behind every row, named along the top
  out.push(`<g clip-path="url(#wfclip)">`);
  for (const p of SB_PH) {
    const e = ext[p]; if (!e) continue;
    const a = xc(e[0]), w = xc(e[1]) - a;
    rect(a, 4, w, H - 8, `var(--ph-${p})`, 'opacity=".14"'); rect(a, 4, w, 4, `var(--ph-${p})`);
    if (w > twS(SB_PH_LABEL[p], 11) + 6) text(a + 3, 19, SB_PH_LABEL[p], "mu s11");
  }
  // time axis: seconds since the rollout started, nice steps, gridlines through every row
  const step = niceStep(vb - va, RW - X0);
  for (let t = Math.ceil((va - r.base) / step) * step; t <= vb - r.base + 1e-9; t += step) {
    const xx = x(r.base + t); out.push(`<line x1="${f1(xx)}" x2="${f1(xx)}" y1="${axisH - 8}" y2="${H - 6}" class="grid"/>`);
    if (xx > X0 + 14 && xx < RW - 14) text(xx, axisH - 12, (t >= 0 ? "+" : "−") + fmtAxis(Math.abs(t) < 1e-9 ? 0 : Math.abs(t), step), "mu m s11", 'text-anchor="middle"');
  }
  out.push(`</g>`);
  text(8, axisH - 12, narrow ? "s into the rollout" : "axis: seconds into the rollout", "mu s11"); text(LBL + DUR - 6, axisH - 12, "wall", "mu s11", 'text-anchor="end"');
  if (!narrow) { text(LBL + DUR + CPU - 6, axisH - 12, "CPU", "mu s11", 'text-anchor="end"'); text(LBL + DUR + CPU + 6, axisH - 12, "status", "mu s11"); }
  out.push(`<line x1="0" x2="${W}" y1="${axisH - 4}" y2="${axisH - 4}" class="grid"/>`);
  vis.forEach((row, n) => {
    const y = axisH + n * rh, mid = y + rh / 2 + 4, sel = SBV.sel === row;
    out.push(`<g class="wr${sel ? " sel" : ""}" data-r="${row.id}"${row.sel ? ' tabindex="0"' : ""}><rect class="rbg" x="0" y="${y}" width="${W}" height="${rh}"/>`);
    const ind = 8 + row.vd * 14;
    for (let d = 0; d < row.vd; d++) out.push(`<line x1="${12 + d * 14}" x2="${12 + d * 14}" y1="${y}" y2="${y + rh}" class="tree"/>`);
    if (row.children.length) text(ind - 3, mid, row.open ? "▾" : "▸", "mu fold", `data-fold="${row.id}"`);
    const strong = row.kind === "life" || row.kind === "phase", mono = ["cmd", "proc", "host"].includes(row.kind), fs = row.kind === "proc" || row.kind === "note" ? 11.5 : 12.5, lx = ind + 10;
    const lbl = clipT(row.label, LBL - lx - 8, fs, mono);
    text(lx, mid, lbl, `${mono ? "m " : ""}${row.fail ? "fl" : row.kind === "proc" || row.kind === "note" ? "mu" : ""}${strong ? " b" : ""}`, `style="font-size:${fs}px"`);
    const used = (mono ? twM : twS)(lbl, fs) + 8;
    if (row.note && LBL - lx - used > 40) text(lx + used, mid, clipT(row.note, LBL - lx - used - 6, 11, false), "fa s11");
    const dur = row.dur ?? (row.t0 != null && row.t1 != null ? row.t1 - row.t0 : null);
    if (row.kind !== "note") text(LBL + DUR - 6, mid, row.noEnd || (row.kind === "proc" && row.t1 == null) ? "no end" : fmtS(dur), `m ${dur != null && dur >= 0.1 * r.wall ? "b" : ""}`, 'text-anchor="end" style="font-size:12px"');
    if (!narrow && row.cpu != null) { const v = Math.min(1, row.cpu), mx = LBL + DUR + 6; rect(mx, y + 8, 22, 6, "var(--soft)"); rect(mx, y + 8, Math.max(v > 0 ? 1 : 0, 22 * v), 6, "var(--k-cmd)"); text(LBL + DUR + CPU - 6, mid, Math.round(row.cpu * 100) + "%", "mu m s11", 'text-anchor="end"'); }
    const st = (str, cls, extra) => { if (!narrow) text(LBL + DUR + CPU + 6, mid, str, cls, extra); };   // the status column
    if (row.fail && row.kind !== "ticks") st(row.rc != null ? `exit ${row.rc}` : "failed", "fl m b s11");
    else if (row.failIn && !row.open) st(`${row.failIn} failed`, "fl b s11");
    else if (row.rcUnk) st("–", "mu m s11", `data-tip="${RC_UNK}"`);
    else if (row.slow) st(`▲ ${row.slow >= 10 ? Math.round(row.slow) : row.slow.toFixed(1)}×`, "b s11", `data-tip="${esc(`${fmtS(dur)}, ${row.slow.toFixed(1)}× the usual ${row.label} in this run`)}"`);
    else if (row.failIn) st(`${row.failIn} failed`, "fl s11");
    out.push(`<g clip-path="url(#wfclip)">`);
    sbBar(out, row, y, rh, x, xc, RW, r);
    out.push(`</g></g>`);
  });
  if (cut) text(8, axisH + vis.length * rh + 15, `${cut} more rows: fold some above to see them`, "mu s11");
  out.push(`</svg><div class="wf-sel" hidden></div>`);
  box.innerHTML = out.join("");
  sbxWireWaterfall(box);
  const k = new Set(vis.map((v) => v.kind));
  $("#sbw-leg").innerHTML = `<b>Work</b>${k.has("cmd") ? `<span><i style="background:var(--k-cmd)"></i>command the agent ran</span><span><i style="background:var(--k-cmd);opacity:.32"></i>process (pale) · CPU = on-CPU share of its wall</span>` : ""}${k.has("model") ? `<span><i style="background:var(--k-model)"></i>model call in flight</span>` : ""}${k.has("host") || k.has("ticks") ? `<span><i style="background:var(--k-host)"></i>host call into the box</span>` : ""}${S.start_wait[r.i] > 0.01 ? `<span><i class="hw"></i>waiting for a start slot</span>` : ""}${vis.some((v) => v.t1hi != null && v.t1hi > v.t1) ? `<span><i style="background:none;border-top:2px dashed var(--k-cmd);height:0;align-self:center"></i>ended somewhere in the dotted tail (one poller tick)</span>` : ""}<span><i style="background:var(--fail)"></i>exit code ≠ 0 or failed</span>${vis.some((v) => v.rcUnk) ? `<span><b>–</b> ${RC_UNK}</span>` : ""}<span><b>▲ 2.4×</b> slower than that program's usual run here</span><span><b>bold wall</b> 10% or more of the rollout</span>`;
}
function sbBar(out, row, y, rh, x, xc, RW, r) {
  const bar = (t0, t1, fill, extra = "") => { const a = xc(t0), b = xc(t1); out.push(`<rect x="${f1(a)}" y="${y + 5}" width="${f1(Math.max(1.5, b - a))}" height="${rh - 10}" rx="1.5" style="fill:${fill}" ${extra}/>`); };
  const lab = (t0, t1, s, cls = "") => { const tw = twM(s, 10.5), b = x(t1), a = x(t0); if (b + 4 + tw < RW) out.push(`<text x="${f1(b + 4)}" y="${y + rh / 2 + 4}" class="mu m s105 ${cls}">${esc(s)}</text>`); else if (a - 4 - tw > SBV.geo.X0) out.push(`<text x="${f1(a - 4)}" y="${y + rh / 2 + 4}" class="mu m s105 ${cls}" text-anchor="end">${esc(s)}</text>`); };
  const S = R.sbx.S, T = R.tl?.T;
  if (row.kind === "life") {
    const ext = R.sbx.ext.get(row.g) || {}, i = R.sbx.row.get(row.g);
    for (const p of SB_PH) if (ext[p]) bar(ext[p][0], ext[p][1], `var(--ph-${p})`);
    const sw = S.start_wait[i]; if (sw > 0.01) bar(S.t_ask[i], S.t_ask[i] + sw, "url(#sbh-wait)");
    return;
  }
  if (row.kind === "phase") { bar(row.t0, row.t1, `var(--ph-${row.ph})`, 'opacity=".9"'); lab(row.t0, row.t1, fmtS(row.dur)); return; }
  if (row.kind === "host") { if (row.t0 - row.tq > 0.01) bar(row.tq, row.t0, "url(#sbh-wait)"); bar(row.t0, row.t1, row.fail ? "var(--fail)" : "var(--k-host)"); lab(row.tq, row.t1, fmtS(row.t1 - row.t0), row.fail ? "fl" : ""); return; }
  if (row.kind === "ticks") { for (const j of row.ticks) bar(T.t0[j], T.t1[j], !T.ok[j] || (R.tl.A(j).rc ?? 0) !== 0 ? "var(--fail)" : "var(--k-host)", 'opacity=".85"'); return; }
  if (row.kind === "model") { const g = row.gen; for (let q = 0; q + 1 < g.length; q += 2) { const a = xc(g[q]), w = Math.max(2, xc(g[q + 1]) - a); out.push(`<rect x="${f1(a - (w < 2.5 ? 0.5 : 0))}" y="${y + 4}" width="${f1(w)}" height="${rh - 8}" rx="1" style="fill:var(--k-model)"/>`); } return; }
  if (row.kind === "cmd") {
    if (row.t0 == null) return;
    const t1 = row.t1 ?? r.end, col = row.fail ? "var(--fail)" : "var(--k-cmd)";
    if (row.noEnd) { const a = xc(row.t0), b = xc(t1); out.push(`<rect x="${f1(a)}" y="${y + 5}" width="${f1(Math.max(1.5, b - a))}" height="${rh - 10}" style="fill:url(#sbg-open)"/>`); lab(row.t0, t1, "no end recorded"); return; }
    bar(row.t0, t1, col, row.durs ? 'stroke="var(--ink)" stroke-dasharray="2 2"' : "");
    if (row.t1hi != null && row.t1hi > t1) out.push(`<line x1="${f1(xc(t1))}" x2="${f1(xc(row.t1hi))}" y1="${y + rh / 2}" y2="${y + rh / 2}" style="stroke:${col}" stroke-dasharray="2 2" opacity=".7"/>`);
    if (row.fail) out.push(`<rect x="${f1(xc(row.t0) - 2)}" y="${y + 2}" width="3" height="${rh - 4}" style="fill:var(--fail)"/>`);
    lab(row.t0, t1, sbWallTxt(row.sel.c), row.fail ? "fl" : "");
    return;
  }
  if (row.kind === "proc") {
    if (row.t0 == null) return;
    const t1 = row.t1 ?? r.end;
    bar(row.t0, t1, "var(--k-cmd)", 'opacity=".32"');
    if (row.t1hi != null && row.t1hi > t1) out.push(`<line x1="${f1(xc(t1))}" x2="${f1(xc(row.t1hi))}" y1="${y + rh / 2}" y2="${y + rh / 2}" style="stroke:var(--k-cmd)" stroke-dasharray="2 2" opacity=".7"/>`);
  }
}
function sbRowTip(row) {
  const r = SBV.cur, rel = (t) => (t == null ? "?" : `+${fmtS(t - r.base)}`), dur = row.dur ?? (row.t0 != null && row.t1 != null ? row.t1 - row.t0 : null);
  return `<b>${esc(row.label)}</b>${row.note ? ` <span class="muted">${esc(row.note)}</span>` : ""}<br>${row.kind === "cmd" ? sbWallTxt(row.sel.c) : dur != null ? fmtS(dur) : ""}${row.cpu != null ? `, ${pct(row.cpu)} on CPU` : ""}${row.rc != null ? `, exit code ${row.rc}` : row.rcUnk ? `<br><span class="muted">${RC_UNK}</span>` : ""}<br><span class="mono">${rel(row.tq ?? row.t0)} → ${rel(row.t1)}${row.t1hi != null && row.t1hi > row.t1 ? ` (gone by ${rel(row.t1hi)})` : ""}</span> into the rollout`;
}
function sbxWireWaterfall(box) {
  const svg = $("svg", box), G = SBV.geo, selD = $(".wf-sel", box);
  const byId = new Map(SBV.allRows.map((x) => [x.id, x]));
  const pxOf = (e) => e.clientX - svg.getBoundingClientRect().left;
  let drag = null, swallow = false;
  svg.onpointerdown = (e) => { const px = pxOf(e); if (e.button !== 0 || px < G.X0 || px > G.RW) return; drag = { a: px, b: px }; svg.setPointerCapture(e.pointerId); };
  svg.onpointermove = (e) => {
    if (drag) { drag.b = clamp(pxOf(e), G.X0, G.RW); if (Math.abs(drag.b - drag.a) > 4) { selD.hidden = false; selD.style.left = Math.min(drag.a, drag.b) + "px"; selD.style.width = Math.abs(drag.b - drag.a) + "px"; } return; }
    const g = e.target.closest?.("[data-r]"), tipEl = e.target.closest?.("[data-tip]");
    if (tipEl) showTip(e, esc(tipEl.getAttribute("data-tip")));
    else if (g && pxOf(e) >= G.X0) showTip(e, sbRowTip(byId.get(+g.dataset.r))); else hideTip();
  };
  svg.onpointerleave = () => { if (!drag) hideTip(); };
  svg.onpointerup = () => {
    if (!drag) return;
    const d = drag; drag = null; selD.hidden = true;
    if (Math.abs(d.b - d.a) > 4) {
      const t = (px) => G.va + ((px - G.X0) / (G.RW - G.X0)) * (G.vb - G.va), a = t(Math.min(d.a, d.b)), b = t(Math.max(d.a, d.b));
      SBV.range = [a, Math.max(b, a + 0.001)]; swallow = true; sbxRollout(sbxEl());
    }
  };
  svg.ondblclick = (e) => { if (pxOf(e) >= G.X0 && SBV.range) { SBV.range = null; sbxRollout(sbxEl()); } };
  svg.onclick = (e) => {
    if (swallow) { swallow = false; return; }
    const f = e.target.closest?.("[data-fold]");
    if (f) { const row = byId.get(+f.dataset.fold); row.open = !row.open; sbxWaterfall(); return; }
    const g = e.target.closest?.("[data-r]"); if (!g) return;
    const row = byId.get(+g.dataset.r);
    if (!row.sel) return;
    if (pxOf(e) < 8 + row.vd * 14 + 8 && row.children.length) { row.open = !row.open; sbxWaterfall(); return; }
    SBV.sel = row; SBV.fpath = null; sbLane(row.ln); sbxWaterfall(); sbxDetail(); sbxTrack(); sbxTurns();
  };
  // a row has the focus: Enter selects it, ←/→ fold and unfold it
  svg.onkeydown = (e) => {
    const g = e.target.closest?.("g.wr"), row = g && byId.get(+g.dataset.r); if (!row) return;
    if (e.key === "Enter") { SBV.sel = row; SBV.fpath = null; sbLane(row.ln); sbxWaterfall(); sbxDetail(); sbxTrack(); sbxTurns(); }
    else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && row.children.length && row.open !== (e.key === "ArrowRight")) { row.open = e.key === "ArrowRight"; sbxWaterfall(); }
    else return;
    e.preventDefault(); $(`#sbw g.wr[data-r="${row.id}"]`)?.focus();
  };
}

// ---------------------------------------------------------------- detail panel: facts and CPU stacks of the selected row
const WAIT_FN = /^(select|poll|epoll|epoll_wait|wait|_wait|wait_for|sleep|communicate|_communicate|recv|recv_into|recvfrom|read|readinto|readline|accept|acquire|join|_worker|_wait_for_tstate_lock|_try_wait|waitpid|get)$/;
const STD_MOD = new Set(["threading", "asyncio", "selectors", "subprocess", "socket", "ssl", "json", "re", "typing", "dataclasses", "enum", "functools", "queue", "os", "posixpath", "io", "abc", "collections", "contextlib", "inspect", "logging", "pathlib", "random", "shutil", "signal", "string", "tempfile", "textwrap", "traceback", "types", "warnings", "weakref", "copy", "codecs", "base64", "hashlib", "http", "urllib", "email", "concurrent", "importlib", "multiprocessing", "runpy", "site", "sre_compile", "sre_parse", "tokenize", "ast", "linecache", "argparse", "datetime", "locale", "glob", "fnmatch", "zipfile", "uuid", "platform", "selectors", "struct", "pickle", "heapq", "bisect", "operator", "itertools", "encodings", "genericpath", "stat", "zlib", "gzip", "csv", "sysconfig", "pkgutil", "unittest", "ctypes", "html", "xml", "decimal", "numbers", "fractions", "statistics", "secrets", "hmac", "getpass", "shlex", "pprint", "dis", "opcode", "keyword", "calendar", "time", "errno"]);
function sbFrameKind(f, agentPkg) {
  const fn = f.split(" (")[0].split(".").pop(), file = (f.match(/\(([^():]+)(?::\d+)?\)\s*$/) || [])[1] || "";
  if (WAIT_FN.test(fn)) return "wait";
  if (/_find_and_load|_load_unlocked|exec_module|_call_with_frames_removed|<frozen importlib|get_code|get_data|_compile_bytecode/.test(f)) return "import";
  const top = file.split("/")[0].replace(/\.py$/, ""), norm = top.replace(/[-_.]/g, "").toLowerCase();
  if (agentPkg && norm === agentPkg) return "agent";
  if (/^<[^>]+>$/.test(file) || (!file.includes("/") && STD_MOD.has(top)) || STD_MOD.has(top)) return "std";
  if (!file.includes("/")) return "agent";   // a top-level script: the code that was run
  return "lib";
}
const F_TXT = { agent: "the agent's own code (or the script that ran)", import: "importing modules", std: "Python stdlib", lib: "a library", wait: "waiting (select, wait, sleep, read)", proc: "a process inside the box" };
// the box's exec server: a Python process outside the agent's commands that lives most of the sandbox's life
function sbServerPids(g) {
  const X = R.sbx; if (X.srv.has(g)) return X.srv.get(g);
  const P = X.P, S = X.S, i = X.row.get(g), out = new Set(); if (!P) { X.srv.set(g, out); return out; }
  const life0 = S.t_ask[i], life1 = S.t_down1[i] ?? R.T, sampled = new Set((X.stk.get(g) || []).map((j) => X.K.pid[j]));
  for (const p of X.loose.get(g) || []) { const a = P.t0[p] ?? life0, b = P.t1[p] ?? life1; if (!P.agent[p] && b - a > 0.6 * (life1 - life0) && sampled.has(P.pid[p])) out.add(P.pid[p]); }
  X.srv.set(g, out); return out;
}
function sbxDetail() {
  const el = $("#sbd"); if (!el) return;
  const X = R.sbx, S = X.S, C = X.C, P = X.P, r = SBV.cur, row = SBV.sel, s = row?.sel, g = row?.g ?? sbView().g, i = X.row.get(g);
  if (!s) { el.innerHTML = ""; return; }
  const rel = (t) => (t == null ? "–" : `+${fmtS(t - r.base)}`);
  let title = row.label, kv = [], q = { type: s.type }, scope = "", wallOf = null;
  if (s.type === "cmd") {
    const c = s.c, w = C.t1[c] != null ? C.t1[c] - C.t0[c] : null, cpu = C.u[c] != null || C.s[c] != null ? (C.u[c] || 0) + (C.s[c] || 0) : null, set = new Set();
    const walk = (x, d) => { set.add(x); if (d < 64) for (const k of X.kids.get(x) || []) walk(k, d + 1); }; walk(c, 0); q.set = set; wallOf = sbWall(c);
    kv = [["started", rel(C.t0[c])], ["wall", `${sbWallTxt(c)}${C.t1_hi[c] != null && C.t1_hi[c] > C.t1[c] ? ` (ended between ${rel(C.t1[c])} and ${rel(C.t1_hi[c])}: the end is known to one poller tick)` : ""}`], ["on CPU", cpu == null ? "–" : `${fmtS(cpu)}${w ? ` (${pct(cpu / Math.max(1e-6, w))})` : ""}`], ["exit code", sbRcUnk(c) ? `– <span class="small">(${RC_UNK})</span>` : C.rc[c] == null ? "–" : C.rc[c] ? `<b class="fl">${C.rc[c]}</b>` : "0"],
      ["started by", C.run[c] ? "the OpenEnv server (the agent run)" : C.src[c] === "py" ? "the agent's Python (subprocess)" : "a bash the agent started"], ["pid / parent", `${C.pid[c]} / ${C.ppid[c]}`], ["commands under it", set.size - 1], ["processes", (X.procs.get(c) || []).length]];
    if (C.unc[c] > 0.0005) kv.push(["clock bound", `±${fmtS(C.unc[c])}`]);
    const u = X.usual.get(C.name[c]); if (u && !C.run[c]) kv.push(["usual wall here", `${fmtS(u.p50)} (p50 of ${u.n})`]);
    scope = C.run[c] ? "the agent run and everything it started" : "this command and the commands it started";
  } else if (s.type === "proc") {
    const p = s.p, w = P.t1[p] != null && P.t0[p] != null ? P.t1[p] - P.t0[p] : null, cpu = P.u[p] != null ? (P.u[p] || 0) + (P.s[p] || 0) : null; q.pid = P.pid[p]; wallOf = w;
    kv = [["seen", `${rel(P.t0[p])} → ${rel(P.t1[p])}${P.t1_hi[p] != null ? ` (gone by ${rel(P.t1_hi[p])})` : P.open[p] ? " (still running at the last pull)" : ""}`], ["wall", fmtS(w)], ["on CPU", cpu == null ? "–" : `${fmtS(cpu)}${w ? ` (${pct(cpu / Math.max(1e-6, w))})` : ""}`], ["peak memory", P.rss[p] ? fmtN(P.rss[p] / 1048576) + " MB" : "–"], ["pid / parent", `${P.pid[p]} / ${P.ppid[p]}`]];
    scope = "this process";
  } else if (s.type === "host") {
    const j = s.j, { T, A } = R.tl, a = A(j); q.type = "span"; q.a = T.tq[j]; q.b = T.t1[j];
    kv = [["asked", rel(T.tq[j])], ["waited", fmtS(T.t0[j] - T.tq[j])], ["took", fmtS(T.t1[j] - T.t0[j])], ["phase", SB_PH_LABEL[a.phase] || esc(String(a.phase))], ["result", T.ok[j] ? "ok" : `<b class="fl">failed</b>`], ...(a.rc != null ? [["exit code", a.rc ? `<b class="fl">${a.rc}</b>` : "0"]] : []), ...(a.in_ms != null ? [["inside the box", `${fmtS(a.in_ms / 1000)} (the box's server), ${fmtS(T.t1[j] - T.t0[j] - a.in_ms / 1000)} round trip`]] : []), ...(a.error ? [["error", `<span class="fl">${esc(String(a.error))}</span>`]] : [])];
    const u = X.usual.get("host:" + R.tl.T.names[R.tl.T.name[j]]); if (u) kv.push(["usual here", `${fmtS(u.p50)} (p50 of ${u.n})`]);
    scope = "samples taken while this call ran";
  } else if (s.type === "span") {
    q.a = s.a; q.b = s.b; title = `phase: ${row.label}`;
    kv = [["from", rel(s.a)], ["to", rel(s.b)], ["first call asked → last done", fmtS(s.b - s.a)], ["its seconds of the rollout", `${fmtS(row.dur)} (${pct(row.dur / Math.max(1e-9, r.wall))}) <span class="small">each instant of the rollout counted once, to one phase</span>`], ["host calls", (X.calls.get(g) || []).filter((j) => R.tl.A(j).phase === row.ph).length]];
    scope = "samples taken during this phase";
  } else if (s.type === "ticks") {
    q.type = "span"; q.a = row.t0; q.b = row.t1; const { T } = R.tl;
    kv = [["calls", s.js.length], ["total", fmtS(row.dur)], ["names", esc([...new Set(s.js.map((j) => T.names[T.name[j]]))].join(", "))]];
    scope = "samples taken while these calls ran";
  } else if (s.type === "model1") {
    const it = row.it, after = SBV.track.items.filter((x) => x.kind === "cmd" && x.turn === it.n);
    q.type = "span"; q.a = it.t0; q.b = it.t1;
    kv = [["started", rel(it.t0)], ["waited on the model", fmtS(it.t1 - it.t0)], ["prompt tokens", it.p == null ? "–" : fmtI(it.p)], ["completion tokens", it.c == null ? "–" : fmtI(it.c)],
      ["status", it.st == null ? "–" : String(it.st) === "200" ? "200" : `<b class="fl">${esc(String(it.st))}</b>`], ["then ran", after.length ? after.reduce((g, x) => { const l = g[g.length - 1]; if (l && l.name === x.name) { l.n++; l.fail ||= x.fail; } else g.push({ name: x.name, n: 1, fail: x.fail }); return g; }, []).map((x) => `<span class="${x.fail ? "fl" : ""}">${esc(x.name)}${x.n > 1 ? ` ×${x.n}` : ""}</span>`).join(", ") : "no tool command"]];
    scope = "samples taken while this model call was in flight (the agent waiting on it)";
  } else if (s.type === "own") {
    const it = row.it, C = X.C, run = SBV.track.run;
    q.type = "span"; q.a = it.t0; q.b = it.t1;
    kv = [["from", rel(it.t0)], ["to", rel(it.t1)], ["wall", fmtS(it.t1 - it.t0)], ["share of the agent run", pct((it.t1 - it.t0) / SBV.track.tot.win, 1)], ["what", `<span class="sans">${OWN_TXT[it.sub]}</span>`]];
    if (it.sub === "startup" && run != null && C.t0[run] >= it.t0 && C.t0[run] <= it.t1) kv.push(["exec → process start", fmtS(C.t0[run] - it.t0)], ["process start → this ends", fmtS(it.t1 - C.t0[run])]);
    scope = `samples taken in this stretch of ${OWN_LBL[it.sub]}`;
  } else if (s.type === "model") {
    q.type = "span"; q.a = row.t0; q.b = row.t1; const g = row.gen, d = [];
    for (let k = 0; k + 1 < g.length; k += 2) d.push(g[k + 1] - g[k]);
    kv = [["calls", d.length], ["in flight, total", fmtS(d.reduce((a, b) => a + b, 0))], ["p50 / longest", `${fmtS(quant(d, 0.5))} / ${fmtS(arrMax(d))}`], ["first / last", `${rel(g[0])} / ${rel(g[g.length - 1])}`]];
    scope = "samples taken between the first and the last model call";
  } else {
    q.type = "all"; title = `sandbox ${g}${sbView().name ? ` · ${sbView().name}` : ""}`;
    kv = [["backend", esc(S.backend[i] || "?")], ["capture level", `${esc(S.level[i])}${S.why[i] ? ` (${esc(S.why[i])})` : ""}`], ["clock", sbClock(i)], ["asked → ready", fmtS(S.ready_s[i])], ["cold start", S.cold[i] ? "yes (first start of this image)" : "no"], R.sbx.hostCmds ? ["exec calls / exit ≠ 0", (() => { const hs = R.sbx.hostCmds(g), nf = hs.filter((j) => sbHostFail(j)).length; return `${hs.length} / ${nf ? `<b class="fl">${nf}</b>` : 0} <span class="kvn">seen from outside the box</span>`; })()] : ["commands / exit ≠ 0", `${S.n_cmd[i] ?? "–"} / ${S.n_cmd_failed[i] ? `<b class="fl">${S.n_cmd_failed[i]}</b>` : 0}`], ["processes", S.n_proc[i] ?? "–"]];
    scope = "every sample of this sandbox";
  }
  const stk = S.stk?.[i];
  let fl = "";
  if (stk == null) fl = `<p class="small">${sbStkNone(i)}</p>`;
  else if (!stk || !S.stk_n[i]) fl = `<p class="small">CPU stacks off in this sandbox: ${esc(S.stk_why[i] || "no samples came back")}.</p>`;
  else fl = `<div id="sbflame"></div>`;
  el.dataset.k = row.kind;
  el.innerHTML = `<div class="sbx-dh"><h3>${esc(title)}</h3>${row.fail ? `<span class="chip fl">exit ${row.rc ?? "failed"}</span>` : ""}${row.t0 != null && row.t1 != null ? `<span class="small"><span class="mono">${rel(row.tq ?? row.t0)} → ${rel(row.t1)}</span> into the rollout</span>` : ""}</div>
    <div class="sbx-dgrid"><dl class="kv"><dt class="kvn" style="grid-column:1/-1">times: seconds into the rollout</dt>${kv.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl><div>${fl}</div></div>`;
  if (stk && S.stk_n[i]) sbxFlame(q, scope, wallOf, g);
}
function sbxFlame(q, scope, wallOf, g = SBV.cur.g) {
  const box = $("#sbflame"); if (!box) return;
  const X = R.sbx, K = X.K, P = X.P, S = X.S, i = X.row.get(g), rate = S.stk_rate[i] || 20, srv = sbServerPids(g);
  const C = X.C, run = C ? (X.all.get(g) || []).find((c) => C.run[c]) : null, agentPkg = run != null ? C.name[run].replace(/[-_.]/g, "").toLowerCase() : null;
  const names = new Map(); if (P) for (let p = 0; p < P.sb.length; p++) if (P.sb[p] === g) names.set(P.pid[p], `${P.comm[p] || "?"} ${P.pid[p]}${P.agent[p] ? " (the agent)" : srv.has(P.pid[p]) ? " (the box's exec server)" : ""}`);
  let srvN = 0; const stacks = new Map(); let tot = 0;
  for (const j of X.stk.get(g) || []) {
    if (q.type === "cmd") { if (K.cmd[j] == null || !q.set.has(K.cmd[j])) continue; }
    else if (q.type === "proc") { if (K.pid[j] !== q.pid) continue; }
    else if (q.type === "span") { const m = (K.t0[j] + K.t1[j]) / 2; if (m < q.a || m > q.b) continue; }
    if (srv.has(K.pid[j]) && q.type !== "proc") { srvN += K.n[j]; if (!SBV.showSrv) continue; }
    const key = (names.get(K.pid[j]) || `pid ${K.pid[j]}`) + "\u0001" + K.stacks[K.stack[j]].map((f) => K.frames[f]).join("\u0001");
    stacks.set(key, (stacks.get(key) || 0) + K.n[j]); tot += K.n[j];
  }
  // the agent is not Python (pi is Node): py-spy never sampled it, so a flame over the agent holds only its Python tools
  const skip = (S.stk_skip?.[i] || S.stk_miss?.[i]) && ((q.type === "cmd" && run != null && q.set.has(run)) || (q.type === "proc" && P && [...Array(P.sb.length).keys()].some((p) => P.sb[p] === g && P.agent[p] && P.pid[p] === q.pid)));
  const skipNote = skip ? `<div class="small sbx-cov">${S.stk_skip?.[i] ? `The agent process (<b>${esc(S.stk_skip[i])}</b>) is not a Python process: py-spy samples Python processes only, so` : "The agent process was not sampled, so"} ${q.type === "proc" ? "it has no stacks" : "only the Python tools it ran appear here"}.</div>` : "";
  const tog = srvN ? `<label class="small sbx-tog"><input type="checkbox" ${SBV.showSrv ? "checked" : ""}> show the box's exec server (${fmtI(srvN)} samples, mostly waiting for the agent)</label>` : "";
  if (!tot) { box.innerHTML = `<div class="small"><b>CPU stacks</b>: no py-spy sample of ${scope}${srvN && !SBV.showSrv ? " outside the exec server" : ""}. A Python process is sampled once it has run about 1 s; shell tools have no Python stacks.</div>${skipNote}${tog}`; sbxWireTog(box, q, scope, wallOf, g); return; }
  const root = { name: "all", v: 0, kids: new Map() };
  for (const [k, n] of stacks) { let nd = root; root.v += n; for (const f of k.split("\u0001")) { if (!nd.kids.has(f)) nd.kids.set(f, { name: f, v: 0, kids: new Map(), d: nd === root ? "proc" : null }); nd = nd.kids.get(f); nd.v += n; } }
  let path = SBV.fpath && SBV.fpath[0] === root ? SBV.fpath : [root];
  if (SBV.fpath && SBV.fpath.length > 1) { let nd = root; const keep = [root]; for (const n of SBV.fpath.slice(1)) { nd = nd.kids.get(n.name); if (!nd) break; keep.push(nd); } path = keep; }
  SBV.fpath = path;
  const cur = path[path.length - 1], cov = tot / rate;
  const note = skip ? skipNote : q.type === "cmd" && wallOf != null && wallOf > 0.2 && cov < 0.8 * wallOf ? `<div class="small sbx-cov">These samples cover <b>${fmtS(cov)}</b> of the command's <b>${fmtS(wallOf)}</b> wall: py-spy attaches to a process after it has run about 1 s, so the start of a short command is not sampled.</div>` : "";
  const W = Math.max(280, box.clientWidth || 600), fh = 17, MAXD = 22, out = [];
  let deepest = 0;
  const nodes = [];
  const fill = { root: "var(--soft)", wait: "url(#sbh-fwait)" }, ink = { root: "", proc: "fp", wait: "fw" };
  const lay = (n, x0, w, d) => {
    if (d > MAXD || w < 0.6) return;
    deepest = Math.max(deepest, d);
    const k = n === root ? "root" : n.d === "proc" ? "proc" : sbFrameKind(n.name, agentPkg);
    const y = d * fh, lbl = n === root ? `${tot} samples, ${scope}` : n.name;
    out.push(`<g class="fr"><rect x="${f1(x0)}" y="${y}" width="${f1(Math.max(0.5, w - 1))}" height="${fh - 1}" rx="1" style="fill:${fill[k] || `var(--f-${k})`}"/>${w > 34 ? `<text x="${f1(x0 + 3)}" y="${y + 12}" class="m s11 ${ink[k] ?? "fi"}">${esc(clipT(lbl, w - 6, 11, true))}</text>` : ""}<title>${esc(`${n === root ? "all samples" : n.name}\n${n.v} samples (${fmtS(n.v / rate)}), ${pct(n.v / cur.v, 1)} of this view${F_TXT[k] ? "\n" + F_TXT[k] : ""}`)}</title></g>`);
    nodes.push(n);
    let cx = x0;
    for (const c of [...n.kids.values()].sort((a, b) => b.v - a.v)) { const cw = (c.v / n.v) * w; lay(c, cx, cw, d + 1); cx += cw; }
  };
  lay(cur, 0, W, 0);
  // self time: where the samples end
  const self = new Map(), walk = (n) => { let kv = 0; for (const c of n.kids.values()) { kv += c.v; walk(c); } const s = n.v - kv; if (s > 0 && n !== root && n.d !== "proc") self.set(n.name, (self.get(n.name) || 0) + s); };
  walk(cur);
  const top = [...self.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
  box.innerHTML = `<div class="small"><b>CPU stacks</b> · py-spy, ${fmtI(tot)} samples at ${rate} Hz (${fmtS(cov)} of process time) of ${scope} · widest first · depth up to ${MAXD} · click a frame to zoom</div>${note}${tog}
    <div class="crumbs">${path.map((n, k) => (k < path.length - 1 ? `<a data-k="${k}">${esc(clipT(k ? n.name : "all", 40, 12, true))}</a> ›` : `<span>${esc(clipT(k ? n.name : "all", 60, 12, true))}</span>`)).join(" ")}</div>
    <svg class="sbfl" width="${W}" height="${(deepest + 1) * fh + 2}">${out.join("")}</svg>
    <table class="ttab sbx-self"><thead><tr><th>Where the samples end (self time), top ${top.length}</th><th class="n">time</th><th class="n">share</th></tr></thead><tbody>${top.map(([f, v]) => { const w = sbFrameKind(f, agentPkg) === "wait"; return `<tr><td class="mono" title="${esc(f)}">${esc(f)}${w ? ' <span class="small">· waiting</span>' : ""}</td><td class="n">${fmtS(v / rate)}</td><td class="n nowrap"><i class="meter" style="width:${Math.round((v / cur.v) * 44)}px;${w ? "background:var(--muted)" : ""}"></i> ${pct(v / cur.v, 1)}</td></tr>`; }).join("")}</tbody></table>
    <div class="legend sbx-leg"><b>Frames</b><span><i style="background:var(--f-proc)"></i>process</span><span><i style="background:var(--f-agent)"></i>agent code</span><span><i style="background:var(--f-import)"></i>importing</span><span><i style="background:var(--f-lib)"></i>library</span><span><i style="background:var(--f-std)"></i>stdlib</span><span><i class="hw-f"></i>waiting (blocked or idle)</span></div>`;
  $$(".crumbs a", box).forEach((a) => (a.onclick = () => { SBV.fpath = path.slice(0, +a.dataset.k + 1); sbxFlame(q, scope, wallOf, g); }));
  $$("g.fr", box).forEach((gEl, k) => (gEl.onclick = () => { const n = nodes[k]; if (n === cur) { if (path.length > 1) SBV.fpath = path.slice(0, -1); } else { const p = []; const find = (x, acc) => { if (x === n) { p.push(...acc, x); return true; } for (const c of x.kids.values()) if (find(c, [...acc, x])) return true; return false; }; find(cur, []); SBV.fpath = [...path.slice(0, -1), ...p]; } sbxFlame(q, scope, wallOf, g); }));
  sbxWireTog(box, q, scope, wallOf, g);
}
function sbxWireTog(box, q, scope, wallOf, g) { const t = $(".sbx-tog input", box); if (t) t.onchange = () => { SBV.showSrv = t.checked; SBV.fpath = null; sbxFlame(q, scope, wallOf, g); }; }

// ---------------------------------------------------------------- turn by turn: the agent's turns on one time axis
// A row per turn, each at its real start on the agent run's clock, so the turns step down the axis: the model call, the
// tool commands the agent ran after it, then the agent's own time until its next call, every segment at its real place.
// Start-up (before the first model call) is the first row and wrap-up (after the last model call or command; "no end
// recorded" when the agent run has no end) the last, so the rows cut the agent run end to end. A click on a row opens that
// turn in the side panel; ←/→ step through the turns.
const SB_BLK = { startup: ["Agent start-up", "start-up"], wrapup: ["Agent wrap-up", "wrap-up"], noend: ["No end recorded", "no end"] };
const sbBlkName = (b, short) => (b.kind === "turn" ? `Turn ${b.k}` : SB_BLK[b.kind][short ? 1 : 0]);
function sbTurnBlocks(T) {
  const ms = T.items.filter((x) => x.kind === "model"), cl = (t) => clamp(t, T.w0, T.w1), last = (o) => o.sub === "wrapup" || o.sub === "noend";
  const wrap = T.own.filter(last), wEnd = wrap.length ? wrap[0].t0 : T.w1;
  const mk = (kind, k, t0, t1, m) => ({ kind, k, t0, t1, m, cmds: T.items.filter((x) => x.kind === "cmd" && x.turn === k), own: T.own.filter((o) => o.turn === k && !last(o)) });
  const out = [mk("startup", 0, T.w0, ms.length ? cl(ms[0].t0) : wEnd, null)];
  if (out[0].t1 - out[0].t0 < 1e-9 && !out[0].cmds.length && !out[0].own.length) out.pop();
  ms.forEach((m, q) => out.push(mk("turn", m.n, cl(m.t0), q + 1 < ms.length ? cl(ms[q + 1].t0) : wEnd, m)));
  if (wrap.length) out.push({ kind: wrap[0].sub, k: null, t0: wEnd, t1: T.w1, m: null, cmds: [], own: wrap });
  for (const b of out) {
    const lines = [];
    if (b.m) lines.push({ kind: "model", it: b.m, d: b.m.t1 - b.m.t0 });
    const own = b.own.length ? { kind: "own", its: b.own, sub: b.own.some((o) => o.sub === "rest") ? "rest" : b.kind === "turn" ? "between" : b.kind, d: b.own.reduce((s, o) => s + o.t1 - o.t0, 0) } : null;
    if (own && b.kind === "startup") lines.push(own);
    for (const c of b.cmds) lines.push({ kind: "cmd", it: c, d: c.t1 - c.t0 });
    if (own && b.kind !== "startup") lines.push(own);
    b.lines = lines;
    b.fail = b.cmds.some((c) => c.fail || c.noEnd) || (b.m != null && b.m.st != null && String(b.m.st) !== "200");
  }
  return out;
}
function sbOwnTip(ln) {
  const r = SBV.cur, T = SBV.track, rel = (t) => `+${fmtS(t - r.base)}`, its = ln.its, a = its[0], z = its[its.length - 1];
  return `${SW(cssv("--k-own"))}<b>${OWN_LBL[ln.sub]}</b> ${fmtS(ln.d)}${its.length > 1 ? ` in ${its.length} stretches` : ""}<br><span class="mono">${rel(a.t0)} → ${rel(z.t1)}</span> into the rollout <span class="muted">(${fmtS(a.t0 - T.w0)} into the agent run)</span><br><span class="muted">${OWN_TXT[ln.sub]}</span>`;
}
function sbxTurns() {
  const el = $("#sbturns"); if (!el) return;
  const T = SBV.track, r = SBV.cur;
  let h = `<h3 class="sbx-h">Turn by turn <span class="small">one row per turn on the agent run's clock (the axis is seconds into the agent run): each turn starts at its model call <i class="kd" style="background:var(--k-model)"></i>, then the tool commands the agent ran <i class="kd" style="background:var(--k-cmd)"></i>, then the agent's own time <i class="kd hw-own"></i> until its next call. Click a turn for its details on the right; ←/→ step through the turns. Drag across the rows to zoom in, double-click to zoom out.</span></h3>`;
  if (!T || !T.items.length) { SBV.blocks = null; el.innerHTML = `<h3 class="sbx-h">Turn by turn</h3><p class="small">No model call or tool command recorded in this rollout's agent run.</p>`; return; }
  const blocks = sbTurnBlocks(T);
  SBV.blocks = blocks;
  // the turn shown in the panel: the one holding the selected step, else the first real turn
  const sel = sbTrackSel(), hold = sel ? blocks.findIndex((b) => b.lines.some((l) => l.it === sel || (l.its && l.its.includes(sel)))) : -1;
  if (hold >= 0) SBV.turn = hold;
  if (SBV.turn == null || !blocks[SBV.turn]) SBV.turn = Math.max(0, blocks.findIndex((b) => b.kind === "turn"));
  const t = T.tot, ms = T.items.filter((x) => x.kind === "model"), pt = ms.some((m) => m.p != null) ? ms.reduce((v, m) => v + (m.p || 0), 0) : null, ct = ms.some((m) => m.c != null) ? ms.reduce((v, m) => v + (m.c || 0), 0) : null;
  h += `<div class="tlw"><div class="trkwrap tlg" id="sbtl"></div><aside class="tlp" id="sbtp"></aside></div>`;
  h += `<div class="tl-tot small">In all: the agent run <b class="mono" data-part="win" data-s="${t.win}">${fmtS(t.win)}</b> = <i class="kd" style="background:var(--k-model)"></i>model calls <b class="mono" data-part="model" data-s="${t.model}">${fmtS(t.model)}</b> (${T.nM}, tokens ${pt == null ? "–" : fmtI(pt)} in → ${ct == null ? "–" : fmtI(ct)} out)`
    + (t.tools != null ? ` + <i class="kd" style="background:var(--k-cmd)"></i>${R.sbx.hostCmds ? "exec calls into the box (seen from outside)" : "tool commands"} <b class="mono" data-part="tools" data-s="${t.tools}">${fmtS(t.tools)}</b> (${T.nT}${T.nFail ? `, <b class="fl">${T.nFail} exit ≠ 0</b>` : ""}) + <i class="kd hw-own"></i>agent's own time` : ` + <i class="kd hw-own"></i>no model call in flight (not split)`) + ` <b class="mono" data-part="own" data-s="${t.own}">${fmtS(t.own)}</b>. Where a command overlaps a model call or another command, the time counts once.</div>`;
  el.innerHTML = h;
  tipify(el);
  sbxTurnChart(); sbxTurnPanel();
}
// the turns on one time axis, a row each, every segment at its real place
function sbxTurnChart() {
  const box = $("#sbtl"), T = SBV.track, blocks = SBV.blocks; if (!box) return;
  const W = Math.max(320, box.clientWidth || 860), LBL = W < 560 ? 112 : 172, RW = W - 12, axisH = 30, rh = 24, H = axisH + blocks.length * rh + 8;
  const pad = (T.w1 - T.w0) * 0.01, [va, vb] = SBV.trange || [T.w0 - pad, T.w1 + pad];
  const x = (t) => LBL + ((t - va) / (vb - va)) * (RW - LBL);
  const out = [`<svg class="wf trk tlc" width="${W}" height="${H}" xmlns="${SVGNS}" tabindex="0" role="img" aria-label="the agent's turns on one time axis"><defs><clipPath id="tlclip"><rect x="${LBL}" y="0" width="${f1(RW - LBL)}" height="${H}"/></clipPath></defs>`];
  const text = (x0, y, s, cls = "", extra = "") => out.push(`<text x="${f1(x0)}" y="${f1(y)}" class="${cls}" ${extra}>${esc(s)}</text>`);
  text(8, axisH - 12, "s into the agent run", "mu s11");
  const step = niceStep(vb - va, RW - LBL);
  for (let s = Math.ceil((va - T.w0) / step) * step; s <= vb - T.w0 + 1e-9; s += step) {
    const xx = x(T.w0 + s); out.push(`<line x1="${f1(xx)}" x2="${f1(xx)}" y1="${axisH - 6}" y2="${H - 4}" class="grid"/>`);
    if (xx > LBL + 14 && xx < RW - 14) text(xx, axisH - 12, (s < -1e-9 ? "−" : "+") + fmtAxis(Math.abs(s) < 1e-9 ? 0 : Math.abs(s), step), "mu m s11", 'text-anchor="middle"');
  }
  blocks.forEach((b, q) => {
    const y = axisH + q * rh, mid = y + rh / 2 + 4, on = q === SBV.turn;
    out.push(`<g class="tlr${on ? " sel" : ""}${b.fail ? " bad" : ""}" data-q="${q}" data-t0="${b.t0}" data-t1="${b.t1}"><rect class="rbg" x="0" y="${y}" width="${W}" height="${rh}"/>`);
    text(8, mid, sbBlkName(b, LBL < 120), `${b.fail ? "fl " : ""}b`, 'style="font-size:12.5px"');
    text(LBL - 6, mid, fmtS(b.t1 - b.t0), "mu m s11", 'text-anchor="end"');
    out.push(`<g clip-path="url(#tlclip)"><rect class="tspan" x="${f1(x(b.t0))}" y="${y + 3}" width="${f1(Math.max(1, x(b.t1) - x(b.t0)))}" height="${rh - 6}" rx="2"/>`);
    // own time under everything, then commands, then the model call on top
    for (const o of b.own) out.push(`<rect class="seg" data-i="${o.i}" data-d="${o.t1 - o.t0}" x="${f1(x(o.t0))}" y="${y + 5}" width="${f1(Math.max(1, x(o.t1) - x(o.t0)))}" height="${rh - 10}" style="fill:url(#sbh-own)"/>`);
    for (const c of b.cmds) {
      const a = x(c.t0), col = c.fail ? "var(--fail)" : "var(--k-cmd)", unc = c.t1r != null && (c.t1 > c.t1r + 1e-6 || c.tail != null), ws = unc ? Math.max(2, x(c.t1r) - a) : Math.max(2, x(c.t1) - a);
      out.push(`<rect class="seg" data-i="${c.i}" x="${f1(a)}" y="${y + 5}" width="${f1(ws)}" height="${rh - 10}" rx="1.5" style="fill:${c.noEnd ? "url(#sbg-open)" : col}"/>`);
      if (unc) { const e = x(Math.max(c.t1, c.tail ?? c.t1)); if (e > a + ws + 0.5) out.push(`<rect x="${f1(a + ws)}" y="${y + 5}" width="${f1(e - a - ws)}" height="${rh - 10}" style="fill:${col}" opacity=".3"/><line x1="${f1(a + ws)}" x2="${f1(e)}" y1="${y + rh / 2}" y2="${y + rh / 2}" style="stroke:${col}" stroke-dasharray="3 2"/>`); }
    }
    if (b.m) out.push(`<rect class="seg" data-i="${b.m.i}" x="${f1(x(b.m.t0))}" y="${y + 4}" width="${f1(Math.max(2, x(b.m.t1) - x(b.m.t0)))}" height="${rh - 8}" rx="1.5" style="fill:var(--k-model)"/>`);
    // what ran, after the turn's last segment when it fits
    const names = b.cmds.reduce((g, c) => { const l = g[g.length - 1]; if (l && l.n === c.name) l.k++; else g.push({ n: c.name, k: 1 }); return g; }, []).map((g) => (g.k > 1 ? `${g.n} ×${g.k}` : g.n)).join(" ");
    const end = x(b.t1) + 6;
    if (names && end + twM(names, 10.5) < RW) text(end, mid, names, `m s105 ${b.cmds.some((c) => c.fail) ? "fl" : "tc"}`);
    out.push(`</g></g>`);
  });
  out.push(`</svg><div class="wf-sel" hidden></div>`);
  box.innerHTML = out.join("");
  const svg = $("svg", box), selD = $(".wf-sel", box), pxOf = (e) => e.clientX - svg.getBoundingClientRect().left;
  const rowOf = (e) => { const g = e.target.closest?.("g.tlr"); return g ? +g.dataset.q : null; };
  let drag = null, swallow = false;
  svg.onpointerdown = (e) => { const px = pxOf(e); if (e.button !== 0 || px < LBL || px > RW) return; drag = { a: px, b: px }; svg.setPointerCapture(e.pointerId); };
  svg.onpointermove = (e) => {
    if (drag) { drag.b = clamp(pxOf(e), LBL, RW); if (Math.abs(drag.b - drag.a) > 4) { selD.hidden = false; selD.style.left = Math.min(drag.a, drag.b) + "px"; selD.style.width = Math.abs(drag.b - drag.a) + "px"; } return; }
    const s = e.target.closest?.("rect.seg");
    if (s) { const it = T.seq[+s.dataset.i]; showTip(e, it.kind === "own" ? sbOwnTip({ its: [it], sub: it.sub, d: it.t1 - it.t0 }) : sbTrackTip(it)); return; }
    const q = rowOf(e); if (q == null) { hideTip(); return; }
    const b = blocks[q]; showTip(e, `<b>${sbBlkName(b)}</b><br>+${fmtS(b.t0 - T.w0)} → +${fmtS(b.t1 - T.w0)} into the agent run, ${fmtS(b.t1 - b.t0)}<br><span class="muted">click for its details on the right</span>`);
  };
  svg.onpointerleave = () => { if (!drag) hideTip(); };
  svg.onpointerup = () => {
    if (!drag) return;
    const d = drag; drag = null; selD.hidden = true;
    if (Math.abs(d.b - d.a) > 4) { const tt = (px) => va + ((px - LBL) / (RW - LBL)) * (vb - va), a = tt(Math.min(d.a, d.b)), z = tt(Math.max(d.a, d.b)); SBV.trange = [a, Math.max(z, a + 0.001)]; swallow = true; sbxTurnChart(); }
  };
  svg.ondblclick = () => { if (SBV.trange) { SBV.trange = null; sbxTurnChart(); } };
  svg.onclick = (e) => { if (swallow) { swallow = false; return; } const q = rowOf(e); if (q != null) sbxTurnSet(q); };
  svg.onkeydown = (e) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    const q = SBV.turn + (e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1);
    if (blocks[q]) { sbxTurnSet(q); $("#sbtl svg")?.focus({ preventScroll: true }); }
  };
}
function sbxTurnSet(q) { SBV.turn = q; hideTip(); sbxTurnChart(); sbxTurnPanel(); }
// the side panel: one turn, its model call, its commands, its own time; each opens in the detail panel above
function sbxTurnPanel() {
  const el = $("#sbtp"), T = SBV.track, b = SBV.blocks?.[SBV.turn], C = R.sbx.C; if (!el || !b) return;
  const go = (it, s) => `<a href="#" class="tlp-go" data-i="${it.i}">${s}</a>`;
  const name = sbBlkName(b);
  let h = `<div class="tlp-h"><b>${name}</b> · +${fmtS(b.t0 - T.w0)} into the agent run, ${fmtS(b.t1 - b.t0)}</div>`;
  if (b.m) {
    const m = b.m;
    h += `<div class="tlp-s"><div class="tlp-k"><i class="kd" style="background:var(--k-model)"></i>model call <span class="mono">${fmtS(m.t1 - m.t0)}</span></div><div class="small">tokens <b>${m.p == null ? "–" : fmtI(m.p)}</b> in → <b>${m.c == null ? "–" : fmtI(m.c)}</b> out${m.st == null ? "" : String(m.st) === "200" ? " · HTTP 200" : ` · <b class="fl">HTTP ${esc(String(m.st))}</b>`} · ${go(m, "details and stacks")}</div></div>`;
  }
  if (b.cmds.length) {
    h += `<div class="tlp-s"><div class="tlp-k"><i class="kd" style="background:var(--k-cmd)"></i>${b.cmds.length} tool command${b.cmds.length === 1 ? "" : "s"}${T.host ? " (host exec calls)" : ""}</div><table class="tlp-t"><tbody>${b.cmds.map((c) => {
      if (c.host) { const rc = R.tl.A(c.j).rc; return `<tr><td class="mono">${go(c, esc(c.name))}</td><td class="n mono">${fmtS(c.t1 - c.t0)}</td><td class="n">${rc == null ? "–" : rc ? `<b class="fl">exit ${esc(rc)}</b>` : "exit 0"}</td><td></td></tr>`; }
      const rc = C.rc[c.c], w = sbWall(c.c), cpu = C.u[c.c] != null || C.s[c.c] != null ? (C.u[c.c] || 0) + (C.s[c.c] || 0) : null;
      const ex = c.noEnd ? `<span class="fl">no end</span>` : rc == null ? (sbRcUnk(c.c) ? `<span data-tip="${RC_UNK}">–</span>` : "–") : rc ? `<b class="fl">exit ${rc}</b>` : "exit 0";
      return `<tr><td class="mono">${go(c, esc(c.name))}</td><td class="n mono">${c.noEnd ? "–" : sbWallTxt(c.c)}</td><td class="n">${ex}</td><td class="n small">${cpu != null && w ? `CPU ${pct(clamp(cpu / w, 0, 9.99))}` : ""}</td></tr>`;
    }).join("")}</tbody></table></div>`;
  } else if (b.kind === "turn") h += `<div class="tlp-s small">${T.nT == null ? "Tool commands not recorded (no inside records)." : "No tool command in this turn."}</div>`;
  if (b.own.length) {
    const d = b.own.reduce((s, o) => s + o.t1 - o.t0, 0), sub = b.own.some((o) => o.sub === "rest") ? "rest" : b.kind === "turn" ? "between" : b.kind;
    h += `<div class="tlp-s"><div class="tlp-k"><i class="kd hw-own"></i>${OWN_LBL[sub]} <span class="mono">${fmtS(d)}</span>${b.own.length > 1 ? ` <span class="small">in ${b.own.length} stretches</span>` : ""}</div><div class="small">${OWN_TXT[sub]} · ${go(b.own.reduce((a, o) => (o.t1 - o.t0 > a.t1 - a.t0 ? o : a)), "stacks of the longest stretch")}</div></div>`;
  }
  h += `<div class="small faint tlp-n">${SBV.turn + 1} of ${SBV.blocks.length} · ←/→ on the chart for the ${SBV.turn ? "previous or " : ""}next</div>`;
  el.innerHTML = h;
  tipify(el);
  $$(".tlp-go", el).forEach((a) => (a.onclick = (e) => { e.preventDefault(); sbxPick(T.seq[+a.dataset.i]); $("#sbd").scrollIntoView({ block: "nearest" }); }));
}
// host calls folded per phase: how many, how long in all, the longest
function sbxHostSummary() {
  if (!R.tl) return "";
  const { T, A } = R.tl, r = SBV.cur, js = r.gs.flatMap((g) => R.sbx.calls.get(g) || []);
  const parts = SB_PH.map((p) => { const mine = js.filter((j) => A(j).phase === p); if (!mine.length) return ""; const L = mine.reduce((a, j) => (T.t1[j] - T.t0[j] > T.t1[a] - T.t0[a] ? j : a), mine[0]); const bad = mine.filter((j) => !T.ok[j] || (A(j).rc ?? 0) !== 0).length;
    return `<span><i class="kd" style="background:var(--ph-${p})"></i><b>${SB_PH_LABEL[p]}</b> ${mine.length} host call${mine.length === 1 ? "" : "s"}, ${fmtS(mine.reduce((a, j) => a + T.t1[j] - T.t0[j], 0))} in all, longest <span class="mono">${esc(T.names[T.name[L]])}</span> ${fmtS(T.t1[L] - T.t0[L])}${bad ? `, <b class="fl">${bad} failed</b>` : ""}</span>`; }).filter(Boolean);
  return parts.length ? `<div class="small sbx-hosts">${parts.join("")}</div>` : "";
}

// ---------------------------------------------------------------- timeline lane: sandboxes by state
// Counts are exact from the sandboxes table and the host calls (no telemetry needed, so an OpenEnv server profiled on its
// own gets the lane too): starting (hatched), idle (up, no call running), busy, stopping.
function sbSteps() {
  const X = R.sbx, S = X.S, ev = [], { T } = R.tl || {}, end = R.T;
  const add = (t0, t1, k) => { if (t0 == null) return; t1 = t1 ?? end; if (t1 > t0) { ev.push([t0, k, 1], [t1, k, -1]); } };
  for (let i = 0; i < S.sb.length; i++) {
    const a = S.t_ask[i], up = S.t_up[i], d0 = S.t_down0[i], d1 = S.t_down1[i], sw = S.start_wait[i] || 0;
    add(a, up ?? d0, "starting"); if (sw > 0) add(a, a + sw, "waiting");
    add(d0, d1, "stopping");
    if (up == null) continue;
    const upEnd = d0 ?? end, busy = [];
    for (const j of X.calls.get(S.sb[i]) || []) { const ph = R.tl.A(j).phase; if (ph !== "start" && ph !== "teardown") busy.push([Math.max(up, T.t0[j]), Math.min(upEnd, T.t1[j])]); }
    busy.sort((x, y) => x[0] - y[0]);
    const merged = []; for (const [p, q] of busy) { if (q <= p) continue; const m = merged[merged.length - 1]; if (m && p <= m[1]) m[1] = Math.max(m[1], q); else merged.push([p, q]); }
    add(up, upEnd, "up"); for (const [p, q] of merged) add(p, q, "busy");
  }
  ev.sort((x, y) => x[0] - y[0] || x[2] - y[2]);
  const cur = { starting: 0, waiting: 0, stopping: 0, up: 0, busy: 0 }, steps = [];
  for (const [t, k, d] of ev) { cur[k] += d; const s = { t, ...cur }; if (steps.length && steps[steps.length - 1].t === t) steps[steps.length - 1] = s; else steps.push(s); }
  X.max = arrMax(steps.map((s) => s.starting + s.up + s.stopping), 1);
  return steps;
}
// the lane's steps for [a, b] from their chunks (the overview's), then the lane again
function sbChunks(a, b) {
  const X = R.sbx, cs = X.chunks;
  const want = cs.filter((c, j) => c.t0 <= b && (cs[j + 1]?.t0 ?? Infinity) >= a && !c.p);
  for (const c of want) c.p = R.member(c.entry).then((v) => { c.st = v.t.map((t, k) => ({ t, starting: v.starting[k], waiting: v.waiting[k], stopping: v.stopping[k], up: v.up[k], busy: v.busy[k] })); if (R.sbx === X) drawLanes(); });
}
const sbChunkAt = (t) => { const cs = R.sbx.chunks; let lo = 0, hi = cs.length - 1, k = -1; while (lo <= hi) { const m = (lo + hi) >> 1; if (cs[m].t0 <= t) { k = m; lo = m + 1; } else hi = m - 1; } return k < 0 ? null : cs[k]; };
function sbAt(t) { const X = R.sbx, c = X.lite ? sbChunkAt(t) : null, st = c?.st || X.steps; let lo = 0, hi = st.length - 1, k = -1; while (lo <= hi) { const m = (lo + hi) >> 1; if (st[m].t <= t) { k = m; lo = m + 1; } else hi = m - 1; } return k < 0 ? { starting: 0, waiting: 0, stopping: 0, up: 0, busy: 0 } : st[k]; }
// the caps: one server's as it set them, several servers' as their sum (each server caps only its own sandboxes), with
// the text the lane and the chips quote: "8 servers × 48 = 384", or "48 + 48 + 40 = 136" when they differ
function sbCap() {
  const c = R.sbx?.caps || {}, by = R.sbx?.capsBy || {}, envs = numOnly(c.MAX_CONCURRENT_ENVS) || null, starts = numOnly(c.OPENENV_HARBOR_MAX_SANDBOX_STARTS) || null;
  const sum = (v, k) => { const b = Array.isArray(by[k]) ? by[k].filter((x) => typeof x === "number") : []; return b.length < 2 ? null : `${b.every((x) => x === b[0]) ? `${b.length} servers × ${b[0]}` : b.join(" + ")} = ${v}`; };
  const se = sum(envs, "MAX_CONCURRENT_ENVS"), ss = sum(starts, "OPENENV_HARBOR_MAX_SANDBOX_STARTS");
  return { envs, starts, several: !!(se || ss), envsTxt: se ? `sandbox cap: ${se}` : `MAX_CONCURRENT_ENVS = ${envs}`, startsTxt: ss ? `start slots: ${ss}` : `${starts} starts at once` };
}
// the lane's colors: the phase palette (busy = a call running, mostly the agent run), grey hatching for waiting
const SB_LANE = () => ({ busy: cssv("--ph-agent"), idle: `color-mix(in srgb, ${cssv("--ph-agent")} 30%, transparent)`, waiting: cssv("--muted"), starting: cssv("--ph-start"), stopping: cssv("--ph-teardown") });
function drawSandboxLane(ctx, X, r, v0, v1, clipL, w) {
  const Sx = R.sbx; if (!Sx) return;
  const cap = sbCap(), top = r.y + 16, hh = r.h - 18, base = top + hh, max = Math.max(Sx.max, cap.envs || 0), yv = (n) => base - (n / max) * hh;
  // a start that waits for a start slot is drawn as waiting only when the OpenEnv server has a cap
  const real = !!(cap.envs || cap.starts), L = SB_LANE();
  const order = [["busy", L.busy, false], ["idle", L.idle, false], ...(real ? [["waiting", L.waiting, true]] : []), ["starting", L.starting, true], ["stopping", L.stopping, false]];
  const val = (s, k) => (k === "idle" ? s.up - s.busy : k === "starting" && real ? s.starting - s.waiting : s[k]);
  const n = Math.ceil(w - clipL - 8), dt = (v1 - v0) / Math.max(1, n);
  if (Sx.lite && dt < Sx.laneDt) sbChunks(v0, v1);   // zoomed past the samples: the steps themselves
  for (let x = 0; x < n; x++) {
    const s = sbAt(v0 + (x + 0.5) * dt); let acc = 0;
    for (const [k, c, hat] of order) { const v = val(s, k); if (!v) continue; ctx.fillStyle = hat ? hatch(ctx, c) : c; ctx.fillRect(clipL + x, yv(acc + v), 1.05, yv(acc) - yv(acc + v)); acc += v; }
  }
  ctx.font = `11px ${cssv("--font-mono")}`; ctx.textBaseline = "alphabetic";
  if (cap.envs) { const y = Math.round(yv(cap.envs)) + 0.5; ctx.strokeStyle = cssv("--ink"); ctx.globalAlpha = 0.6; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(clipL, y); ctx.lineTo(w - 8, y); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1; }
  // a rollout shown from its sandbox view: its phases and its agent loop as a strip along the bottom of the lane
  const pr = TOOLS.pin?.ro != null && !Sx.lite ? Sx.byRo.get(TOOLS.pin.ro) : null, tk = pr ? sbTrack(pr) : null;
  if (tk) {
    const y = base - 11, ext = pr.ext, bar = (a, b, f, mw = 1) => { ctx.fillStyle = f; ctx.fillRect(X(a), y, Math.max(mw, X(b) - X(a)), 10); };
    ctx.fillStyle = cssv("--panel"); ctx.fillRect(X(pr.base), y - 2, X(pr.end) - X(pr.base), 14);
    for (const p of SB_PH) if (p !== "agent" && ext[p]) bar(ext[p][0], ext[p][1], cssv(`--ph-${p}`));
    for (const o of tk.own) bar(o.t0, o.t1, hatch(ctx, cssv("--k-own")));
    for (const it of tk.items) bar(it.t0, it.t1, cssv(it.kind === "model" ? "--k-model" : it.fail ? "--fail" : "--k-cmd"), 2);
  }
  const lbl = cap.envs ? `sandboxes, ${cap.envsTxt} (dashed)${cap.starts ? `, ${cap.startsTxt}` : ""}` : `sandboxes alive: up to ${fmtI(Sx.max)} (no cap set)`;
  const tw = ctx.measureText(lbl).width; ctx.fillStyle = cssv("--soft"); ctx.globalAlpha = 0.85; ctx.fillRect(clipL + 2, r.y + 1, tw + 6, 12); ctx.globalAlpha = 1;
  ctx.fillStyle = cssv("--muted"); ctx.fillText(lbl, clipL + 4, r.y + 11);
}
function sandboxLaneTip(card, t) {
  const s = sbAt(t), cap = sbCap(), alive = s.starting + s.up + s.stopping, L = SB_LANE();
  const nro = R.sbx.ros ? R.sbx.ros.filter((r) => r.base <= t && r.end >= t).length : 0;
  // the pinned rollout's strip: what it was doing at t
  const pr = TOOLS.pin?.ro != null && !R.sbx.lite ? R.sbx.byRo.get(TOOLS.pin.ro) : null, tk = pr && pr.base <= t && t <= pr.end ? sbTrack(pr) : null;
  let pin = "";
  if (tk) {
    const it = tk.items.find((x) => x.t0 <= t && t <= x.t1) || tk.own.find((x) => x.t0 <= t && t <= x.t1), ext = pr.ext, ph = SB_PH.find((p) => ext[p] && ext[p][0] <= t && t <= ext[p][1]);
    const what = !it ? (ph ? SB_PH_LABEL[ph] : "between phases") : it.kind === "model" ? `model call, turn ${it.n} (${fmtS(it.t1 - it.t0)})` : it.kind === "cmd" ? `tool command ${esc(it.name)} (${fmtS(it.t1 - it.t0)})` : `${OWN_LBL[it.sub]} (${fmtS(it.t1 - it.t0)})`;
    pin = `<br><b>Rollout ${pr.id}</b> <span class="muted">(the strip along the bottom)</span>: ${what}`;
  }
  const body = `${SW(L.busy)}<b>${s.busy}</b> busy (a call running)<br>${SW(L.idle)}<b>${s.up - s.busy}</b> idle (up, no call)<br>${SW(hatchCss(L.starting))}<b>${s.starting}</b> starting${s.waiting ? `, of which ${s.waiting} waiting for a start slot` : ""}<br>${SW(L.stopping)}<b>${s.stopping}</b> stopping${cap.envs ? (cap.several ? `<br>The OpenEnv servers take at most ${cap.envs} sessions at once together (${esc(cap.envsTxt)}, each server's MAX_CONCURRENT_ENVS).` : `<br>The OpenEnv server takes at most ${cap.envs} sessions at once (MAX_CONCURRENT_ENVS).`) : ""}${pin}${nro ? `<br><span class="muted">Click to list the ${nro} rollout${nro === 1 ? "" : "s"} alive here.</span>` : ""}`;
  return card(L.busy, `${alive} sandbox${alive === 1 ? "" : "es"} alive`, body);
}
function sbLaneLegend() {
  const L = SB_LANE(), cap = sbCap();
  return `<span class="sep">sandboxes:</span><span><i style="background:${L.busy}"></i>busy (a call running)</span><span><i style="background:${L.idle}"></i>idle</span><span><i style="background:${hatchCss(L.starting)}"></i>starting</span>${cap.envs || cap.starts ? `<span><i style="background:${hatchCss(L.waiting)}"></i>waiting for a start slot</span>` : ""}<span><i style="background:${L.stopping}"></i>stopping</span>`
    + `<div class="tl-note" style="border-left-color:var(--ph-agent)"><b>Sandboxes lane.</b> How many sandboxes are alive, stacked by state: busy while the OpenEnv server runs a call in them (setup, the agent run, grading), idle while up with no call, starting from the moment one is asked for until it is up, stopping until it is gone. ${cap.envs ? `The dashed line is ${cap.several ? `the sum of the OpenEnv servers' MAX_CONCURRENT_ENVS, ${esc(cap.envsTxt)}` : `the OpenEnv server's MAX_CONCURRENT_ENVS = ${cap.envs}`}; grey hatching is sandboxes asked for and waiting for a start slot.` : cap.starts ? `The OpenEnv server${cap.several ? "s allow" : " allows"} ${esc(cap.startsTxt)} sandbox starts at once; grey hatching is sandboxes waiting for a start slot.` : "No cap was set on the OpenEnv server, so there is no line and nothing to wait for."} Click the lane to list the rollouts alive at that moment in the drilldown's Sandboxes section. A rollout shown here from its sandbox view (Show on the timeline) draws its phases and its agent loop along the bottom of the lane: magenta model calls, blue tool commands, grey hatching the agent's own time.</div>`;
}
// a slow sandbox start or agent install: the median of r.ph over the rollouts that have the phase, above 3 s, and the
// OpenEnv server's loop lag when it is high; measured facts only (the builder's slow_phases says the same from the
// sandboxes table, for `agprof check`). `html`: the lag's pointer is a button to the OpenEnv server's section
function sbSlowStart(html = true) {
  const { start, setup } = sbSum().med, doc = "(docs/SANDBOX.md, Making sandboxes start fast)", out = [];
  const lag = srvLagLine(html), tail = (lag ? "; " + lag : "") + " " + doc;
  if (start > 3) out.push(`Sandbox start takes ${fmtS(start)} (median)${tail}`);
  if (setup > 3) out.push(`Agent install takes ${fmtS(setup)} (median)${tail}`);
  return out;
}
// a phase-ranked bottleneck line for a sandbox run (every rollout's time is a sandbox call, so "running tools" says nothing)
// the rollouts' phases summed, and the medians of start and install: the overview's until the tables are read
function sbSum() {
  const X = R.sbx; if (X.lite) return X.head.sum;
  if (X.sum) return X.sum;
  const ros = X.ros, tot = {}, med = (k) => { const v = ros.map((r) => r.ph[k]).filter((x) => x > 0); return v.length ? quant(v, 0.5) : null; };
  for (const r of ros) for (const p of ["wait", ...SB_PH]) tot[p] = (tot[p] || 0) + r.ph[p];
  return (X.sum = { n: ros.length, wall: ros.reduce((a, r) => a + r.wall, 0), tot, med: { start: med("start"), setup: med("setup") } });
}
function sbFinding() {
  if (!R.sbx) return null;
  const { n, wall, tot } = sbSum(); if (!n || !wall) return null;
  const [p, v] = Object.entries(tot).sort((a, b) => b[1] - a[1])[0], name = p === "wait" ? "waiting for a sandbox start slot" : `sandbox ${SB_PH_LABEL[p]}`;
  return [v / wall, { h: `${name[0].toUpperCase() + name.slice(1)} takes ${pct(v / wall)} of rollout time`, p: `${fmtS(v / n)} per rollout on average, over ${n} rollouts with a sandbox.${(() => { const nx = Object.entries(tot).filter(([k, x]) => k !== p && x / wall > 0.05).sort((a, b) => b[1] - a[1]).map(([k, x]) => `${k === "wait" ? "start-slot wait" : SB_PH_LABEL[k]} ${pct(x / wall)}`); return nx.length ? ` Next: ${nx.join(", ")}.` : ""; })()}${sbSlowStart(false).map((f) => ` ${f}.`).join("")}`, go: { sbx: true }, btn: "Show the sandboxes" }];
}

// ---------------------------------------------------------------- the OpenEnv server (extra/envsrv.json)
// the servers, with only numbers where numbers are drawn (a bundle from anyone)
function prepSrv() {
  const nums = (a, k) => (Array.isArray(a) ? a.filter((x) => Array.isArray(x) && x.length >= k && x.slice(0, k).every((v) => typeof v === "number")) : []);
  const n = (v) => (typeof v === "number" && isFinite(v) ? v : null);
  R.srv = (R.envsrv?.servers || []).filter((s) => s && typeof s === "object").map((s, i) => ({
    i, key: "envsrv_" + i, lag: nums(s.lag, 2), cpu: nums(s.cpu, 3), span_s: n(s.span_s) || 0, lag_n: n(s.lag_n) || 0, lag_s: n(s.lag_s) || 0,
    lag_max_s: n(s.lag_max_s), cpu_share: n(s.cpu_share), trials: n(s.trials) || 0, sandboxes: n(s.sandboxes) || 0, model_calls: n(s.model_calls) || 0,
    name: typeof s.name === "string" ? s.name : "", host: n(s.host), pid: n(s.pid), dmax: nums(s.lag, 2).reduce((m, x) => Math.max(m, x[1]), 0),
    caps: { envs: n(s.caps?.MAX_CONCURRENT_ENVS), starts: n(s.caps?.OPENENV_HARBOR_MAX_SANDBOX_STARTS) },
    stalls: prepStalls(s.stalls),
    stacks: s.stacks && typeof s.stacks === "object" ? { how: s.stacks.how, why: s.stacks.why, samples: n(s.stacks.samples), busy: n(s.stacks.busy), window: nums([s.stacks.window], 2)[0] || [0, 0] } : null,
  }));
  // the summary row of several servers: every server's stalls, each tagged with its server, and no CPU line
  R.srvAll = { key: null, cpu: [], lag: R.srv.flatMap((s) => s.lag.map(([t, d]) => [t, d, s.i])).sort((a, b) => a[0] - b[0]), dmax: Math.max(0, ...R.srv.map((s) => s.dmax)) };
}
// One OpenEnv server per `agprof exec --out` process: `lag` [[t, s]] the stalls of its event loop (the loop
// woke a 100 ms heartbeat late by s), `cpu` [[t0, t1, share]] the CPU time of the loop's thread, and the numbers below.
// Its py-spy run is the flame `envsrv_<i>` (the loop's thread only).
const SRV_HIGH_SHARE = 0.02, SRV_HIGH_MAX = 0.5, SRV_IDLE = "event loop idle (waiting for I/O)";   // build/sandbox.py LAG_HIGH_*: from here the slow findings name the lag
const srvName = (s) => (R.srv.length > 1 ? `OpenEnv server ${s.i}` : "OpenEnv server");   // s.i: a number (prepSrv)
const srvHigh = (s) => s.lag_s >= SRV_HIGH_SHARE * Math.max(1e-9, s.span_s) || (s.lag_max_s || 0) >= SRV_HIGH_MAX;
// the measured lag line the slow findings carry (the builder's lag_line says the same for `agprof check`)
// html: the pointer to the lane is a button that opens the server's section
function srvLagLine(html = true) {
  const hi = R.srv.filter(srvHigh); if (!hi.length) return "";
  return hi.map((s) => `the OpenEnv server${R.srv.length > 1 ? " " + s.i : ""} event loop was blocked ${fmtS(s.lag_s)} in total over ${fmtI(s.lag_n)} stalls (${pct(s.lag_s / Math.max(1e-9, s.span_s))} of its ${fmtS(s.span_s)}), max ${fmtS(s.lag_max_s)}`).join("; ") + (html ? ` (<button class="lnk srv-go" data-srv="${esc(hi[0].key)}">OpenEnv server lane</button>)` : " (OpenEnv server lane)");
}
// the stalls of one server between a and b: how many, and the blocked time inside [a, b]
function srvIn(s, a, b) {
  let n = 0, tot = 0;
  for (const [t, d] of s.lag) { const v = Math.min(b, t + d) - Math.max(a, t); if (v > 0) { n++; tot += v; } }
  return { n, tot };
}
function srvWire(el) { $$(".srv-go", el).forEach((b) => (b.onclick = (e) => { e.stopPropagation(); srvOpen(+b.dataset.srv.slice(7)); })); }
// the OpenEnv servers' drilldown section: SRVV.cur is the server open (an index into R.srv), null for the table
const SRVV = { cur: null, sort: "lag_s", desc: true };
function srvOpen(i) { SRVV.cur = i; select("envsrv"); }
// ← All OpenEnv servers, ‹ previous, next ›: the list's order, going round at its ends
function srvNav(s) {
  if (R.srv.length < 2) return "";
  const l = srvList(), k = l.indexOf(s);
  return `<div class="srv-nav" style="display:flex;gap:8px;align-items:center;margin:0 0 8px"><button class="srv-back">← All OpenEnv servers</button><button class="srv-prev" data-i="${l[(k - 1 + l.length) % l.length].i}">‹ previous</button><button class="srv-next" data-i="${l[(k + 1) % l.length].i}">next ›</button><span class="small">server <b>${k + 1}</b> of ${l.length} in the table's order</span></div>`;
}
function srvNavWire(p) {
  const tab = DRILL.tab, b = $(".srv-back", p); if (!b) return;
  b.onclick = () => { SRVV.cur = null; DRILL.tab = "all"; renderDrill(); };
  // the same tab on the next server (renderDrill falls back to its first tab when that server has no CPU stacks)
  $$(".srv-prev, .srv-next", p).forEach((x) => (x.onclick = () => { SRVV.cur = +x.dataset.i; DRILL.tab = tab.startsWith("cpu:") ? "cpu:envsrv_" + SRVV.cur : tab; renderDrill(); }));
}
const SRV_COLS = [["i", "server", (s) => s.i], ["cap", "sandbox cap", (s) => s.caps.envs], ["trials", "sessions", (s) => s.trials], ["sandboxes", "sandboxes", (s) => s.sandboxes], ["model_calls", "model calls", (s) => s.model_calls], ["busy", "loop busy", (s) => s.stacks?.busy], ["cpu_share", "loop thread CPU", (s) => s.cpu_share], ["lag_s", "blocked, total", (s) => s.lag_s], ["lag_max_s", "longest stall", (s) => s.lag_max_s], ["lag_n", "stalls", (s) => s.lag_n]];
function srvList() {
  const f = (SRV_COLS.find((c) => c[0] === SRVV.sort) || SRV_COLS[7])[2], d = SRVV.desc ? -1 : 1;
  return R.srv.slice().sort((a, b) => ((f(a) ?? -1) - (f(b) ?? -1)) * d || a.i - b.i);
}
function paneSrvTable(p) {
  // the host as an index (host names stay out of bundles), with the pid; older captures have no host
  const fmt = { i: (s) => `<b>OpenEnv server ${s.i}</b> <span class="small mono">${s.host != null ? `host ${s.host} · pid ${fmtI(s.pid)}` : esc(s.name)}</span>`,
    cap: (s) => (s.caps.envs != null ? fmtI(s.caps.envs) : "–") + (s.caps.starts != null ? ` <span class="faint">${fmtI(s.caps.starts)} starts</span>` : ""), trials: (s) => fmtI(s.trials), sandboxes: (s) => fmtI(s.sandboxes), model_calls: (s) => (s.model_calls ? fmtI(s.model_calls) : "–"),
    busy: (s) => (s.stacks?.busy != null ? pct(s.stacks.busy) : "–"), cpu_share: (s) => pct(s.cpu_share), lag_s: (s) => `${fmtS(s.lag_s)} <span class="faint">${pct(s.lag_s / Math.max(1e-9, s.span_s))}</span>`, lag_max_s: (s) => fmtS(s.lag_max_s ?? 0), lag_n: (s) => fmtI(s.lag_n) };
  const [srvRows, srvBar] = pgRows("srv", srvList(), SRVV.sort + SRVV.desc);
  const th = ([k, l]) => `<th class="${k === "i" ? "" : "n"}" aria-sort="${SRVV.sort === k ? (SRVV.desc ? "descending" : "ascending") : "none"}"><button class="srv-sort" data-s="${k}">${l}${SRVV.sort === k ? (SRVV.desc ? " ↓" : " ↑") : ""}</button></th>`;
  p.innerHTML = `<p class="small">One row per OpenEnv server under <code>agprof exec --out</code>: its host (numbered in this capture) and pid, its MAX_CONCURRENT_ENVS (and start slots when set), the sessions (trials) and sandboxes it ran, the model calls through its capture proxy, its event loop's busy share in its own py-spy samples, the CPU of its loop thread, and its loop's stalls (a 100 ms heartbeat woken 50 ms or more late). Click a header to sort, a row to open the server.</p>
  <table class="ttab srv-tab"><thead><tr>${SRV_COLS.map(th).join("")}</tr></thead><tbody>${srvRows.map((s) => `<tr data-srv="${s.i}" tabindex="0">${SRV_COLS.map(([k]) => `<td class="${k === "i" ? "" : "n"}">${fmt[k](s)}</td>`).join("")}</tr>`).join("")}</tbody></table>${srvBar}`;
  $$(".srv-sort", p).forEach((b) => (b.onclick = () => { if (SRVV.sort === b.dataset.s) SRVV.desc = !SRVV.desc; else { SRVV.sort = b.dataset.s; SRVV.desc = b.dataset.s !== "i"; } paneSrvTable(p); }));
  $$("tr[data-srv]", p).forEach((tr) => { tr.onclick = () => srvOpen(+tr.dataset.srv); tr.onkeydown = (e) => { if (e.key === "Enter") srvOpen(+tr.dataset.srv); }; });
}
function drawSrvLane(ctx, X, r, v0, v1, clipL, w) {
  const s = r.srv, c = cssv("--c-wait");
  // the first index whose key is >= x, in an array sorted by that key
  const first = (a, x, key) => { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (key(a[m]) < x) lo = m + 1; else hi = m; } return lo; };
  // stalls: a heat strip, darker the longer the loop was blocked (1 s and more is full), as the rollout worker's lane.
  // Only the stalls in view (sorted by start: from v0 less the longest stall), and a stall under a pixel wide keeps only
  // the longest one of its pixel column
  ctx.fillStyle = c;
  const col = new Float32Array(Math.ceil(w) + 1);
  for (let k = first(s.lag, v0 - s.dmax, (x) => x[0]); k < s.lag.length && s.lag[k][0] <= v1; k++) {
    const [t, d] = s.lag[k]; if (t + d < v0) continue;
    const a = X(t), b = X(t + d);
    if (b - a >= 1) { ctx.globalAlpha = clamp(d, 0.06, 1); ctx.fillRect(a, r.y, b - a, r.h); } else { const x = Math.floor(a); if (x >= 0 && x < col.length) col[x] = Math.max(col[x], d); }
  }
  for (let x = 0; x < col.length; x++) if (col[x]) { ctx.globalAlpha = clamp(col[x], 0.06, 1); ctx.fillRect(x, r.y, 1, r.h); }
  ctx.globalAlpha = 1;
  // the loop thread's CPU share, a line from the bottom (0) to the top (one full core); one sample a second, in order
  if (s.cpu.length) {
    ctx.strokeStyle = cssv("--ink"); ctx.globalAlpha = 0.7; ctx.lineWidth = 1.2; ctx.beginPath(); let on = false;
    for (let k = first(s.cpu, v0, (x) => x[1]); k < s.cpu.length && s.cpu[k][0] <= v1; k++) { const [t0, t1, sh] = s.cpu[k]; const y = r.y + r.h - sh * (r.h - 2) - 1; if (!on) { ctx.moveTo(X(t0), y); on = true; } else ctx.lineTo(X(t0), y); ctx.lineTo(X(t1), y); }
    ctx.stroke(); ctx.globalAlpha = 1;
  }
}
function srvLaneTip(card, r, t) {
  if (r.group) {
    const on = r.srv.lag.filter(([a, d]) => a <= t && a + d >= t), near = r.srv.lag.filter(([a, d]) => a + d >= t - 5 && a <= t + 5);
    const body = on.length ? on.map(([a, d, i]) => `server ${i}: blocked ${fmtS(d)} (${fmtS(a)} → ${fmtS(a + d)})`).join("<br>") : "No server's event loop was blocked at this moment.";
    return card(on.length ? cssv("--c-wait") : cssv("--soft"), on.length ? `${on.length} of ${R.srv.length} servers blocked` : "no server blocked here", `${body}<br>Click to ${R.srvOpen ? "fold the servers into this row" : "show one row per server"}.`, `${fmtI(near.length)} stalls over all servers within ±5 s`);
  }
  const s = r.srv, st = s.lag.find(([a, d]) => a <= t && a + d >= t), cp = s.cpu.find(([a, b]) => a <= t && b >= t);
  const near = srvIn(s, t - 5, t + 5);
  const cpu = cp ? `The loop's thread was on CPU ${pct(cp[2])} of ${fmtS(cp[0])} → ${fmtS(cp[1])}.` : "";
  return st ? card(cssv("--c-wait"), `blocked ${fmtS(st[1])}`, `The OpenEnv server's event loop ran code that did not yield from ${fmtS(st[0])} to ${fmtS(st[0] + st[1])}: every sandbox call it serves (start, exec, stop, the model-call proxy) waited. ${cpu}`, `${fmtI(near.n)} stalls, ${fmtS(near.tot)} blocked within ±5 s`)
    : card(cssv("--soft"), "not blocked here", `No stall of the OpenEnv server's event loop at this moment (a stall is a 100 ms heartbeat woken 50 ms late or more). ${cpu}`, near.n ? `${fmtI(near.n)} stalls, ${fmtS(near.tot)} blocked within ±5 s` : "");
}
function srvLegend() {
  if (!R.srv.length) return "";
  return `<span class="sep">OpenEnv server event loop:</span><span><i style="background:var(--c-wait)"></i>blocked (darker = longer, 1 s and more full)</span>${R.srv.some((s) => s.cpu.length) ? `<span><i style="background:var(--ink);height:2px;vertical-align:3px"></i>loop thread on CPU (bottom 0, top one core)</span>` : ""}`
    + `<div class="tl-note" style="border-left-color:var(--c-wait)"><b>OpenEnv server event loop lane.</b> The OpenEnv server runs every sandbox's start, commands, file copies and stop, and proxies the agents' model calls, on one asyncio event loop in one thread. Red marks the moments that loop was blocked: a heartbeat task asked to wake after 100 ms and woke 50 ms or more late, so nothing else on the loop ran meanwhile.${R.srv.some((s) => s.cpu.length) ? " The line is the CPU time of the loop's thread, once a second." : ""} ${R.srv.length > 1 ? ` With ${R.srv.length} servers the lane is one row with every server's stalls; click it for one row per server, and click a server's row for its view.` : " Click the lane for the server's view: its stalls and its CPU stacks."}</div>`;
}
function paneSrvLoop(p, s) {
  if (!R.flames?.[s.key]) p.innerHTML = `<p class="small">No event loop flame: ${s.stacks?.why ? esc(s.stacks.why) : "the server did not sample itself (an older capture, or it stopped before its window)"}.</p>`;
  const q = document.createElement("div"); p.appendChild(q);
  // an older capture has the stalls' times only (`lag`)
  paneStalls(q, s.stalls || prepStalls({ stalls: s.lag.map(([t, d]) => ({ t, d })) }), s.key);
}
