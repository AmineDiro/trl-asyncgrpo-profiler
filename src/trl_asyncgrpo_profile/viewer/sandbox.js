// ---------------------------------------------------------------- sandboxes: what a rollout's sandbox did, inside and out
// R.sandboxes: one row per sandbox (columns). R.sbcmds: commands run inside (nested by parent pid), on the host clock.
// R.sbprocs: processes seen inside (the longest per sandbox; the rest folded by name). R.sbstacks: py-spy samples of the
// Python processes inside sampled sandboxes, one row per (chunk, stack), frames interned. docs/SANDBOX.md has the columns.
// Nothing here draws a value the bundle does not have: a sandbox with no inside records has no command rows.
const SB_PHASES = [["start", "starting", "--c-collate"], ["setup", "setup", "--c-opt"], ["agent", "agent", "--c-score"], ["download", "download", "--c-xfer"],
  ["grade", "grade", "--c-fwd"], ["teardown", "teardown", "--c-other"], ["exec", "exec", "--c-bwd"]];
const sbPhaseColor = (ph) => cssv((SB_PHASES.find((p) => p[0] === ph) || SB_PHASES[6])[2]);
const sbCol = (o, k, i) => (o && o[k] ? o[k][i] : undefined);

function prepSandbox() {
  const S = R.sandboxes;
  if (!S?.sb?.length) { R.sbx = null; return; }
  const X = (R.sbx = { S, C: R.sbcmds || null, P: R.sbprocs || null, K: R.sbstacks || null, row: new Map(), cmds: new Map(), kids: new Map(), procs: new Map(), loose: new Map(), calls: new Map(), stk: new Map() });
  S.sb.forEach((g, i) => X.row.set(g, i));
  const C = X.C, P = X.P;
  if (C) for (let i = 0; i < C.sb.length; i++) {
    if (!X.cmds.has(C.sb[i])) X.cmds.set(C.sb[i], []);
    if (C.parent[i] == null) X.cmds.get(C.sb[i]).push(i);
    else { if (!X.kids.has(C.parent[i])) X.kids.set(C.parent[i], []); X.kids.get(C.parent[i]).push(i); }
  }
  if (P) for (let i = 0; i < P.sb.length; i++) {
    const m = P.cmd[i] == null ? X.loose : X.procs, k = P.cmd[i] == null ? P.sb[i] : P.cmd[i];
    if (!m.has(k)) m.set(k, []); m.get(k).push(i);
  }
  if (X.K) for (let i = 0; i < X.K.sb.length; i++) { const g = X.K.sb[i]; if (!X.stk.has(g)) X.stk.set(g, []); X.stk.get(g).push(i); }
  // host calls per sandbox (start, exec, upload, stop), from the tool table
  if (R.tl) { const { T, A } = R.tl; for (let i = 0; i < R.tl.n; i++) { const a = A(i); if (a.src !== "sandbox" || a.sb == null) continue; if (!X.calls.has(a.sb)) X.calls.set(a.sb, []); X.calls.get(a.sb).push(i); } }
  X.caps = R.meta?.summary?.sandbox?.caps || {};
  X.steps = sbSteps();
}
// the order commands are listed in: depth first, each level by start time
function sbTree(sb) {
  const X = R.sbx, C = X.C, out = [], t0 = (i) => C.t0[i] ?? Infinity;
  const walk = (ids, guard) => { for (const i of ids.slice().sort((a, b) => t0(a) - t0(b))) { out.push(i); if (guard < 64) walk(X.kids.get(i) || [], guard + 1); } };
  walk(X.cmds.get(sb) || [], 0);
  return out;
}
function sbClock(i) {
  const S = R.sbx.S, clk = S.clk[i];
  if (clk === "sb") return `sandbox clock aligned to ±${Math.max(1, Math.round(((S.clk_hi[i] - S.clk_lo[i]) / 2) * 1000))} ms from ${S.clk_n[i]} pull${S.clk_n[i] === 1 ? "" : "s"}`;
  if (clk === "dur") return "durations only: the sandbox clock could not be aligned, positions inside are a guess";
  return "same clock as the host";
}
const LEVEL_TXT = { full: "everything", "no-cgroup": "commands and processes, no cgroup of its own", durations: "commands and processes, durations only",
  host: "host-side calls only", open: "still running when the capture ended", partial: "inside records cut", lost: "inside records lost" };
function sbNote(i) {
  const S = R.sbx.S, n = S.n_cmd?.[i];
  return `sandbox ${S.sb[i]} · ${S.backend[i] || "?"} · level <b>${esc(S.level[i])}</b>${S.why[i] ? ` (${esc(S.why[i])})` : ""}${n != null ? ` · ${n} commands, ${S.n_proc[i]} processes inside · ${sbClock(i)}` : ""}${sbStkNote(i)}`;
}
// stacks: not asked for this sandbox -> nothing; on -> how many samples; off -> why
function sbStkNote(i) {
  const S = R.sbx.S, on = S.stk?.[i];
  if (on == null) return "";
  if (!on || !S.stk_n[i]) return ` · stacks off: ${esc(S.stk_why[i] || "no samples came back")}`;
  return ` · stacks: ${fmtI(S.stk_n[i])} samples at ${S.stk_rate[i]} Hz${S.stk_why[i] ? ` (then off: ${esc(S.stk_why[i])})` : ""}`;
}

// ---------------------------------------------------------------- One rollout: a sandbox lane, its commands, their processes
// Drawn under the rollout's lanes on the same time axis [a, b] and left margin L.
function sbRolloutRows(ro, a, b) {
  const X = R.sbx; if (!X) return [];
  const k = R.tl.roIdx.get(ro), gs = (R.rollouts.sb?.[k] || []).filter((g) => X.row.has(g)), rows = [];
  for (const g of gs) {
    const i = X.row.get(g);
    rows.push({ kind: "note", h: 20, i });
    rows.push({ kind: "lane", h: 24, i, g, label: `sandbox ${g}` });
    const tree = X.C ? sbTree(g) : [], cap = 160;
    for (const c of tree.slice(0, cap)) {
      rows.push({ kind: "cmd", h: 18, c, i });
      for (const p of (X.procs.get(c) || []).slice(0, 6)) rows.push({ kind: "proc", h: 14, p, i });
    }
    if (tree.length > cap) rows.push({ kind: "more", h: 16, n: tree.length - cap });
    const loose = X.loose.get(g) || [];
    if (loose.length) { rows.push({ kind: "head", h: 16, text: "processes outside the agent's commands (setup, grading, the kit's poller)" }); for (const p of loose.slice(0, 12)) rows.push({ kind: "proc", h: 14, p, i, loose: true }); }
  }
  return rows;
}
function drawSbRows(ctx, rows, y0, X, L, w, a, b, hits) {
  const Sx = R.sbx, S = Sx.S, C = Sx.C, P = Sx.P, { T, A } = R.tl;
  let y = y0;
  const clipX = (t) => clamp(X(t), L, w - 6);
  for (const r of rows) {
    ctx.textBaseline = "middle";
    if (r.kind === "note") {
      ctx.fillStyle = cssv("--muted"); ctx.font = `12px ${cssv("--font-sans")}`;
      const txt = sbNote(r.i).replace(/<[^>]+>/g, "");
      ctx.fillText(txt.length > 180 ? txt.slice(0, 179) + "…" : txt, 2, y + r.h / 2 + 1);
    } else if (r.kind === "lane") {
      ctx.fillStyle = cssv("--ink"); ctx.font = `11.5px ${cssv("--font-mono")}`; ctx.fillText(r.label, 2, y + r.h / 2);
      ctx.fillStyle = cssv("--soft"); ctx.fillRect(L, y + 2, w - L - 6, r.h - 4);
      for (const j of Sx.calls.get(r.g) || []) {
        const ph = A(j).phase || "exec", col = sbPhaseColor(ph), yy = y + 3, hh = r.h - 6;
        if (T.t1[j] < a || T.tq[j] > b) continue;
        if (T.t0[j] > T.tq[j]) { ctx.fillStyle = hatch(ctx, cssv("--c-wait")); ctx.fillRect(clipX(T.tq[j]), yy, Math.max(1, clipX(T.t0[j]) - clipX(T.tq[j])), hh); }   // waiting for a start slot
        ctx.fillStyle = ph === "start" ? hatch(ctx, col) : col; ctx.fillRect(clipX(T.t0[j]), yy, Math.max(1.5, clipX(T.t1[j]) - clipX(T.t0[j])), hh);
        hits.push([clipX(T.tq[j]), y, Math.max(2, clipX(T.t1[j]) - clipX(T.tq[j])), r.h, sbCallTip(j)]);
      }
      if (S.alive_at_end[r.i]) { const x0 = clipX(Math.max(S.t_ask[r.i] ?? a, a)); ctx.strokeStyle = cssv("--heat3"); ctx.setLineDash([3, 3]); ctx.strokeRect(x0 + 0.5, y + 2.5, w - 6 - x0 - 1, r.h - 5); ctx.setLineDash([]); }
    } else if (r.kind === "cmd") {
      const c = r.c, ind = Math.min(C.depth[c], 8) * 9, fail = C.rc[c] != null && C.rc[c] !== 0, dur = S.clk[r.i] === "dur";
      ctx.font = `12px ${cssv("--font-mono")}`; ctx.fillStyle = fail ? cssv("--heat3") : cssv("--ink");
      const lbl = `${C.name[c]}${fail ? ` rc=${C.rc[c]}` : ""}`, room = Math.floor((L - 6 - ind) / 7.3);
      ctx.fillText(lbl.length > room ? lbl.slice(0, Math.max(1, room - 1)) + "…" : lbl, 4 + ind, y + r.h / 2);
      const t0 = C.t0[c], t1 = C.t1[c] ?? Math.min(b, S.t_down0[r.i] ?? b);
      if (t0 == null || t1 < a || t0 > b) { y += r.h; continue; }
      const x0 = clipX(t0), x1 = Math.max(x0 + 1.5, clipX(t1)), col = C.run[c] ? cssv("--c-score") : cssv("--c-bwd");
      ctx.fillStyle = col; ctx.globalAlpha = C.run[c] ? 0.35 : 0.9; ctx.fillRect(x0, y + 2, x1 - x0, r.h - 4); ctx.globalAlpha = 1;
      if (C.open[c]) { const g = ctx.createLinearGradient(x1 - 12, 0, x1, 0); g.addColorStop(0, col); g.addColorStop(1, "transparent"); ctx.fillStyle = g; ctx.fillRect(x1 - 12, y + 2, 12, r.h - 4); }
      if (fail) { ctx.fillStyle = cssv("--heat3"); ctx.fillRect(x0 - 1, y + 1, 3, r.h - 2); ctx.strokeStyle = cssv("--heat3"); ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, y + 1.5, Math.max(1, x1 - x0 - 1), r.h - 3); }
      if (dur) { ctx.strokeStyle = cssv("--ink"); ctx.setLineDash([2, 2]); ctx.strokeRect(x0 + 0.5, y + 1.5, Math.max(1, x1 - x0 - 1), r.h - 3); ctx.setLineDash([]); }
      hits.push([x0, y, x1 - x0, r.h, sbCmdTip(c, r.i), c]);
    } else if (r.kind === "proc") {
      const p = r.p, ind = r.loose ? 9 : (Math.min(C?.depth[P.cmd[p]] ?? 0, 8) + 1) * 9;
      ctx.font = `11px ${cssv("--font-mono")}`; ctx.fillStyle = cssv("--muted");
      ctx.fillText(`· ${P.comm[p] || "?"}`.slice(0, Math.floor((L - 6 - ind) / 6.7)), 4 + ind, y + r.h / 2);
      const t0 = P.t0[p] ?? P.t1[p], t1 = P.t1[p] ?? b, hi = P.t1_hi[p];
      if (t0 == null || t1 < a || t0 > b) { y += r.h; continue; }
      const x0 = clipX(t0), x1 = Math.max(x0 + 1, clipX(t1)), col = cssv("--c-opt"), wall = Math.max(1e-6, t1 - t0), cpu = (P.u[p] || 0) + (P.s[p] || 0);
      // off-CPU hatched, the on-CPU share solid (how much, not when: the poller gives a process's CPU total)
      ctx.fillStyle = hatch(ctx, col); ctx.fillRect(x0, y + 2, x1 - x0, r.h - 4);
      if (P.u[p] != null) { ctx.fillStyle = col; ctx.fillRect(x0, y + 2, (x1 - x0) * clamp(cpu / wall, 0, 1), r.h - 4); }
      if (hi != null && hi > t1) { const xh = clipX(hi), g = ctx.createLinearGradient(x1, 0, xh, 0); g.addColorStop(0, col); g.addColorStop(1, "transparent"); ctx.globalAlpha = 0.6; ctx.fillStyle = g; ctx.fillRect(x1, y + 2, Math.max(1, xh - x1), r.h - 4); ctx.globalAlpha = 1; }
      else if (P.open[p]) { const g = ctx.createLinearGradient(x1 - 10, 0, x1, 0); g.addColorStop(0, col); g.addColorStop(1, "transparent"); ctx.fillStyle = g; ctx.fillRect(x1 - 10, y + 2, 10, r.h - 4); }
      hits.push([x0, y, Math.max(2, (hi != null ? clipX(hi) : x1) - x0), r.h, sbProcTip(p, r.i)]);
    } else if (r.kind === "more" || r.kind === "head") {
      ctx.fillStyle = cssv("--muted"); ctx.font = `11px ${cssv("--font-sans")}`;
      ctx.fillText(r.kind === "more" ? `${r.n} more commands: see the list below` : r.text, 4, y + r.h / 2 + 1);
    }
    y += r.h;
  }
  ctx.textBaseline = "alphabetic";
  return y;
}
function sbCallTip(j) {
  const { T, A } = R.tl, a = A(j), wait = T.t0[j] - T.tq[j];
  return `${SW(sbPhaseColor(a.phase))}<b>${esc(T.names[T.name[j]])}</b> <span class="muted">phase ${esc(String(a.phase || "exec"))}, sandbox ${a.sb}</span><br>${wait > 0.0005 ? `waited <b>${fmtS(wait)}</b>${a.phase === "start" ? " for a start slot" : ""}, ` : ""}took <b>${fmtS(T.t1[j] - T.t0[j])}</b>${a.rc != null ? `, exit code ${a.rc}` : ""}${a.in_ms != null ? `<br>${fmtS(a.in_ms / 1000)} inside the sandbox (its server's own time), ${fmtS(T.t1[j] - T.t0[j] - a.in_ms / 1000)} round trip` : ""}${a.error ? `<br><span class="r">${esc(String(a.error))}</span>` : ""}<br><span class="mono">${fmtS(T.tq[j])} → ${fmtS(T.t1[j])}</span>`;
}
function sbCmdTip(c, i) {
  const C = R.sbx.C, S = R.sbx.S, cpu = C.u[c] != null || C.s[c] != null ? (C.u[c] || 0) + (C.s[c] || 0) : null, wall = C.t1[c] != null ? C.t1[c] - C.t0[c] : null;
  const unc = C.unc[c] > 0.0005 ? ` ±${fmtS(C.unc[c])}` : "";
  return `${SW(C.rc[c] ? cssv("--heat3") : cssv("--c-bwd"))}<b>${esc(C.name[c])}</b>${C.run[c] ? " <span class=\"muted\">the agent run (the bash the agent was started in)</span>" : ""}<br>${wall != null ? `took <b>${fmtS(wall)}</b>` : "<b>no end recorded</b> (it replaced its shell, set its own exit trap, or was still running)"}${C.rc[c] != null ? `, exit code <b${C.rc[c] ? ' class="r"' : ""}>${C.rc[c]}</b>` : ""}${cpu != null ? `, on CPU ${fmtS(cpu)}${wall ? ` (${pct(cpu / Math.max(1e-6, wall))})` : ""}` : ""}<br><span class="muted">${C.src[c] === "py" ? "started by the agent's Python (subprocess)" : "a bash the agent started (BASH_ENV hook)"} · pid ${C.pid[c]}, parent ${C.ppid[c]}</span><br><span class="mono">${fmtS(C.t0[c])}${unc} → ${C.t1[c] != null ? fmtS(C.t1[c]) : "?"}</span>${S.clk[i] === "dur" ? `<br><span class="muted">durations only: its place in time is a guess</span>` : ""}`;
}
function sbProcTip(p, i) {
  const P = R.sbx.P, cpu = P.u[p] != null ? (P.u[p] || 0) + (P.s[p] || 0) : null, t0 = P.t0[p], t1 = P.t1[p];
  return `${SW(cssv("--c-opt"))}<b>process ${esc(P.comm[p] || "?")}</b>${P.agent[p] ? " <span class=\"muted\">the agent</span>" : ""}<br>${t0 != null && t1 != null ? `ran <b>${fmtS(t1 - t0)}</b>${P.t1_hi[p] != null ? ` to ${fmtS(P.t1_hi[p] - t0)} (it was last seen alive at the first time, gone by the second)` : P.open[p] ? " (still running at the last pull)" : ""}` : "seen once"}${cpu != null ? `<br>on CPU <b>${fmtS(cpu)}</b> (solid share); off CPU the rest (hatched)` : ""}${P.rss[p] ? `, peak memory ${fmtN(P.rss[p] / 1048576)} MB` : ""}<br><span class="muted">pid ${P.pid[p]}, parent ${P.ppid[p]}</span>`;
}

// ---------------------------------------------------------------- One rollout: a flame of its sandboxes' stacks
// `cmd` null: every sample of the rollout's sandboxes; else the samples of that command and the commands under it.
// Each stack is put under its process (comm and pid, from the process rows when the poller saw it).
function sbStkRows(gs, cmd) {
  const X = R.sbx, K = X.K; if (!K) return [];
  let keep = null;
  if (cmd != null) { keep = new Set(); const walk = (c, d) => { keep.add(c); if (d < 64) for (const k of X.kids.get(c) || []) walk(k, d + 1); }; walk(cmd, 0); }
  const out = [];
  for (const g of gs) for (const j of X.stk.get(g) || []) if (!keep || (K.cmd[j] != null && keep.has(K.cmd[j]))) out.push(j);
  return out;
}
function sbProcName(g, pid) {
  const P = R.sbx.P; if (!P) return `pid ${pid}`;
  for (let i = 0; i < P.sb.length; i++) if (P.sb[i] === g && P.pid[i] === pid) return `${P.comm[i] || "?"} ${pid}${P.agent[i] ? " (the agent)" : ""}`;
  return `pid ${pid}`;
}
function sbStacksPane(el, ro, gs, cmd) {
  const X = R.sbx, K = X?.K; if (!el) return;
  const rows = K ? sbStkRows(gs, cmd) : [];
  const S = X.S, asked = gs.filter((g) => S.stk?.[X.row.get(g)] != null);
  if (!asked.length) { el.innerHTML = ""; return; }
  const C = X.C, what = cmd == null ? `rollout ${ro}` : `command <b class="mono">${esc(C.name[cmd])}</b> and the commands under it`;
  if (!rows.length) {
    el.innerHTML = `<h4 class="th">Stacks inside <span class="small">${cmd == null ? asked.map((g) => sbStkNote(X.row.get(g)).replace(/^ · /, "")).join("; ") : `no samples fell in ${what} (a Python process is sampled once it has run 1 s)`}</span></h4>${cmd != null ? `<button class="stk-all">Whole rollout</button>` : ""}`;
  } else {
    const stacks = {}, procs = new Map(), names = new Map();
    let tot = 0;
    for (const j of rows) {
      const g = K.sb[j], key = `${g}/${K.pid[j]}`;
      if (!names.has(key)) names.set(key, sbProcName(g, K.pid[j]) + (gs.length > 1 ? ` · sandbox ${g}` : ""));
      const st = names.get(key) + ";" + K.stacks[K.stack[j]].map((f) => K.frames[f]).join(";");
      stacks[st] = (stacks[st] || 0) + K.n[j]; tot += K.n[j]; procs.set(key, (procs.get(key) || 0) + K.n[j]);
    }
    const rate = Math.max(1, ...asked.map((g) => S.stk_rate[X.row.get(g)] || 0));
    el.innerHTML = `<h4 class="th">Stacks inside <span class="small">${what}: py-spy, ${fmtI(tot)} samples at ${rate} Hz (${fmtS(tot / rate)} of process time) in ${procs.size} Python process${procs.size === 1 ? "" : "es"}, idle threads included. ${cmd == null ? "Click a command above for its own flame." : ""} Hatched red frames are blocking calls (waits, sleeps, socket reads).</span></h4>${cmd != null ? `<button class="stk-all">Whole rollout</button>` : ""}
      <div class="crumbs"></div><canvas class="flame"></canvas>`;
    const root = stacksToTree(stacks, cmd == null ? `rollout ${ro}` : C.name[cmd]);
    new Flame($("canvas", el), root, { color: (n) => cssv(KIND_COL[frameKind(n.name)]), hatch: (n) => frameKind(n.name) === "block", kind: (n) => (n.name.includes(" (") ? KIND_LABEL[frameKind(n.name)] : "a process inside the sandbox"), fmt: (v) => `${fmtN(v)} samples (${fmtS(v / rate)})`, onZoom: (a, f) => crumbs($(".crumbs", el), a, f) });
  }
  const b = $(".stk-all", el); if (b) b.onclick = () => sbStacksPane(el, ro, gs, null);
}

// ---------------------------------------------------------------- Tools -> Overview blocks
function sbOverviewHtml() {
  const X = R.sbx; if (!X) return "";
  const S = X.S, n = S.sb.length, ready = [];
  for (let i = 0; i < n; i++) if (S.ready_s[i] != null) ready.push(i);
  let h = `<h4 class="th">Sandboxes <span class="small">whole run, not only the window: ${n} sandbox${n === 1 ? "" : "es"} for ${new Set(S.trial.filter(Boolean)).size} trials · levels: ${Object.entries(countBy(S.level)).map(([k, v]) => `${v} ${esc(k)}`).join(", ")}</span></h4>`;
  const why = countBy(S.level.map((l, i) => (S.why[i] ? `${l}: ${S.why[i]}` : null)).filter(Boolean));
  if (Object.keys(why).length) h += `<p class="small">Why not more: ${Object.entries(why).map(([k, v]) => `${esc(k)} (${v})`).join("; ")}.</p>`;
  // ---- becoming ready
  if (ready.length) {
    const v = ready.map((i) => S.ready_s[i]), p50 = quant(v, 0.5), p90 = quant(v, 0.9), mx = Math.max(...v);
    const at = countBy(ready.map((i) => S.ready_at[i]));
    h += `<h4 class="th">Becoming ready <span class="small">asked for → ready for the agent${at.agent === ready.length ? "" : ` (${Object.entries(at).map(([k, c]) => `${c} to ${k === "agent" ? "the agent's start" : k === "first call" ? "the first call answered" : "up"}`).join(", ")})`}, ${ready.length} sandboxes: p50 <b>${fmtS(p50)}</b>, p90 <b>${fmtS(p90)}</b>, max <b>${fmtS(mx)}</b>. Cold = the first start of an image in this run.</span></h4><canvas id="sb-ready" style="width:100%"></canvas>
      <div class="legend" style="border:0;padding:2px 0"><span><i style="background:${cssv("--c-wait")}"></i>cold start</span><span><i style="background:${cssv("--c-score")}"></i>warm start</span><span><i style="background:${cssv("--c-other")}"></i>image not known</span></div>`;
    const parts = [["start_wait", "waiting for a start slot", "--c-wait", true], ["ask_box", "box process starting", "--c-collate", false], ["box_healthy", "bootstrap until it answered", "--c-resume", false], ["start", "starting (not split)", "--c-collate", false], ["up_setup", "setup (agent install, uploads)", "--c-opt", false], ["setup_agent", "setup done → agent start", "--c-bwd", false]];
    const val = (k, i) => (k === "start" ? (S.ask_box[i] == null ? Math.max(0, (S.ask_up[i] ?? 0) - (S.start_wait[i] || 0)) : 0) : k === "ask_box" && S.ask_box[i] != null ? Math.max(0, S.ask_box[i] - (S.start_wait[i] || 0)) : S[k][i] || 0);
    const buckets = [["up to p50", ready.filter((i) => S.ready_s[i] <= p50)], ["p50 to p90", ready.filter((i) => S.ready_s[i] > p50 && S.ready_s[i] <= p90)], ["slowest tenth", ready.filter((i) => S.ready_s[i] > p90)]].filter((x) => x[1].length);
    const used = parts.filter(([k]) => ready.some((i) => val(k, i) > 0));
    h += `<table class="ttab"><thead><tr><th>Bucket</th><th>Sandboxes</th><th>Mean</th><th style="width:45%">Where the time went (mean per sandbox)</th>${used.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead><tbody>${buckets.map(([lb, ids]) => {
      const m = (k) => ids.reduce((s, i) => s + val(k, i), 0) / ids.length, tot = ids.reduce((s, i) => s + S.ready_s[i], 0) / ids.length;
      return `<tr><td style="white-space:nowrap">${lb}</td><td>${ids.length}</td><td class="mono" style="white-space:nowrap">${fmtS(tot)}</td><td><div class="tbar s">${used.map(([k, l, c, hat]) => `<i style="flex:${m(k)};background:${hat ? hatchCss(cssv(c)) : cssv(c)}" data-tip="${esc(l)}: ${fmtS(m(k))}"></i>`).join("")}</div></td>${used.map(([k]) => `<td class="mono" style="white-space:nowrap">${fmtS(m(k))}</td>`).join("")}</tr>`;
    }).join("")}</tbody></table><div class="legend" style="border:0;padding:2px 0">${used.map(([, l, c, hat]) => `<span><i style="background:${hat ? hatchCss(cssv(c)) : cssv(c)}"></i>${l}</span>`).join("")}</div>`;
    const imgs = [...new Set(S.image.filter((x) => x != null))];
    if (imgs.length) h += `<table class="ttab" style="margin-top:6px"><thead><tr><th>Image (hash)</th><th>Starts</th><th>Cold</th><th>Ready p50</th><th>Ready p90</th><th>Failed</th></tr></thead><tbody>${imgs.map((im) => {
      const ids = S.sb.map((_, i) => i).filter((i) => S.image[i] === im), rv = ids.map((i) => S.ready_s[i]).filter((x) => x != null), bad = ids.filter((i) => S.ok[i] === false).length;
      return `<tr><td class="mono">${esc(im)}</td><td>${ids.length}</td><td>${ids.filter((i) => S.cold[i]).length}</td><td class="mono">${fmtS(quant(rv, 0.5))}</td><td class="mono">${fmtS(quant(rv, 0.9))}</td><td>${bad ? `<b class="r">${bad}</b>` : 0}</td></tr>`;
    }).join("")}</tbody></table>`;
  }
  // ---- sandbox time: share of the rollouts' wall time by phase, next to generation
  const Ro = R.rollouts, rs = Ro?.id ? Ro.id.map((_, k) => k).filter((k) => Ro.sb?.[k]?.length) : [];
  if (rs.length) {
    let wall = 0; const tot = {};
    const add = (k, v) => { if (v > 0) tot[k] = (tot[k] || 0) + v; };
    for (const k of rs) {
      wall += Ro.t1[k] - Ro.t0[k];
      const ps = Ro.sb_s[k] || {}, sp = Ro.agent_split?.[k];
      let sw = 0; for (const g of Ro.sb[k]) sw += S.start_wait[X.row.get(g)] || 0;
      add("wait", sw); add("start", (ps.start || 0) - sw); add("setup", ps.setup); add("download", ps.download); add("grade", ps.grade); add("teardown", ps.teardown);
      if (sp) { add("model", sp.window - sp.between); if (sp.tools != null) { add("tools", sp.tools); add("agent_cpu", sp.agent_cpu); add("agent_other", sp.other); } else add("agent_other", sp.between); }
      else add("agent_other", ps.agent);
    }
    const seg = [["wait", "waiting for a start slot", "--c-wait", true], ["start", "starting", "--c-collate", true], ["setup", "setup", "--c-opt"], ["model", "agent: model calls", "--c-gen"], ["tools", "agent: tool calls", "--c-score"], ["agent_cpu", "agent: on CPU, no tool running", "--c-bwd"], ["agent_other", "agent: other", "--c-idle"], ["download", "download", "--c-xfer"], ["grade", "grade", "--c-fwd"], ["teardown", "teardown", "--c-other"]];
    const inside = Object.values(tot).reduce((x, y) => x + y, 0);
    seg.push(["outside", "outside the sandbox", "--soft"]); tot.outside = Math.max(0, wall - inside);
    h += `<h4 class="th">Sandbox time <span class="small">share of the wall time of the ${rs.length} rollouts that had a sandbox (${fmtS(wall / rs.length)} each on average)</span></h4>
      <div class="tbar">${seg.map(([k, l, c, hat]) => (tot[k] > 0 ? `<i style="flex:${tot[k]};background:${hat ? hatchCss(cssv(c)) : cssv(c)}" data-tip="${esc(l)}: ${pct(tot[k] / wall, 1)} of rollout wall time (${fmtS(tot[k] / rs.length)} per rollout)"></i>` : "")).join("")}</div>
      <div class="legend" style="border:0;padding:4px 0 0">${seg.filter(([k]) => tot[k] > 0).map(([k, l, c, hat]) => `<span><i style="background:${hat ? hatchCss(cssv(c)) : cssv(c)}"></i>${l} <b>${pct(tot[k] / wall, 1)}</b></span>`).join("")}</div>`;
  }
  // ---- commands: per program
  const C = X.C;
  if (C) {
    const by = new Map();
    for (let i = 0; i < C.sb.length; i++) {
      if (C.run[i]) continue;   // the agent run itself is not a tool call
      const nm = C.name[i]; if (!by.has(nm)) by.set(nm, { n: 0, fail: 0, wall: [], cpu: 0, cw: 0 });
      const b = by.get(nm), w = C.t1[i] != null ? C.t1[i] - C.t0[i] : null;
      b.n++; if (C.rc[i] != null && C.rc[i] !== 0) b.fail++;
      if (w != null) { b.wall.push(w); if (C.u[i] != null || C.s[i] != null) { b.cpu += (C.u[i] || 0) + (C.s[i] || 0); b.cw += w; } }
    }
    const rows = [...by.entries()].sort((x, y) => y[1].wall.reduce((a, v) => a + v, 0) - x[1].wall.reduce((a, v) => a + v, 0));
    h += `<h4 class="th">Commands <span class="small">every command the agent ran inside its sandbox, whole run, by program: ${fmtI(C.sb.length)} commands in ${new Set(C.sb).size} sandboxes. CPU share = on-CPU time over wall time, for the commands that report CPU.</span></h4><table class="ttab"><thead><tr><th>Program</th><th>Calls</th><th>Failed</th><th>Wall p50</th><th>Wall p90</th><th>Total</th><th style="width:22%">CPU share</th></tr></thead><tbody>${rows.slice(0, 20).map(([nm, b]) =>
      `<tr><td class="mono">${esc(nm)}</td><td>${fmtI(b.n)}</td><td>${b.fail ? `<b class="r">${b.fail}</b>` : 0}</td><td class="mono">${fmtS(quant(b.wall, 0.5))}</td><td class="mono">${fmtS(quant(b.wall, 0.9))}</td><td class="mono">${fmtS(b.wall.reduce((a, v) => a + v, 0))}</td><td>${b.cw > 0 ? `<div class="tbar s" style="width:100%"><i style="flex:${clamp(b.cpu / b.cw, 0, 1)};background:${cssv("--c-opt")}"></i><i style="flex:${1 - clamp(b.cpu / b.cw, 0, 1)};background:${hatchCss(cssv("--c-opt"))}"></i></div><span class="small mono">${pct(b.cpu / b.cw)}</span>` : `<span class="small">not reported</span>`}</td></tr>`).join("")}</tbody></table>${rows.length > 20 ? `<p class="small">${rows.length - 20} more programs not shown.</p>` : ""}`;
  } else h += `<h4 class="th">Commands</h4><p class="small">No command was recorded inside any sandbox: ${S.level.every((l) => l === "host" || l === "open") ? "the in-box kit was not installed (level host), so only the host's calls to each sandbox are known" : "the sandboxes reported none"}.</p>`;
  // ---- agent between model calls
  const sp = rs.map((k) => Ro.agent_split?.[k]).filter(Boolean);
  if (sp.length) {
    const withIn = sp.filter((s) => s.tools != null), sum = (arr, key) => arr.reduce((a, s) => a + (s[key] || 0), 0);
    h += `<h4 class="th">Agent between model calls <span class="small">inside the agent run, the time with no model call in flight: ${fmtS(sum(sp, "between") / sp.length)} per rollout on average, ${pct(sum(sp, "between") / Math.max(1e-9, sum(sp, "window")))} of the agent run</span></h4>`;
    if (withIn.length) {
      const b = sum(withIn, "between"), seg = [["tool calls", sum(withIn, "tools"), "--c-score"], ["agent on CPU, no tool running", sum(withIn, "agent_cpu"), "--c-bwd"], ["other (agent waiting, starting, not on CPU)", sum(withIn, "other"), "--c-idle"]];
      h += `<div class="tbar">${seg.map(([l, v, c]) => (v > 0 ? `<i style="flex:${v};background:${cssv(c)}" data-tip="${esc(l)}: ${pct(v / b, 1)}"></i>` : "")).join("")}</div><div class="legend" style="border:0;padding:4px 0 0">${seg.map(([l, v, c]) => `<span><i style="background:${cssv(c)}"></i>${l} <b>${pct(v / b, 1)}</b></span>`).join("")}</div>
        <p class="small">${withIn.length} rollout${withIn.length === 1 ? "" : "s"} with commands recorded inside${withIn.some((s) => s.approx) ? `; ${withIn.filter((s) => s.approx).length} of them on a sandbox with durations only, whose tool time is the sum of the calls' lengths` : ""}. Agent on CPU is the agent process's CPU total (from the process poller), capped by the time left. ${sp.length > withIn.length ? `${sp.length - withIn.length} rollout(s) have no inside records: only their total is counted above.` : ""}</p>`;
    } else h += `<p class="small">No command was recorded inside these sandboxes, so this time is not split.</p>`;
  }
  // ---- left running
  const alive = S.sb.map((_, i) => i).filter((i) => S.alive_at_end[i]);
  h += `<h4 class="th">Left running <span class="small">sandboxes with no stop recorded when the capture ended (still running, or the env server died with them)</span></h4>`;
  h += alive.length ? `<table class="ttab"><thead><tr><th>Sandbox</th><th>Rollout</th><th>Backend</th><th>Asked at</th><th>Age at the end</th><th>Last inside record</th><th>Level</th></tr></thead><tbody>${alive.map((i) =>
    `<tr><td>${S.sb[i]}</td><td>${S.ro[i] >= 0 ? `<a href="#" data-ro="${S.ro[i]}">${S.ro[i]}</a>` : "–"}</td><td>${esc(S.backend[i] || "?")}</td><td class="mono">${fmtS(S.t_ask[i])}</td><td class="mono"><b class="r">${fmtS(R.T - (S.t_ask[i] ?? R.T))}</b></td><td class="mono">${S.t_last_pull[i] != null ? fmtS(S.t_last_pull[i]) : "–"}</td><td class="small">${esc(S.level[i])}${S.why[i] ? ": " + esc(S.why[i]) : ""}</td></tr>`).join("")}</tbody></table>` : `<p class="small">0 sandboxes alive when the capture ended.</p>`;
  return h;
}
function countBy(arr) { const o = {}; for (const x of arr) o[x] = (o[x] || 0) + 1; return o; }
// the histogram of asked -> ready, cold and warm stacked
function sbDrawReady(p) {
  const c = $("#sb-ready", p), X = R.sbx; if (!c || !X) return;
  const S = X.S, ids = S.sb.map((_, i) => i).filter((i) => S.ready_s[i] != null), v = ids.map((i) => S.ready_s[i]);
  const mx = Math.max(1e-3, ...v), nb = Math.min(30, Math.max(6, Math.ceil(Math.sqrt(ids.length) * 2))), bw = mx / nb;
  const bins = Array.from({ length: nb }, () => [0, 0, 0]);
  for (const i of ids) bins[Math.min(nb - 1, Math.floor(S.ready_s[i] / bw))][S.cold[i] == null ? 2 : S.cold[i] ? 0 : 1]++;
  const HH = 136, T0 = 22, [ctx, w] = setupCanvas(c, HH), L = 34, B = 18, H = HH - B - T0, top = Math.max(1, ...bins.map((b) => b[0] + b[1] + b[2]));
  const xs = (t) => L + (t / mx) * (w - L - 10), cols = [cssv("--c-wait"), cssv("--c-score"), cssv("--c-other")];
  ctx.fillStyle = cssv("--soft"); ctx.fillRect(L, T0, w - L - 10, H);
  bins.forEach((b, k) => { let y = T0 + H; b.forEach((n, j) => { if (!n) return; const hh = (n / top) * H; ctx.fillStyle = cols[j]; ctx.fillRect(xs(k * bw) + 1, y - hh, Math.max(1, xs((k + 1) * bw) - xs(k * bw) - 2), hh); y -= hh; }); });
  ctx.font = `10.5px ${cssv("--font-mono")}`; ctx.fillStyle = cssv("--muted"); ctx.textBaseline = "alphabetic";
  ctx.fillText(`${top} sandbox${top === 1 ? "" : "es"}`, L + 4, T0 - 6); ctx.fillText("0", 4, T0 + H);
  let lastX = -1e9;
  const marks = [];   // p50, p90, max; marks at the same value share one label
  for (const [q, lb] of [[quant(v, 0.5), "p50"], [quant(v, 0.9), "p90"], [mx, "max"]]) { const m = marks.find((x) => fmtS(x[0]) === fmtS(q)); if (m) m[1] += ", " + lb; else marks.push([q, lb]); }
  for (const [q, lb] of marks) {
    const x = xs(q), txt = `${lb} ${fmtS(q)}`, tw = ctx.measureText(txt).width;
    ctx.strokeStyle = cssv("--ink"); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x, T0 - 4); ctx.lineTo(x, T0 + H); ctx.stroke(); ctx.setLineDash([]);
    const tx = clamp(Math.max(x - tw / 2, lastX + 8), L + 110, w - 10 - tw); lastX = tx + tw;   // labels side by side in the band above the bars
    ctx.fillStyle = cssv("--ink"); ctx.fillText(txt, tx, T0 - 6);
  }
  ctx.fillStyle = cssv("--muted"); ctx.fillText("0 s", L, HH - 4); const e = "asked for → ready for the agent"; ctx.fillText(e, (L + w - 10) / 2 - ctx.measureText(e).width / 2, HH - 4);
  c.onmousemove = (ev) => { const bb = c.getBoundingClientRect(), k = Math.floor(((ev.clientX - bb.left - L) / (w - L - 10)) * nb); const b = bins[k]; if (!b) return hideTip(); showTip(ev, `<span class="mono">${fmtS(k * bw)} → ${fmtS((k + 1) * bw)}</span><br>${b[0]} cold, ${b[1]} warm${b[2] ? `, ${b[2]} image not known` : ""}`); };
  c.onmouseleave = hideTip;
}

// ---------------------------------------------------------------- timeline lane: sandboxes by state
// Counts are exact from the sandboxes table and the host calls (no telemetry needed, so an env server profiled on its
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
  X.max = Math.max(1, ...steps.map((s) => s.starting + s.up + s.stopping));
  return steps;
}
function sbAt(t) { const st = R.sbx.steps; let lo = 0, hi = st.length - 1, k = -1; while (lo <= hi) { const m = (lo + hi) >> 1; if (st[m].t <= t) { k = m; lo = m + 1; } else hi = m - 1; } return k < 0 ? { starting: 0, waiting: 0, stopping: 0, up: 0, busy: 0 } : st[k]; }
function sbCap() { const c = R.sbx?.caps || {}; return { envs: c.MAX_CONCURRENT_ENVS || null, starts: c.OPENENV_HARBOR_MAX_SANDBOX_STARTS || null }; }
function drawSandboxLane(ctx, X, r, v0, v1, clipL, w) {
  const Sx = R.sbx; if (!Sx) return;
  const cap = sbCap(), top = r.y + 16, hh = r.h - 18, base = top + hh, max = Math.max(Sx.max, cap.envs || 0), yv = (n) => base - (n / max) * hh;
  // a start that waits for a start slot is drawn as waiting (red hatched) only when the env server has a cap
  const real = !!(cap.envs || cap.starts);
  const order = [["busy", cssv("--c-score"), false], ["idle", `color-mix(in srgb, ${cssv("--c-score")} 30%, transparent)`, false], ...(real ? [["waiting", cssv("--c-wait"), true]] : []), ["starting", cssv("--c-collate"), true], ["stopping", cssv("--c-other"), false]];
  const val = (s, k) => (k === "idle" ? s.up - s.busy : k === "starting" && real ? s.starting - s.waiting : s[k]);
  const n = Math.ceil(w - clipL - 8), dt = (v1 - v0) / Math.max(1, n);
  for (let x = 0; x < n; x++) {
    const s = sbAt(v0 + (x + 0.5) * dt); let acc = 0;
    for (const [k, c, hat] of order) { const v = val(s, k); if (!v) continue; ctx.fillStyle = hat ? hatch(ctx, c) : c; ctx.fillRect(clipL + x, yv(acc + v), 1.05, yv(acc) - yv(acc + v)); acc += v; }
  }
  ctx.font = `11px ${cssv("--font-mono")}`; ctx.textBaseline = "alphabetic";
  if (cap.envs) { const y = Math.round(yv(cap.envs)) + 0.5; ctx.strokeStyle = cssv("--ink"); ctx.globalAlpha = 0.6; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(clipL, y); ctx.lineTo(w - 8, y); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1; }
  const lbl = cap.envs ? `sandboxes, MAX_CONCURRENT_ENVS = ${cap.envs} (dashed)${cap.starts ? `, ${cap.starts} starts at once` : ""}` : `sandboxes alive: up to ${fmtI(Sx.max)} (no cap set)`;
  const tw = ctx.measureText(lbl).width; ctx.fillStyle = cssv("--soft"); ctx.globalAlpha = 0.85; ctx.fillRect(clipL + 2, r.y + 1, tw + 6, 12); ctx.globalAlpha = 1;
  ctx.fillStyle = cssv("--muted"); ctx.fillText(lbl, clipL + 4, r.y + 11);
}
function sandboxLaneTip(card, t) {
  const s = sbAt(t), cap = sbCap(), alive = s.starting + s.up + s.stopping;
  const body = `${SW(cssv("--c-score"))}<b>${s.busy}</b> busy (a call running)<br>${SW(`color-mix(in srgb, ${cssv("--c-score")} 30%, transparent)`)}<b>${s.up - s.busy}</b> idle (up, no call)<br>${SW(hatchCss(cssv("--c-collate")))}<b>${s.starting}</b> starting${s.waiting ? `, of which ${s.waiting} waiting for a start slot` : ""}<br>${SW(cssv("--c-other"))}<b>${s.stopping}</b> stopping${cap.envs ? `<br>The env server takes at most ${cap.envs} sessions at once (MAX_CONCURRENT_ENVS).` : ""}`;
  return card(cssv("--c-score"), `${alive} sandbox${alive === 1 ? "" : "es"} alive`, body);
}
// after the Overview's HTML is in the page: the histogram, and links from "Left running" to One rollout
function sbWire(p) {
  if (!R.sbx) return;
  sbDrawReady(p);
  $$("a[data-ro]", p).forEach((el) => (el.onclick = (e) => { e.preventDefault(); TOOLS.ro = +el.dataset.ro; TOOLS.sub = "rollout"; paneTools(p.parentElement); }));
}
