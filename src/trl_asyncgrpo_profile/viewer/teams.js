// Teams: the async_grpo_teams example's team view (extra/teams.json, built by build/teams.py from capture/teams.py).
// A team is one rollout of 4 agents that work in rounds with a barrier at the end of each round, and talk on a
// shared board (`legion-tool`). Every agent's time in its team is cut into states (TM_KIND); a round's barrier is held
// by its slowest agent, and the team's wall along its critical path is that agent's states, round after round.
// Tabs: All teams (bottlenecks, where the wall goes, the list, board / exec / tokenize / model tables), One team
// (one row per agent with the barriers across them, rounds and who held them, a detail panel with the request,
// command or stacks of what is clicked), CPU (processes, the rollout worker's threads, the container runtime, boxes)
// and Rollout worker threads (py-spy stacks over the whole capture, by thread class).

const TMV = { cur: null, sel: null, zoom: null, cls: null };
const TM_KIND = {
  model: ["model call", "var(--k-model)"], tokenize: ["tokenize", "#e0a800"], tok_queue: ["tokenize queue", "#f3d77a"],
  exec_start: ["podman exec start", "var(--k-host)"], bash: ["bash", "var(--k-cmd)"], file: ["file tool", "#7fa3ec"],
  board: ["board (script)", "#14865a"], board_lock: ["board lock wait", "#d1372c"], board_io: ["board file I/O", "#3fcf8e"], board_poll: ["board wait (polling)", "#a8d8bd"],
  exec_end: ["podman exec end", "#a89c90"], team_wait: ["waiting for teammates", "url(#tm-hatch)"], start: ["box start", "#7a4fd0"], grade: ["verifier", "#a87900"],
  stop: ["box stop", "#b28cff"], other: ["unattributed (capture gap)", "#c9d2d6"], setup: ["before the first round", "#9aa7b8"], after: ["after the last round", "#c9c9c9"],
};
const TM_SWARM_LABEL = {
  exec_start: "child startup", board: "subagent tool", team_wait: "waiting on children",
  start: "sandbox / setup", stop: "download / stop", other: "agent loop / gap",
};
const tmIsSwarm = () => R?.teams?.mode === "swarm";
const tmL = (k) => (tmIsSwarm() && TM_SWARM_LABEL[k]) || (TM_KIND[k] || [k])[0];
const tmC = (k) => { const c = (TM_KIND[k] || [null, "#aab6bd"])[1]; return c.startsWith("url(") ? "#c9d2d6" : c; };
const tmFill = (k) => (TM_KIND[k] || [null, "#aab6bd"])[1];
const tmBoard = new Set(["board", "board_lock", "board_io", "board_poll"]);

// The per-call detail of the open team (TMV.d): lane segments, model calls, renders, execs, commands, board calls, box
// processes. A bundle holds it in chunks of whole teams (extra/teams/detail-NNNN.json, build/teams.py: split_teams), each
// loaded the first time one of its teams is opened and kept; its indexes point into its own tables. A bundle built
// before the split holds it all in extra/teams.json itself.
function tmPrep() {
  const D = TMV.d;
  if (D._p) return D._p;
  const S = D.seg, byTeam = new Map();
  for (let i = 0; i < S.team.length; i++) { const t = S.team[i]; if (!byTeam.has(t)) byTeam.set(t, []); byTeam.get(t).push(i); }
  return (D._p = { byTeam });
}
function tmChunk(i) {
  const D = R.teams;
  if (!D.detail) return { data: D };
  const d = D.detail.find((c) => i >= c.t0 && i < c.t1), cache = (D._chunks ||= {});
  if (!cache[d.entry]) {
    // with the chunk, its teams' rounds, agents and box CPU (a member of their own: build/teams.py, lean_teams)
    const c = (cache[d.entry] = {});
    c.p = Promise.all([R.member(d.entry), d.rows ? R.member(d.rows) : null]).then(([x, rw]) => {
      if (rw) D.teams.slice(d.t0, d.t1).forEach((t, j) => Object.assign(t, { rounds: rw.rounds[j], agents: rw.agents[j], boxes: rw.boxes[j] }));
      return (c.data = x);
    }, (e) => { delete cache[d.entry]; throw e; });
  }
  return cache[d.entry];
}

// The index leaves out what the All teams overview does not draw (build/teams.py: lean_teams): the CPU samples and the
// worker's stacks are members named in `more`, read when a view first needs one (a team's rounds come with its chunk).
// tmGot(k) is true once part k is in; until then it starts the read and the drilldown is drawn again when it lands.
function tmGot(k) {
  const D = R.teams, m = D.more?.[k], got = (D._got ||= {});
  if (!m || got[k] === true) return true;
  if (!got[k]) {
    const run = R;
    got[k] = R.member(m).then((x) => {
      D[k] = x; got[k] = true;
    }, (e) => { got[k] = e; console.warn("teams part failed", k, e); }).then(() => { if (R === run) R.quick ? tmQuick() : renderDrill(true); });
  }
  return false;
}
const tmWait = (k) => { const e = R.teams._got?.[k]; return e instanceof Error ? `<p class="fl">Could not load the teams' ${esc(k)}: ${esc(e.message)}</p>` : `<p class="small ld">Loading…</p>`; };
// a bundle built before the lean index (agprof view rewrites those; a dropped file is read as it is): the same counts
function tmNorm() {
  const D = R.teams; if (!D || D.more) return;
  for (const t of D.teams) Object.assign(t, { n_rounds: t.rounds.length, n_agents: t.agents.length, n_model: t.agents.reduce((a, x) => a + x.n_model, 0), tails: t.rounds.reduce((a, r) => a + (r.wait_tail || 0), 0) });
  for (const x of D.summary.timeouts?.list || []) x.agent = D.teams[x.team].agents.find((a) => a.sub === x.sub)?.name || x.sub;
}

function tmTabsFor(T) {
  hideTip();
  T("all", tmIsSwarm() ? "All rollouts" : "All teams", tmAll);
  T("team", TMV.cur != null ? `${tmIsSwarm() ? "Rollout" : "Team"} ${R.teams.teams[TMV.cur].ro}` : (tmIsSwarm() ? "One rollout" : "One team"), tmTeam);
  if (!tmIsSwarm() || R.teams.cpu || R.teams.more?.cpu) T("cpu", "CPU", tmCpu);
  if (!tmIsSwarm() || R.teams.stacks || R.teams.more?.stacks) T("stk", "Rollout worker threads", tmStacks);
}
function tmOpen(i) { TMV.cur = i; TMV.sel = null; TMV.zoom = null; DRILL.tab = "team"; renderDrill(true); $("#drill").scrollIntoView({ block: "start" }); }

// a horizontal bar of parts [{k, v}], each part labelled when it is wide enough
function tmBar(parts, total, cls = "") {
  const ps = parts.filter((p) => p.v > 0);
  return `<div class="tm-bar ${cls}">${ps.map((p) => `<i style="flex:${p.v};background:${tmC(p.k)}" class="${p.k === "team_wait" ? "tm-hw" : ""}" data-tip="${esc(`${tmL(p.k)}: ${fmtS(p.v)}, ${pct(p.v / total, p.v / total < 0.1 ? 1 : 0)}`)}"><em>${p.v / total > 0.06 ? esc(`${tmL(p.k)} ${pct(p.v / total)}`) : ""}</em></i>`).join("")}</div>`;
}
function tmLegend(keys) {
  return `<div class="legend tm-leg">${keys.map((k) => `<span><i class="${k === "team_wait" ? "tm-hw" : ""}" style="background:${tmC(k)}"></i>${esc(tmL(k))}</span>`).join("")}</div>`;
}
const tmParts = (o) => Object.entries(o || {}).map(([k, v]) => ({ k, v: v || 0 })).sort((a, b) => KORD(a.k) - KORD(b.k));
const KORD = (k) => { const order = ["setup", ...R.teams.kinds, "after"]; const i = order.indexOf(k); return i < 0 ? 99 : i; };
const tmSum = (o) => Object.values(o || {}).reduce((a, b) => a + (b || 0), 0);
const tmQ = (q, f = fmtS) => (q && q.n ? `${f(q.p50)} / ${f(q.p90)} / ${f(q.max)}` : "–");

// ---------------------------------------------------------------- All teams
function tmAll(el) {
  const D = R.teams, S = D.summary, teams = D.teams, sw = tmIsSwarm() ? S.swarm : null;
  let h = `<div class="tm">`;
  h += `<div class="sbx-head"><span class="small">${teams.length} ${sw ? "rollout" : "team"}${teams.length === 1 ? "" : "s"} (${sw ? `${sw.delegated_rollouts} delegated, ${sw.parallel_rollouts} parallel, ${sw.children} children` : `${S.teams_with_rounds} with rounds`}) · wall p50 <b class="mono">${fmtS(S.wall.p50)}</b> · p90 <b class="mono">${fmtS(S.wall.p90)}</b> · ${fmtI(S.model.n)} model calls · ${fmtI(Object.values(S.exec_count).reduce((a, b) => a + b, 0))} ${sw ? "tool / phase" : "exec"} calls</span></div>`;
  const pt = S.path_time, at = S.agent_time, ptot = tmSum(pt), atot = tmSum(at), nT = S.teams_with_rounds || 1;
  h += `<h3 class="sbx-h">Where ${sw ? "rollout" : "team"} wall time goes <span class="small">${sw ? "along each rollout's critical path: sandbox start/setup, orchestrator turns, slowest child of each parallel wave, verifier/stop" : "along each team's critical path: before the first round, each round as the agent that held its barrier spent it, after the last round"}. Summed over ${nT} ${sw ? "rollouts" : "teams"}.</span></h3>`;
  h += tmBar(tmParts(pt), ptot);
  h += `<h3 class="sbx-h">Where the agents' time goes <span class="small">${sw ? "orchestrator and every spawned child across the run, including wait time" : "every agent's time in its team, including the time it waited at barriers"}</span></h3>` + tmBar(tmParts(at), atot);
  const keys = [...new Set([...Object.keys(pt), ...Object.keys(at)])].sort((a, b) => KORD(a) - KORD(b));
  h += `<div class="sbx-scroll"><table class="ttab tm-tab"><thead><tr><th>State</th><th class="n">critical path, per ${sw ? "rollout" : "team"}</th><th class="n">share</th><th class="n">agent time, per actor</th><th class="n">share</th></tr></thead><tbody>${keys.map((k) => {
    const nA = teams.reduce((a, t) => a + (sw || t.n_rounds ? t.n_agents : 0), 0) || 1;
    return `<tr><td><i class="kd ${k === "team_wait" ? "tm-hw" : ""}" style="background:${tmC(k)}"></i>${esc(tmL(k))}</td><td class="n mono">${pt[k] ? fmtS(pt[k] / nT) : "–"}</td><td class="n mono">${pt[k] ? pct(pt[k] / ptot, 1) : "–"}</td><td class="n mono">${at[k] ? fmtS(at[k] / nA) : "–"}</td><td class="n mono">${at[k] ? pct(at[k] / atot, 1) : "–"}</td></tr>`;
  }).join("")}</tbody></table></div>`;
  if (sw) {
    const om = sw.orchestrator_model, wm = sw.worker_model;
    h += `<h3 class="sbx-h">Orchestrator vs subagent workers <span class="small">shared vLLM load, token counts, and delegation outcomes (${sw.children_finished}/${sw.children} children finished${sw.children_leaked ? `, ${sw.children_leaked} leaked tool-call syntax` : ""})</span></h3>`;
    h += `<div class="sbx-scroll"><table class="ttab"><thead><tr><th>Actor group</th><th class="n">model calls</th><th class="n">total model time</th><th class="n">wall p50 / p90 / max</th><th class="n">decode p50</th><th class="n">output tokens</th><th class="n">reasoning tokens</th><th class="n">prompt tokens</th></tr></thead><tbody>`
      + [["Orchestrator", om], ["Subagent workers", wm]].map(([lbl, m]) => `<tr><td><b>${lbl}</b></td><td class="n mono">${fmtI(m.n)}</td><td class="n mono">${fmtS(m.sum || 0)}</td><td class="n mono">${tmQ(m)}</td><td class="n mono">${m.tok_s_p50 ? m.tok_s_p50.toFixed(0) + " tok/s" : "–"}</td><td class="n mono">${fmtI(m.c_tok)}</td><td class="n mono">${fmtI(m.r_tok)}</td><td class="n mono">${fmtI(m.p_tok)}</td></tr>`).join("")
      + `</tbody></table></div>`;
    const tools = Object.entries(sw.tools || {});
    if (tools.length) {
      h += `<h3 class="sbx-h">Subagent &amp; orchestrator tools <span class="small">all pi tool calls across orchestrator and children, by tool name</span></h3><div class="sbx-scroll"><table class="ttab"><thead><tr><th>Tool</th><th class="n">calls</th><th class="n">errors</th><th class="n">total time</th><th class="n">p50 / p90 / max</th></tr></thead><tbody>${tools.map(([nm, v]) => `<tr><td class="mono">${esc(nm)}</td><td class="n mono">${fmtI(v.n)}</td><td class="n mono${v.err ? " fl" : ""}">${fmtI(v.err)}</td><td class="n mono">${fmtS(v.sum || 0)}</td><td class="n mono">${tmQ(v)}</td></tr>`).join("")}</tbody></table></div>`;
    }
  }
  // the list, sortable like All rollouts
  const mx = arrMax(teams.map((t) => t.wall), 1e-9), tails = (t) => t.tails, nmod = (t) => t.n_model;
  const grade = (t) => (t.error ? -1 : t.open ? -0.5 : (t.grades || []).reduce((a, g) => a + (+g || 0), 0));
  const SK = { ro: (t) => t.ro, path: (t) => (t.path.model || 0) / Math.max(1e-9, t.wall), wall: (t) => t.wall, setup: (t) => t.setup_s, rounds: (t) => t.n_rounds, rounds_s: (t) => t.rounds_s, after: (t) => t.after_s, tails, model: nmod, board: (t) => t.n_board, grade };
  const so = TMV.sort || (TMV.sort = { k: "wall", desc: true }), th = (k, l, cls = "n", tip = "") => `<th class="${cls} srt" data-s="${k}"${tip ? ` data-tip="${esc(tip)}"` : ""}>${l}${so.k === k ? (so.desc ? " ▾" : " ▴") : ""}</th>`;
  const rows = teams.slice().sort((a, b) => (so.desc ? -1 : 1) * (SK[so.k](a) - SK[so.k](b)));
  const [shown, bar] = pgRows("tm-list", rows, so.k + so.desc);
  h += `<h3 class="sbx-h">${sw ? "Swarm rollouts" : "Teams"} <span class="small">one row per ${sw ? "rollout" : "team"}, its critical path on one axis; click a header to sort, a row to inspect orchestrator &amp; workers</span></h3><div class="sbx-scroll"><table class="ttab calls tm-list"><thead><tr>${th("ro", "Rollout", "")}${th("path", "critical path", "axis", "sorts by the model calls' share of the critical path")}${th("wall", "wall")}${th("setup", "setup")}${th("rounds", sw ? "waves" : "rounds")}${th("rounds_s", sw ? "in waves" : "in rounds")}${th("after", "after")}${th("tails", sw ? "straggler tail" : "waits", "n", "barrier tails: per wave/round, the slowest child's end minus the second slowest's, summed")}${th("model", "model calls")}${th("board", sw ? "children" : "board calls")}${th("grade", "grades / error", "", "sorts by the sum of the grades")}</tr></thead><tbody>`;
  for (const t of shown) {
    h += `<tr data-t="${t.i}"><td class="mono">${t.ro}</td><td class="axis"><div style="width:${(100 * t.wall) / mx}%">${tmBar(tmParts(t.path), t.wall, "thin")}</div></td><td class="n mono">${fmtS(t.wall)}</td><td class="n mono">${fmtS(t.setup_s)}</td><td class="n mono">${t.n_rounds}</td><td class="n mono">${fmtS(t.rounds_s)}</td><td class="n mono">${fmtS(t.after_s)}</td><td class="n mono">${fmtS(tails(t))}</td><td class="n mono">${nmod(t)}</td><td class="n mono">${t.n_board}</td><td class="small">${t.error ? `<b class="fl">${esc(t.err_class || t.error)}</b>` : t.open ? '<span class="faint">still running at the end</span>' : esc((t.grades || []).join(" "))}</td></tr>`;
  }
  h += `</tbody></table></div>${bar}`;
  // the board: one bar per subcommand, its mean call cut by where the time goes
  const B = S.board, BP = [["start", "podman exec start", tmC("exec_start")], ["py_start", "python start", "#7fa7c9"], ["lock_wait", "lock wait", tmC("board_lock")], ["io", "file I/O", tmC("board_io")], ["poll", "wait polling", tmC("board_poll")], ["script", "rest of the script", tmC("board")], ["end", "podman exec end", tmC("exec_end")]];
  const mean = (q) => (q && q.n ? q.sum / q.n : 0), bmx = arrMax(Object.values(B).map((v) => BP.reduce((a, [k]) => a + mean(v[k]), 0)), 1e-9);
  if (Object.keys(B).length) {
    h += `<h3 class="sbx-h">Board calls <span class="small">each <code>legion-tool</code> subcommand's mean call, from the host's exec to its end, timed by the script inside the box; hover a part</span></h3><div class="tm-bc">${Object.entries(B).sort((x, y) => y[1].wall.n - x[1].wall.n).map(([k, v]) => {
      const parts = BP.map(([q, l, c]) => [q, l, c, mean(v[q]) - (q === "script" ? mean(v.lock_wait) + mean(v.io) + mean(v.poll) : 0)]).filter((p) => p[3] > 1e-5), tot = parts.reduce((a, p) => a + p[3], 0);
      const err = Object.entries(v.errors || {}).map(([e, n]) => `${e} ×${n}`).join(", ");
      return `<div class="tm-bcr"><span class="mono">${esc(k)}</span><span class="small mono">${v.wall.n}×</span><div class="tm-bcb"><div style="width:${(100 * tot) / bmx}%" class="tm-bar thin">${parts.map(([q, l, c, x]) => `<i style="flex:${x};background:${c}" data-tip="${esc(`${k}: ${l} ${fmtS(x)} mean (p90 ${fmtS(v[q]?.p90)}, max ${fmtS(v[q]?.max)})`)}"></i>`).join("")}</div></div><span class="small mono">${fmtS(tot)}${err ? ` · <span class="fl">${esc(err)}</span>` : ""}</span></div>`;
    }).join("")}</div><div class="legend sbx-leg">${BP.map(([, l, c]) => `<span><i style="background:${c}"></i>${l}</span>`).join("")}</div>`;
  }
  // exec overhead (Legion Podman runs)
  const [ES, esBar] = pgRows("tm-es", Object.entries(S.exec_start)), [EB, ebBar] = pgRows("tm-eb", Object.entries(S.exec_start_by_inflight));
  if (ES.length || EB.length) {
    h += `<h3 class="sbx-h">podman exec start <span class="small">from the host's exec call to the command's bash starting in the box (its BASH_ENV stamp); p50 / p90 / max</span></h3><div class="tm-two"><table class="ttab"><thead><tr><th>Exec</th><th class="n">calls</th><th class="n">start</th></tr></thead><tbody>${ES.map(([k, v]) => `<tr><td><i class="kd" style="background:${tmC(k)}"></i>${esc(tmL(k))}</td><td class="n mono">${v.n}</td><td class="n mono">${tmQ(v)}</td></tr>`).join("")}</tbody></table>${esBar}`
      + `<table class="ttab"><thead><tr><th>Execs in flight on the node</th><th class="n">calls</th><th class="n">start</th></tr></thead><tbody>${EB.map(([k, v]) => `<tr><td class="mono">${esc(k)}</td><td class="n mono">${v.n}</td><td class="n mono">${tmQ(v)}</td></tr>`).join("")}</tbody></table>${ebBar}</div>`;
  }
  // where the rollout worker's CPU goes, over the capture (Legion sampler)
  if (!sw || D.stacks || D.more?.stacks_all || D.more?.stacks) {
    h += `<h3 class="sbx-h">The rollout worker's CPU stacks <span class="small">py-spy over the whole capture; pick a segment on a team's lanes for its own stacks and those of the box process it ran</span></h3>`;
    if (R.meta.pyspy_window) h += `<p class="small">Profiling can slow training while it runs: the grey hatched band on the Timeline (${fmtS(R.meta.pyspy_window[0])} → ${fmtS(R.meta.pyspy_window[1])}) marks when py-spy sampled every process, so a stall inside it may come from the profiler.</p>`;
    h += tmStackTable(["MainThread", "tokenize", "sandbox"], -1e9, 1e9, "The threads that do the agents' work, one root each; click a root to zoom on it");
  }
  const TO = S.timeouts, [toRows, toBar] = pgRows("tm-to", TO?.list || []);
  if (TO?.n) h += `<h3 class="sbx-h"><span class="fl">Timed-out tool calls</span> <span class="small">${TO.n} calls, ${fmtS(TO.s)} (${pct(TO.s / Math.max(1e-9, TO.exec_s))} of all exec time) in ${TO.teams} teams; click a row to open its team</span></h3><table class="ttab calls tm-to"><thead><tr><th>Rollout</th><th>Agent</th><th>Exec</th><th class="n">wall</th><th>Command</th></tr></thead><tbody>${toRows.map((x) => { const t = teams[x.team]; return `<tr data-t="${x.team}"><td class="mono">${t.ro}</td><td>${esc(x.agent)}</td><td class="mono">${esc(x.name)}</td><td class="n mono fl">${fmtS(x.s)}</td><td class="mono small">${x.cmd != null ? esc(x.cmd.slice(0, 200)) : '<span class="faint">not recorded (AGPROF_SANDBOX_ARGS=1 records it)</span>'}</td></tr>`; }).join("")}</tbody></table>${toBar}`;
  const errs = [...Object.entries(S.rt_errors).map(([k, v]) => [`container runtime: ${k}`, v]), ...Object.entries(S.team_errors).map(([k, v]) => [`team lost: ${k}`, v]), ...Object.entries(S.http_errors).map(([k, v]) => [`vLLM call retried: ${k}`, v])];
  const [errRows, errBar] = pgRows("tm-err", errs);
  if (errs.length) h += `<h3 class="sbx-h">Failures</h3><table class="ttab"><tbody>${errRows.map(([k, v]) => `<tr><td>${esc(k)}</td><td class="n mono">${v}</td></tr>`).join("")}</tbody></table>${errBar}`;
  h += tmLegend([...keys]);
  h += `<details class="tm-findd"><summary class="sbx-h">Bottlenecks in words <span class="small">${S.findings.length} findings, largest first</span></summary><ol class="tm-find">${S.findings.map((f) => `<li><b>${esc(f.h)}</b>${f.p ? `<br><span class="small">${esc(f.p)}</span>` : ""}</li>`).join("")}</ol></details>`;
  el.innerHTML = h + `</div>`; tmFlames(el);
  $$(".tm-list tr[data-t], .tm-to tr[data-t]", el).forEach((tr) => (tr.onclick = () => tmOpen(+tr.dataset.t)));
  $$(".tm-list th[data-s]", el).forEach((x) => (x.onclick = () => { const k = x.dataset.s; TMV.sort = { k, desc: TMV.sort.k === k ? !TMV.sort.desc : k !== "ro" }; renderDrill(true); }));
  tipify(el);
}

// ---------------------------------------------------------------- One team
function tmTeam(el) {
  const D = R.teams;
  if (TMV.cur == null) { const ok = D.teams.filter((t) => t.n_rounds).sort((a, b) => a.wall - b.wall); TMV.cur = (ok[Math.floor(ok.length / 2)] || D.teams[0])?.i; }
  const t = D.teams[TMV.cur];
  if (!t) { el.innerHTML = `<p class="small">No team in this capture.</p>`; return; }
  if (!t.rounds) {   // its rounds and agents come with its detail chunk
    const cur = TMV.cur;
    el.innerHTML = `<p class="small ld">Loading this team…</p>`;
    tmChunk(t.i).p.then(() => { if (TMV.cur === cur && R.teams === D) renderDrill(true); }, (e) => { el.innerHTML = `<p class="fl">Could not load this team: ${esc(e.message)}</p>`; });
    return;
  }
  const b = (v) => `<b class="mono">${fmtS(v)}</b>`, crit = t.rounds.map((r) => t.agents.find((a) => a.sub === r.crit)?.name || r.crit);
  let h = `<div class="tm"><div class="tm-nav"><button data-d="-1">← previous</button> <span class="small">team ${TMV.cur + 1} of ${D.teams.length}, by start</span> <button data-d="1">next →</button></div>`;
  h += `<p class="small tm-sum">Rollout ${t.ro}: ${b(t.wall)} team = ${b(t.setup_s)} before the first round (boxes start, board CLI install) + ${b(t.rounds_s)} in ${t.rounds.length} rounds + ${b(t.after_s)} after the last round (verifier, stop). `
    + (t.rounds.length ? `The barriers were held by ${t.rounds.map((r, i) => `${esc(crit[i])} (round ${r.r + 1}, others waited ${fmtS(r.wait_tail)} on it)`).join(", ")}.` : "No round was recorded.")
    + `${t.error ? ` <b class="fl">Lost: ${esc(t.err_class || t.error)}</b>.` : t.open ? ` <b>Still running when the capture ended</b>: its wall, last round and the model calls in flight are cut at the capture's end.` : ` Grades ${esc((t.grades || []).join(", "))}.`}</p>`;
  h += `<h4 class="th">Critical path <span class="small">the team's wall: before the first round, each round as the agent that held its barrier spent it, after the last round</span></h4>` + tmBar(tmParts(t.path), t.wall);
  h += `<div class="tm-zoom small">${TMV.zoom ? `<button id="tm-unzoom">whole team</button> ` : ""}drag across the lanes to zoom in; click a segment for its details</div><div id="tm-lanes"></div>`;
  h += tmLegend(["model", "tokenize", "tok_queue", "exec_start", "bash", "file", "board", "board_lock", "board_io", "board_poll", "exec_end", "team_wait", "start", "grade", "stop", "other"]);
  h += `<div id="tm-det"></div>`;
  // rounds
  const [rnd, rndBar] = pgRows("tm-rounds", t.rounds.map((r, i) => [r, crit[i]]), t.i), [ags, agBar] = pgRows("tm-ag", t.agents, t.i);
  h += `<h4 class="th">Rounds <span class="small">who held each barrier, what that agent did in the round, and in the tail (after the second-slowest agent was done)</span></h4><div class="sbx-scroll"><table class="ttab tm-rounds"><thead><tr><th>Round</th><th class="n">length</th><th>held by</th><th class="n">tail</th><th>its round, by state</th><th>its tail, by state</th>${t.agents.map((a) => `<th class="n">${esc(a.name)} done at</th>`).join("")}</tr></thead><tbody>${rnd.map(([r, cr]) =>
    `<tr><td class="mono">${r.r + 1}</td><td class="n mono">${fmtS(r.t1 - r.t0)}</td><td>${esc(cr)}${r.open ? ' <span class="faint">(still running at the end)</span>' : ""}</td><td class="n mono">${fmtS(r.wait_tail)}</td><td style="min-width:180px">${tmBar(tmParts(r.split), tmSum(r.split), "thin")}</td><td style="min-width:140px">${tmBar(tmParts(r.tail), tmSum(r.tail), "thin")}</td>${t.agents.map((a) => { const p = r.per[a.sub]; return `<td class="n mono${a.sub === r.crit ? " fl" : ""}">${p ? "+" + fmtS(p[1] - r.t0) : "–"}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div>${rndBar}`;
  // agents
  h += `<h4 class="th">Agents <span class="small">each agent's time in the team, by state (the parts add up to the team's wall)</span></h4><div class="sbx-scroll"><table class="ttab tm-ag"><thead><tr><th>Agent</th><th style="min-width:340px">by state</th><th class="n">model calls</th><th class="n">model</th><th class="n">bash</th><th class="n">board</th><th class="n">exec start</th><th class="n">waiting</th><th class="n">unattributed</th></tr></thead><tbody>${ags.map((a) => {
    const s = a.split, bd = ["board", "board_lock", "board_io", "board_poll"].reduce((x, k) => x + (s[k] || 0), 0);
    return `<tr><td><b>${esc(a.name)}</b></td><td>${tmBar(tmParts(s), tmSum(s), "thin")}</td><td class="n mono">${a.n_model}</td><td class="n mono">${fmtS(s.model || 0)}</td><td class="n mono">${fmtS(s.bash || 0)}</td><td class="n mono">${fmtS(bd)}</td><td class="n mono">${fmtS(s.exec_start || 0)}</td><td class="n mono">${fmtS(s.team_wait || 0)}</td><td class="n mono">${fmtS(s.other || 0)}</td></tr>`;
  }).join("")}</tbody></table></div>${agBar}`;
  h += tmBoxCpu(t);
  el.innerHTML = h + `</div>`; tmFlames(el);
  $$(".tm-nav button", el).forEach((x) => (x.onclick = () => { const n = clamp(TMV.cur + +x.dataset.d, 0, D.teams.length - 1); tmOpen(n); }));
  const uz = $("#tm-unzoom", el); if (uz) uz.onclick = () => { TMV.zoom = null; renderDrill(true); };
  tipify(el);
  const c = tmChunk(t.i), draw = () => { TMV.d = c.data; tmLanes(t); if (TMV.sel != null) tmDetail(TMV.sel); };
  if (c.data) return draw();
  $("#tm-lanes").innerHTML = `<p class="small faint">Loading this team's calls…</p>`;
  const cur = TMV.cur;
  c.p.then(() => { if (TMV.cur === cur && $("#tm-lanes")) draw(); }, (e) => { const x = $("#tm-lanes"); if (x) x.innerHTML = `<p class="fl">Could not load this team's calls: ${esc(e.message)}</p>`; });
}

// the lanes: a critical-path row, then one row per agent; round barriers across all rows
function tmLanes(t) {
  const box = $("#tm-lanes"); if (!box) return;
  const D = R.teams, S = TMV.d.seg, idx = tmPrep().byTeam.get(t.i) || [];
  const [va, vb] = TMV.zoom || [t.t0, t.t1];
  const W = Math.max(400, box.clientWidth || 1200), L = 110, RW = W - 8, axisH = 22, lh = 26, gap = 6;
  const rows = [{ name: "critical path", crit: true }, ...t.agents.map((a) => ({ name: a.name, sub: a.sub }))];
  const H = axisH + rows.length * (lh + gap) + 6, x = (v) => L + ((v - va) / (vb - va)) * (RW - L);
  const out = [`<svg class="wf tm-svg" width="${W}" height="${H}" xmlns="${SVGNS}"><defs><pattern id="tm-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#e6eaec"/><rect width="2.2" height="6" fill="#aab6bd"/></pattern><clipPath id="tmclip"><rect x="${L}" y="0" width="${RW - L}" height="${H}"/></clipPath></defs>`];
  const step = niceStep(vb - va, RW - L);
  for (let s = Math.ceil((va - t.t0) / step) * step; s <= vb - t.t0 + 1e-9; s += step) {
    const xx = x(t.t0 + s); out.push(`<line x1="${f1(xx)}" x2="${f1(xx)}" y1="${axisH - 6}" y2="${H - 4}" class="grid"/>`);
    if (xx > L + 16 && xx < RW - 16) out.push(`<text x="${f1(xx)}" y="${axisH - 9}" class="mu m s11" text-anchor="middle">+${esc(fmtAxis(s, step))}</text>`);
  }
  const segs = [];
  rows.forEach((row, n) => {
    const y = axisH + n * (lh + gap);
    out.push(`<text x="${L - 8}" y="${y + lh / 2 + 4}" text-anchor="end" class="${row.crit ? "tm-cl" : ""} s115">${esc(row.name)}</text>`);
    out.push(`<g clip-path="url(#tmclip)">`);
    for (const i of idx) {
      const s = S.sub[i];
      let a = S.t0[i], b = S.t1[i];
      if (row.crit) {
        // the critical path: in each wave/round, the agent that held its barrier; outside waves, in swarm mode the
        // orchestrator (sub 0), in Legion mode the holder of the first/last barrier.
        const r = t.rounds.find((r) => a < r.t1 && b > r.t0) || null;
        const holder = r ? r.crit : (D.mode === "swarm" || !t.rounds.length ? (t.agents[0]?.sub ?? 0) : (b <= (t.rounds[0]?.t0 ?? Infinity) ? t.rounds[0]?.crit : t.rounds[t.rounds.length - 1]?.crit));
        if (s !== holder) continue;
        if (r) { a = Math.max(a, r.t0); b = Math.min(b, r.t1); }
      } else if (s !== row.sub) continue;
      if (b < va || a > vb || b <= a) continue;
      const k = D.kinds[S.kind[i]], x0 = Math.max(L, x(a)), x1 = Math.min(RW, x(b));
      if (x1 - x0 < 0.15) continue;
      const to = S.ref[i] != null && !["model", "tokenize", "tok_queue", "team_wait"].includes(k) && TMV.d.execs.to?.[S.ref[i]];
      out.push(`<rect x="${f1(x0)}" y="${y}" width="${f1(Math.max(0.6, x1 - x0))}" height="${lh}" fill="${tmFill(k)}" data-i="${i}" class="tm-s${to ? " to" : ""}${TMV.sel === i ? " sel" : ""}"/>`);
      if (to && x1 - x0 > 50) out.push(`<text x="${f1(x0 + 4)}" y="${y + lh / 2 + 4}" class="tm-tot s11">timed out · ${esc(fmtS(b - a))}</text>`);
      segs.push(i);
    }
    out.push(`</g>`);
  });
  for (const r of t.rounds) {
    const xx = x(r.t1);
    if (xx < L || xx > RW) continue;
    out.push(`<line x1="${f1(xx)}" x2="${f1(xx)}" y1="${axisH - 4}" y2="${H - 4}" class="tm-bar-l"/><text x="${f1(xx - 3)}" y="${axisH + 9}" text-anchor="end" class="tm-bl s11">R${r.r + 1}</text>`);
  }
  out.push(`<rect id="tm-brush" x="0" y="0" width="0" height="${H}" class="tm-brush"/></svg>`);
  hideTip(); // a redraw removes the hovered segment before its pointerleave fires
  box.innerHTML = out.join("");
  const svg = box.firstChild, toT = (px) => va + ((px - L) / (RW - L)) * (vb - va);
  let drag = null;
  svg.onpointerdown = (e) => { const p = e.offsetX; if (p > L) { drag = { p0: p, moved: false }; svg.setPointerCapture(e.pointerId); } };
  svg.onpointermove = (e) => {
    if (drag) { if (Math.abs(e.offsetX - drag.p0) > 4) drag.moved = true; const br = $("#tm-brush", svg); br.setAttribute("x", Math.min(drag.p0, e.offsetX)); br.setAttribute("width", Math.abs(e.offsetX - drag.p0)); return; }
    const g = e.target.closest?.("[data-i]"); if (g) showTip(e, tmTip(+g.dataset.i)); else hideTip();
  };
  svg.onpointerleave = hideTip;
  svg.onpointerup = (e) => {
    const d = drag; drag = null;
    if (d && d.moved) { const a = toT(Math.min(d.p0, e.offsetX)), b2 = toT(Math.max(d.p0, e.offsetX)); if (b2 - a > 0.05) { TMV.zoom = [a, b2]; renderDrill(true); } return; }
    const g = document.elementFromPoint(e.clientX, e.clientY)?.closest?.("[data-i]"); if (g) { TMV.sel = +g.dataset.i; $$(".tm-s.sel", svg).forEach((r) => r.classList.remove("sel")); g.classList.add("sel"); tmDetail(TMV.sel); }
  };
}
// what the barrier's holder did during [a, b]: "agent-004 (bash timed out after 2m 0s)", or its main state
function tmHolder(t, r, a, b) {
  const D = R.teams, S = TMV.d.seg, X = TMV.d.execs, parts = {};
  let to = null;
  for (const j of tmPrep().byTeam.get(t.i) || []) {
    if (S.sub[j] !== r.crit) continue;
    const o = Math.min(S.t1[j], b) - Math.max(S.t0[j], a); if (o <= 0) continue;
    const k = D.kinds[S.kind[j]]; parts[k] = (parts[k] || 0) + o;
    const x = S.ref[j]; if (x != null && !["model", "tokenize", "tok_queue", "team_wait"].includes(k) && X.to?.[x]) to = x;
  }
  const name = t.agents.find((x) => x.sub === r.crit)?.name || String(r.crit);
  if (to != null) return `${name} (${X.name[to]} timed out after ${fmtS(X.t1[to] - X.t0[to])})`;
  const top = Object.entries(parts).sort((x, y) => y[1] - x[1])[0];
  return top ? `${name} (${tmL(top[0])} ${pct(top[1] / Math.max(1e-9, b - a))})` : name;
}
// Python processes py-spy sampled inside this agent's box during [a, b] (the teams sampler, from the host)
function tmBoxProcs(t, agent, a, b) {
  const B = TMV.d.box_spy, P = Array.isArray(B) ? B : B?.procs || [];
  return P.filter((p) => p.team === t.board && p.agent === agent && p.t0 <= b && (p.t1 ?? p.t0) >= a);
}
function tmBoxProc(p) {
  const r = R.teams.box_spy.rate;
  return `<h4 class="th">Inside the box: <span class="mono">${esc((p.cmd || "").slice(0, 160))}</span> <span class="small">pid ${p.pid}, ${fmtI(p.n)} samples at ${r} Hz (${fmtS(p.n / r)})</span></h4>`
    + (p.top.length ? tmFlameBox(Object.fromEntries(p.top), r, `pid ${p.pid}`, null, `py-spy from the host at ${r} Hz, its top stacks.`) : `<p class="small faint">no samples: ${esc(p.why || "")}</p>`);
}
function tmTip(i) {
  const D = R.teams, S = TMV.d.seg, k = D.kinds[S.kind[i]], t = D.teams[S.team[i]], ag = t.agents.find((a) => a.sub === S.sub[i]);
  const r = k === "team_wait" ? t.rounds.find((x) => x.r === S.ref[i]) : null;
  return `<b>${esc(r ? "waiting for " + tmHolder(t, r, S.t0[i], S.t1[i]) : tmL(k))}</b> · ${esc(ag?.name || "")}<br>${fmtS(S.t1[i] - S.t0[i])} at +${fmtS(S.t0[i] - t.t0)}${tmRefLine(i)}`;
}
function tmRefLine(i) {
  const D = R.teams, S = TMV.d.seg, k = D.kinds[S.kind[i]], ref = S.ref[i];
  if (ref == null) return "";
  if (k === "model") { const C = TMV.d.calls; return C.open?.[ref] ? `<br>${fmtI(C.p[ref])} prompt tokens · still running when the capture ended` : `<br>${fmtI(C.p[ref])} prompt → ${fmtI(C.c[ref])} completion tokens`; }
  if (k === "tokenize" || k === "tok_queue") { const T = TMV.d.toks; return `<br>queued ${fmtS(T.t0[ref] - T.tq[ref])}, ran ${fmtS(T.t1[ref] - T.t0[ref])}`; }
  if (k === "team_wait") return `<br>round ${ref + 1}`;
  const X = TMV.d.execs; if (X.t0[ref] == null) return "";
  const txt = X.txt?.[ref] != null ? TMV.d.cmds.cmd[X.txt[ref]] : null;
  return `<br>${X.to?.[ref] ? '<b class="fl">TIMED OUT</b> · ' : ""}${esc(X.name[ref])}${txt ? `<br><span class="mono">${esc(txt.slice(0, 160))}</span>` : ""}<br>exec ${fmtS(X.t1[ref] - X.t0[ref])}${X.sh[ref] != null ? `, podman exec start ${fmtS(X.sh[ref])}` : ""}${X.rc[ref] ? `, exit ${X.rc[ref]}` : ""}`;
}
// what the clicked segment was: the request, the command, the board call, who it waited for; and the rollout
// worker's stacks in its time
function tmDetail(i) {
  const el = $("#tm-det"); if (!el) return;
  const D = R.teams, S = TMV.d.seg, k = D.kinds[S.kind[i]], t = D.teams[S.team[i]], ref = S.ref[i], a = S.t0[i], b = S.t1[i];
  const ag = t.agents.find((x) => x.sub === S.sub[i]), row = (l, v) => `<tr><td class="faint">${esc(l)}</td><td class="mono">${v}</td></tr>`;
  let h = `<div class="sbx-detail tm-detail" style="border-left-color:${tmC(k)}"><b>${esc(tmL(k))}</b> · ${esc(ag?.name || "")} · ${fmtS(b - a)} at +${fmtS(a - t.t0)}<table class="tlp-t small"><tbody>`;
  if (k === "model" && ref != null) {
    const C = TMV.d.calls, w = C.t1[ref] - C.t0[ref];
    h += row("request", `${fmtS(w)} wall, ${fmtI(C.p[ref])} prompt tokens, ${fmtI(C.c[ref])} completion tokens${C.r?.[ref] ? ` (${fmtI(C.r[ref])} reasoning)` : ""}`) + (C.role?.[ref] ? row("actor role", esc(C.role[ref])) : "") + row("decode rate", C.c[ref] && w > 0 ? `${(C.c[ref] / w).toFixed(0)} tok/s (completion / wall; prefill not split)` : "–") + row("status", C.open?.[ref] ? "still running when the capture ended (its wall is cut there)" : esc(C.st[ref] ?? "ok"));
  } else if ((k === "tokenize" || k === "tok_queue") && ref != null) {
    const T = TMV.d.toks; h += row("chat template render", `queued ${fmtS(T.t0[ref] - T.tq[ref])} for the tokenize thread, ran ${fmtS(T.t1[ref] - T.t0[ref])}`);
  } else if (k === "team_wait") {
    const r = t.rounds.find((r) => r.r === ref), hold = t.agents.find((x) => x.sub === r?.crit);
    if (r) {
      h = h.replace(`<b>${esc(tmL(k))}</b>`, `<b>waiting for ${esc(tmHolder(t, r, a, b))}</b>`);
      h += row("round", `${r.r + 1}: this agent was done at +${fmtS(r.per[S.sub[i]][1] - r.t0)}, the barrier came at +${fmtS(r.t1 - r.t0)}`) + row("waiting for", esc(hold?.name || "?"));
      // what the holder did while this agent waited
      const parts = {}; for (const j of tmPrep().byTeam.get(t.i)) { if (S.sub[j] !== r.crit) continue; const o = Math.min(S.t1[j], b) - Math.max(S.t0[j], a); if (o > 0) parts[D.kinds[S.kind[j]]] = (parts[D.kinds[S.kind[j]]] || 0) + o; }
      h += `</tbody></table><div class="small">What ${esc(hold?.name || "it")} did meanwhile:</div>${tmBar(tmParts(parts), b - a, "thin")}<table class="tlp-t small"><tbody>`;
    }
  } else if (ref != null && TMV.d.execs.t0[ref] != null) {
    const X = TMV.d.execs;
    h += row(tmIsSwarm() ? "tool / phase" : "host exec", `${esc(X.name[ref])} (${esc(tmL(X.kind[ref]))}), ${fmtS(X.t1[ref] - X.t0[ref])}, exit ${X.rc[ref] ?? "–"}${X.rt_err[ref] ? ` · <b class="fl">${esc(X.rt_err[ref])}</b>` : ""}`);
    if (!tmIsSwarm()) {
      h += row("podman exec start", X.sh[ref] != null ? `${fmtS(X.sh[ref])} until the command's bash started` : "no bash stamp (no BASH_ENV hook in this exec)")
        + row("execs in flight on the node", fmtI(X.infl[ref]));
      if (X.to?.[ref]) h += row("timed out", `<b class="fl">yes: killed by its timeout after ${fmtS(X.t1[ref] - X.t0[ref])} (exit ${X.rc[ref]})</b>`);
      const ci = X.txt?.[ref];
      if (ci != null) {
        const C = TMV.d.cmds;
        h += row("command", `<pre class="tm-pre">${esc(C.cmd[ci])}</pre>`) + row(`output (${fmtI(C.n_out[ci])} chars)`, `<pre class="tm-pre">${esc(C.head[ci] || "")}${C.tail[ci] ? `\n…\n${esc(C.tail[ci])}` : ""}</pre>`);
      } else h += row("command", '<span class="faint">not recorded (AGPROF_SANDBOX_ARGS=1 records it)</span>');
    }
    const ag = t.agents.find((x) => x.sub === S.sub[i]);
    for (const p of tmBoxProcs(t, ag?.name, X.t0[ref] - 0.5, X.t1[ref] + 0.5)) h += tmBoxProc(p);
    const bi = X.board[ref];
    if (bi != null) {
      const B = TMV.d.board;
      h += row("board call", `${esc(B.cmd[bi])} ${esc(JSON.stringify(B.args[bi] || {}))}${B.err[bi] ? ` · <b class="fl">${esc(B.err[bi])}</b>` : ""}${B.n[bi] != null ? ` · ${B.n[bi]} messages returned` : ""}`)
        + row("python start", B.ps[bi] != null ? fmtS(B.t0[bi] - B.ps[bi]) : "–") + row("script", fmtS(B.t1[bi] - B.t0[bi]))
        + row("lock", `${B.ln[bi] || 0} lock${B.ln[bi] === 1 ? "" : "s"} (${B.lwx[bi] || 0} exclusive), waited ${fmtS(B.lw[bi] || 0)}, held ${fmtS(B.lh[bi] || 0)}`)
        + row("board file", `read ${fmtI(B.rb[bi])} B in ${fmtS(B.rs[bi] || 0)}, wrote ${fmtI(B.wb[bi])} B in ${fmtS(B.ws[bi] || 0)}`)
        + (B.sn[bi] ? row("wait polling", `${B.sn[bi]} sleeps, ${fmtS(B.ss[bi])}`) : "") + row("exec end", fmtS(X.t1[ref] - B.t1[bi]));
    }
  }
  h += `</tbody></table>`;
  // stacks of the thread class that ran this state, in the 1 s windows it overlaps (Legion sampler)
  if (!tmIsSwarm() || D.stacks || D.more?.stacks) {
    const cls = k === "tokenize" ? "tokenize" : ["model", "other", "tok_queue", "team_wait"].includes(k) ? "MainThread" : "sandbox";
    h += tmStackTable(cls, a, b, `The rollout worker's <b>${esc(cls)}</b> thread${cls === "sandbox" ? "s" : ""} in this time (py-spy, 1 s windows from ${fmtS(Math.floor(a) - t.t0)} to ${fmtS(Math.ceil(b) - t.t0)} after the team's start)`);
  }
  el.innerHTML = h + `</div>`; tmFlames(el);
}
// the top stacks of one thread class between a and b (seconds from the run's start), busy ones first
// CPU stacks through the viewer's flame (cpuFlame): a placeholder now, drawn by tmFlames once it is in the page
const TMF = [];
function tmFlameBox(stacks, rate, rootName, thread, head) {
  TMF.push({ stacks, rate, rootName, thread, head });
  return `<div class="tm-fl" data-f="${TMF.length - 1}"></div>`;
}
function tmFlames(el) { $$(".tm-fl[data-f]", el).forEach((d) => { const f = TMF[+d.dataset.f]; if (f) cpuFlame(d, f.stacks, f.rate, f.rootName, f.thread, f.head); }); }
// the rollout worker's py-spy samples of some thread classes in [a, b], one root per class (waiting samples
// included, as in the other CPU flames: their blocking leaf frames are hatched)
function tmStackTable(classes, a, b, title) {
  // the whole capture (the overview): summed by the builder (build/teams.py: _stacks_all) until the rows are read
  const D = R.teams;
  if (a === -1e9 && D.more?.stacks_all && D._got?.stacks !== true) {
    if (!tmGot("stacks_all")) return tmWait("stacks");
    const K = D.stacks_all, stacks = {};
    if (!K.busy && !K.idle) return `<p class="small faint">No py-spy sample of the ${esc(classes.filter((c) => K.threads.includes(c)).join(", "))} thread in this time.</p>`;
    for (const [th, s, n] of K.pairs) stacks[`thread: ${K.threads[th]};` + K.stacks[s].map((f) => K.frames[f]).join(";")] = n;
    return tmFlameBox(stacks, K.rate || 25, "rollout worker", null, `${title}: py-spy at ${K.rate} Hz, ${fmtN(K.busy + K.idle)} samples, ${pct(K.busy / (K.busy + K.idle))} running, ${pct(K.idle / (K.busy + K.idle))} waiting.`);
  }
  if (!tmGot("stacks")) return tmWait("stacks");
  const K = R.teams.stacks;
  if (!K || !K.rows) return `<p class="small faint">No stacks of the rollout worker: ${esc(K?.why || "py-spy did not run")}.</p>`;
  const want = new Set((Array.isArray(classes) ? classes : [classes]).map((c) => K.threads.indexOf(c))), Rw = K.rows, stacks = {};
  let busy = 0, idle = 0;
  const keys = new Map();   // (thread, stack) -> its folded line, built once (a long capture has hundreds of thousands of rows)
  for (let j = 0; j < Rw.t.length; j++) {
    if (!want.has(Rw.th[j]) || Rw.t[j] + 1 <= Math.floor(a) || Rw.t[j] >= Math.ceil(b)) continue;
    const s = Rw.stack[j], kk = Rw.th[j] * K.stacks.length + s;
    let key = keys.get(kk);
    if (key === undefined) keys.set(kk, (key = `thread: ${K.threads[Rw.th[j]]};` + K.stacks[s].map((f) => K.frames[f]).join(";")));
    stacks[key] = (stacks[key] || 0) + Rw.n[j];
    if (K.idle[s]) idle += Rw.n[j]; else busy += Rw.n[j];
  }
  if (!busy && !idle) return `<p class="small faint">No py-spy sample of the ${esc([...want].map((i) => K.threads[i]).join(", "))} thread in this time.</p>`;
  const one = want.size === 1 ? K.threads[[...want][0]] : null;
  return tmFlameBox(stacks, K.rate || 25, "rollout worker", one, `${title}: py-spy at ${K.rate} Hz, ${fmtN(busy + idle)} samples, ${pct(busy / (busy + idle))} running, ${pct(idle / (busy + idle))} waiting.`);
}
// this team's boxes' CPU over its time
function tmBoxCpu(t) {
  const C = R.teams.box_cpu ? { ...R.teams.box_cpu, boxes: t.boxes } : R.teams.cpu; if (!C) return "";
  const keys = Object.keys(C.boxes).filter((k) => C.boxes[k].ro === t.ro);
  if (!keys.length) return `<p class="small faint">CPU of this team's boxes: not sampled${C.n_boxes ? " (only the boxes with the most CPU are kept)" : ""}.</p>`;
  const series = keys.map((k) => ({ name: C.boxes[k].agent || k, v: tmDense(C.boxes[k].cores, C.t.length) }));
  return `<h4 class="th">This team's boxes, CPU <span class="small">cores, sampled once a second (${esc(Object.entries(C.box_how || {}).map(([k, v]) => `${k}: ${v}`).join(", "))})</span></h4>` + tmChart(C.t, series, [t.t0, t.t1], false);
}
const tmDense = (sp, n) => { if (Array.isArray(sp) && sp.length === n && !Array.isArray(sp[0])) return sp; const o = new Array(n).fill(0); for (const [i, v] of sp || []) o[i] = v; return o; };

// ---------------------------------------------------------------- CPU
const TM_PAL = ["#2f6bd8", "#c62f8c", "#e0a800", "#14865a", "#7a4fd0", "#d27410", "#6b625a", "#d1372c", "#5aa597", "#8d9aa3", "#b0446b", "#3fcf8e"];
// lines (or stacked areas) of [{name, v}] over times `ts`, between w[0] and w[1]
function tmChart(ts, series, w, stack, H = 150) {
  const W = Math.max(400, ($("#d-pane")?.clientWidth || 1200) - 40), L = 46, RW = W - 10, T0 = 8, B = H - 20;
  const [va, vb] = w || [ts[0], ts[ts.length - 1]], i0 = Math.max(0, ts.findIndex((x) => x >= va)), i1 = ts.findLastIndex((x) => x <= vb);
  if (i0 < 0 || i1 <= i0) return `<p class="small faint">No sample in this time.</p>`;
  const cum = new Array(ts.length).fill(0), lines = [];
  let mx = 0;
  for (const s of series) {
    const pts = []; for (let i = i0; i <= i1; i++) { const v = (s.v[i] || 0) + (stack ? cum[i] : 0); pts.push(v); if (v > mx) mx = v; }
    lines.push({ ...s, pts, base: stack ? cum.slice(i0, i1 + 1) : null });
    if (stack) for (let i = i0; i <= i1; i++) cum[i] += s.v[i] || 0;
  }
  mx = mx > 0 ? mx * 1.08 : 1;
  const x = (t) => L + ((t - va) / (vb - va)) * (RW - L), y = (v) => B - (v / mx) * (B - T0);
  const out = [`<svg class="tm-chart" width="${W}" height="${H}" xmlns="${SVGNS}">`];
  const ys = niceStep(mx, (B - T0) * 2); for (let v = 0; v <= mx; v += ys) out.push(`<line x1="${L}" x2="${RW}" y1="${f1(y(v))}" y2="${f1(y(v))}" class="grid"/><text x="${L - 4}" y="${f1(y(v)) + 4}" text-anchor="end" class="mu s11">${+v.toFixed(2)}</text>`);
  const xs = niceStep(vb - va, RW - L); for (let t = Math.ceil(va / xs) * xs; t <= vb; t += xs) out.push(`<text x="${f1(x(t))}" y="${H - 4}" text-anchor="middle" class="mu s11">${esc(fmtAxis(t - (w ? w[0] : 0), xs))}</text>`);
  lines.forEach((l, n) => {
    const c = TM_PAL[n % TM_PAL.length], P = l.pts.map((v, j) => `${f1(x(ts[i0 + j]))},${f1(y(v))}`);
    if (stack) out.push(`<polygon points="${P.join(" ")} ${l.base.map((v, j) => `${f1(x(ts[i0 + j]))},${f1(y(v))}`).reverse().join(" ")}" fill="${c}" fill-opacity=".75"><title>${esc(l.name)}</title></polygon>`);
    else out.push(`<polyline points="${P.join(" ")}" fill="none" stroke="${c}" stroke-width="1.4"><title>${esc(l.name)}</title></polyline>`);
  });
  out.push(`</svg>`);
  return out.join("") + `<div class="legend tm-leg">${lines.map((l, n) => `<span><i style="background:${TM_PAL[n % TM_PAL.length]}"></i>${esc(l.name)} <span class="faint mono">mean ${(l.pts.reduce((a, v, j) => a + v - (l.base ? l.base[j] : 0), 0) / l.pts.length).toFixed(2)}</span></span>`).join("")}</div>`;
}
function tmCpu(el) {
  if (!tmGot("cpu")) { el.innerHTML = tmWait("cpu"); return; }
  const C = R.teams.cpu;
  if (!C) { el.innerHTML = `<p class="small">No CPU samples from the teams sampler in this capture.</p>`; return; }
  let h = `<div class="tm"><p class="small">Cores used, once a second. Processes from the sidecar; the rollout worker's threads, the container runtime and the boxes from the teams sampler (a process of its own, so its /proc walks never take the worker's GIL). Times are seconds from the run's start.</p>`;
  if (C.proc) {
    const P = C.proc, pick = (pre) => Object.keys(P.cores).filter((k) => k.startsWith(pre));
    const sum = (ks) => P.t.map((_, i) => ks.reduce((a, k) => a + (P.cores[k][i] || 0), 0));
    const ser = [{ name: "rollout worker", v: sum(pick("rollout")) }, { name: "vLLM (all processes)", v: sum(pick("vllm")) }, ...pick("trainer_r").map((k) => ({ name: k.replace("trainer_r", "trainer rank "), v: P.cores[k].map((x) => x || 0) }))];
    h += `<h4 class="th">Processes</h4>` + tmChart(P.t, ser, null, false);
  }
  const thr = Object.entries(C.threads), topT = thr.slice(0, 7), rest = thr.slice(7);
  const tser = topT.map(([k, v]) => ({ name: k, v }));
  if (rest.length) tser.push({ name: `${rest.length} other classes`, v: C.t.map((_, i) => rest.reduce((a, [, v]) => a + v[i], 0)) });
  h += `<h4 class="th">Rollout worker, by thread <span class="small">stacked; thread names with their pool numbers cut (sandbox = the example's exec pool, tokenize = its chat-template thread)</span></h4>` + tmChart(C.t, tser, null, true);
  h += `<h4 class="th">Container runtime <span class="small">the podman CLI calls the rollout worker reaped (with the conmon and crun they waited for), and the runtime processes alive at a tick</span></h4>`
    + tmChart(C.t, [{ name: "podman CLI calls (reaped by the rollout worker)", v: C.kids }, ...Object.entries(C.runtime).map(([k, v]) => ({ name: k + " (alive at a tick)", v }))], null, true);
  h += `<h4 class="th">Boxes <span class="small">${C.n_boxes} boxes seen (${esc(Object.entries(C.box_how || {}).map(([k, v]) => `${k}: ${v}`).join(", "))}); a box's processes that start and end between two ticks are not seen</span></h4>`
    + tmChart(C.t, [{ name: "all boxes", v: C.box_total }], null, false);
  const top = Object.entries(C.boxes).map(([k, b]) => [k, b, tmDense(b.cores, C.t.length).reduce((a, v) => a + v, 0)]).sort((a, b) => b[2] - a[2]);
  const [topRows, topBar] = pgRows("tm-box", top);
  h += `<table class="ttab"><thead><tr><th>Box</th><th>Rollout</th><th class="n">CPU seconds</th></tr></thead><tbody>${topRows.map(([k, b, s]) => `<tr><td class="mono">${esc(b.agent || k)}</td><td class="mono">${b.ro ?? "–"}</td><td class="n mono">${s.toFixed(1)}</td></tr>`).join("")}</tbody></table>${topBar}`;
  if (C.errors?.length) h += `<p class="small fl">Sampler errors: ${esc(C.errors.join("; "))}</p>`;
  el.innerHTML = h + `</div>`; tmFlames(el);
}

// ---------------------------------------------------------------- Rollout worker threads (py-spy)
function tmStacks(el) {
  if (![tmGot("stacks"), tmGot("cpu")].every(Boolean)) { el.innerHTML = tmWait("stacks"); return; }
  const K = R.teams.stacks;
  if (!K || !K.rows) { el.innerHTML = `<p class="small">No stacks of the rollout worker: ${esc(K?.why || "the teams sampler's py-spy did not run")}.</p>`; return; }
  const Rw = K.rows, per = K.threads.map(() => ({ busy: 0, idle: 0 }));
  for (let j = 0; j < Rw.t.length; j++) per[Rw.th[j]][K.idle[Rw.stack[j]] ? "idle" : "busy"] += Rw.n[j];
  // the kernel's CPU per thread class (the sampler's /proc ticks): a thread in time.sleep or a C wait looks "running" to
  // py-spy when its innermost Python frame is the loop around the call, so the table sorts by CPU
  const C = R.teams.cpu, cpuS = (c) => { const v = C?.threads?.[c]; if (!v) return null; let a = 0; for (let j = 0; j < v.length; j++) a += v[j] * ((C.t[j + 1] ?? C.t[j] + 1) - C.t[j]); return a; };
  const order = K.threads.map((c, i) => [c, i]).sort((a, b) => (cpuS(b[0]) ?? -1) - (cpuS(a[0]) ?? -1) || per[b[1]].busy - per[a[1]].busy);
  if (!TMV.cls || !K.threads.includes(TMV.cls)) TMV.cls = order[0][0];
  const t0 = arrMin(Rw.t), t1 = arrMax(Rw.t) + 1;
  let h = `<div class="tm"><p class="small">py-spy on the rollout worker over the whole capture (${K.runs} runs at ${K.rate} Hz, every thread, idle ones included${K.failed ? `; ${K.failed} runs gave nothing: ${esc(K.why || "")}` : ""}), cut into 1 s windows per thread class. A sample is "waiting" when its innermost frame is a wait (select, poll, a lock, a queue, sleep); a sleep in C under a Python loop still reads as running, so the last column gives the kernel's CPU time for each class.</p>`;
  const [cls, clsBar] = pgRows("tm-cls", order);
  h += `<table class="ttab calls tm-cls"><thead><tr><th>Thread class</th><th class="n">running, thread-seconds</th><th class="n">waiting, thread-seconds</th><th class="n">running share</th><th class="n">CPU (kernel), seconds</th></tr></thead><tbody>${cls.map(([c, i]) => {
    const p = per[i], r = K.rate || 1;
    return `<tr data-c="${esc(c)}"${c === TMV.cls ? ' class="cur"' : ""}><td class="mono">${esc(c)}</td><td class="n mono">${fmtS(p.busy / r)}</td><td class="n mono">${fmtS(p.idle / r)}</td><td class="n mono">${pct(p.busy / Math.max(1, p.busy + p.idle))}</td><td class="n mono">${cpuS(c) == null ? "–" : fmtS(cpuS(c))}</td></tr>`;
  }).join("")}</tbody></table>${clsBar}`;
  // the chosen class's running samples per 10 s
  const th = K.threads.indexOf(TMV.cls), bins = Math.ceil((t1 - t0) / 10), ts = Array.from({ length: bins }, (_, i) => t0 + i * 10), v = new Array(bins).fill(0);
  for (let j = 0; j < Rw.t.length; j++) if (Rw.th[j] === th && !K.idle[Rw.stack[j]]) v[Math.floor((Rw.t[j] - t0) / 10)] += Rw.n[j] / (K.rate || 1) / 10;
  h += `<h4 class="th">${esc(TMV.cls)}: running, threads busy on average per 10 s</h4>` + tmChart(ts, [{ name: TMV.cls + " running", v }], null, false, 120);
  h += tmStackTable(TMV.cls, t0, t1, `Top stacks of <b>${esc(TMV.cls)}</b> over the capture`, 15);
  const B = R.teams.box_spy;
  if (B) {
    const P = B.top || [...B.procs].sort((x, y) => y.n - x.n), [spy, spyBar] = pgRows("tm-spy", P);   // a split bundle keeps the 40 most sampled in its index
    h += `<h3 class="sbx-h">Python processes inside the boxes <span class="small">py-spy from the host on each box Python process a 1 s tick saw (${B.n ?? P.length} processes${B.skipped ? `, ${B.skipped} skipped at the cap` : ""}); shorter ones are not seen</span></h3>`
      + `<table class="ttab calls"><thead><tr><th>Rollout</th><th>Agent</th><th>Command</th><th class="n">seen at</th><th class="n">sampled</th><th>Innermost frame</th></tr></thead><tbody>${spy.map((p) => {
        const t = R.teams.teams.find((x) => x.board === p.team), leaf = (p.top ? p.top[0]?.[0].split(";").pop() : p.leaf) || p.why || "";
        return `<tr><td class="mono">${t ? t.ro : "–"}</td><td>${esc(p.agent)}</td><td class="mono small">${esc((p.cmd || "").slice(0, 120))}</td><td class="n mono">${fmtS(p.t0)}</td><td class="n mono">${fmtS(p.n / B.rate)}</td><td class="mono small">${esc(leaf.slice(0, 140))}</td></tr>`;
      }).join("")}</tbody></table>${spyBar}`;
  }
  el.innerHTML = h + `</div>`; tmFlames(el);
  $$(".tm-cls tr[data-c]", el).forEach((tr) => (tr.onclick = () => { TMV.cls = tr.dataset.c; renderDrill(true); }));
}

// "Teams" buttons elsewhere (the Sandboxes view of a team rollout) open this section on that team
document.addEventListener("click", (e) => {
  const b = e.target.closest?.(".tm-go");
  if (!b || !R?.teams) return;
  select("teams");
  if (b.dataset.i !== "") tmOpen(+b.dataset.i);
});
