// ---------------------------------------------------------------- header, time budget, ranked bottlenecks
function renderHeader() {
  const m = R.meta;
  $("#eyebrow").textContent = `AsyncGRPO · profiled run · ${m.hardware || ""}`;
  const nModel = (R.rollouts?.gen || []).reduce((a, g) => a + (g?.length || 0) / 2, 0);
  const chips = [
    ["model", m.model], ["dataset", m.dataset], ["steps", R.steps.length], ["wall", fmtS(R.T)],
    R.nReq || !nModel ? ["requests", fmtI(R.nReq)] : ["model calls", fmtI(nModel)],["trl", (m.versions?.trl || "").slice(0, 9)], ["vLLM", m.versions?.vllm], ["torch", m.versions?.torch],
  ].filter((x) => x[1] != null && x[1] !== "");
  $("#chips").innerHTML = chips.map(([k, v]) => `<span class="chip">${k} <b>${esc(String(v))}</b></span>`).join("");
  $("#notes").innerHTML = (m.findings?.intro ? [m.findings.intro] : []).concat(m.notes || []).map((n) => `<li>${esc(n)}</li>`).join("");
  $("#cfg").textContent = JSON.stringify(m.config || {}, null, 2);
}

const LIGHT = new Set(["sync_transfer", "sync_resume", "collate", "log", "other", "cause:tail"]);
// The trainer's wall time in the window as a three-level flame: blocked or working, then stage, then cause.
const BUD = { zoom: null };
function renderBudget(S) {
  const t = R.trainers[0];
  $("#budcard").hidden = !t;
  if (!t) { renderVerdict(S); return; }
  const b = S.nodes[t].b, dur = S.dur;
  const stage = (k) => ({ k, label: stageLabel(k).replace(/ \(.*/, ""), v: b[k] || 0, c: stageColor(k) });
  const causeTot = Object.values(S.causes).reduce((a, x) => a + x, 0) || 1;
  const wait = stage("wait_data");
  wait.kids = Object.entries(S.causes).filter((e) => e[1] > 0).sort((x, y) => y[1] - x[1]).map(([k, v]) => ({ k: "cause:" + k, label: CAUSES[k].label, v: (v / causeTot) * wait.v, c: cssv(CAUSES[k].c) }));
  const pause = { ...stage("sync_pause"), label: "stuck in /pause" };
  pause.kids = [{ k: "api", label: "request queued in the vLLM API servers; vLLM keeps generating", v: pause.v, c: cssv("--heat2") }];
  const groups = [
    { label: "Blocked", cls: "blk", kids: [wait, pause] },
    { label: "Working", cls: "wrk", kids: ["backward", "forward", "optimizer", "collate", "log"].map(stage) },
    { label: "Weight transfer", cls: "syn", kids: ["sync_transfer", "sync_resume", "sync"].map(stage) },
    { label: "Untracked", cls: "oth", kids: [stage("other")] },
  ];
  const min = dur * 0.0015;
  const fx = (v) => ((1000 * v) / dur).toFixed(2); // flex-grow values below 1 would not fill the row
  const tipOf = (label, v) => `<b>${esc(label)}</b><br><span class="mono">${fmtS(v)} · ${pct(v / dur, 1)} of the window</span>`;
  const cell = (n, lvl) => `<div class="b${lvl}${LIGHT.has(n.k) ? " lt" : ""}" data-k="${n.k}" data-tip="${esc(tipOf(n.label, n.v))}" style="background:${n.c}"><b>${esc(n.label)}</b> ${pct(n.v / dur, n.v / dur < 0.02 ? 1 : 0)} · ${fmtS(n.v)}</div>`;
  let h = "";
  for (const g of groups) g.v = g.kids.reduce((a, k) => a + k.v, 0);
  if (BUD.zoom && !groups.some((g) => g.cls === BUD.zoom && g.v >= min)) BUD.zoom = null;
  for (const g of groups) {
    if (g.v < min || (BUD.zoom && g.cls !== BUD.zoom)) continue;
    h += `<div class="bg ${g.cls}" style="flex:${fx(g.v)}"><div class="b1" data-g="${g.cls}" data-tip="${esc(tipOf(g.label, g.v) + `<br>${BUD.zoom ? "click to zoom back out" : "click to zoom into this group"}`)}">${BUD.zoom ? "← all &nbsp;" : ""}<b>${g.label}</b> ${pct(g.v / dur, g.v / dur < 0.02 ? 1 : 0)}${BUD.zoom ? ` · ${fmtS(g.v)}` : ""}</div><div class="brow">`;
    for (const k of g.kids) {
      if (k.v < min) continue;
      h += `<div class="bs" style="flex:${fx(k.v)}">${cell(k, 2)}<div class="brow">${(k.kids || []).filter((c) => c.v >= min).map((c) => `<div class="bs" style="flex:${fx(c.v)}">${cell(c, 3)}</div>`).join("")}</div></div>`;
    }
    h += `</div></div>`;
  }
  $("#budget").innerHTML = h;
  $("#bud-title").textContent = `Trainer rank ${t.slice(9)}, ${fmtS(S.w0)} → ${fmtS(S.w1)} (${fmtS(dur)})`;
  $$("#budget [data-k]").forEach((e) => (e.onclick = () => budgetGo(e.dataset.k)));
  $$("#budget [data-g]").forEach((e) => (e.onclick = () => { BUD.zoom = BUD.zoom ? null : e.dataset.g; renderBudget(STATS); }));
  $$("#budget [data-tip]").forEach((e) => {
    e.onmousemove = (ev) => showTip(ev, e.dataset.tip); e.onmouseleave = hideTip;
    if (e.clientWidth < e.scrollWidth - 1 && e.clientWidth < 54) e.classList.add("tiny"); // no room for a label: colour only
  });
  renderVerdict(S);
}
// click a slice: put the map on the right layer and pin the slice's worst instance on the timeline
function budgetGo(k) {
  const t = R.trainers[0];
  const name = k.startsWith("cause:") ? "wait_data" : k === "api" ? "sync_pause" : k;
  setLayer(name === "wait_data" || name === "sync_pause" ? "blocking" : ["forward", "backward", "optimizer"].includes(name) ? "gpu" : "time");
  let worst = null;
  for (const s of R.leaf[t]) if (s.name === name && s.t1 >= W[0] && s.t0 <= W[1] && (!worst || s.t1 - s.t0 > worst.t1 - worst.t0)) worst = s;
  if (worst) { TL.pin = { ...worst, lane: t }; drawLanes(); readout(); }
  select(t);
  for (const id in MAP.nodes) MAP.nodes[id].g.classList.toggle("sel", id === t);
}

function renderVerdict(S) {
  if (!R.trainers.length) {
    const n = R.sbx ? sbHead().n_sb : 0;
    $("#lede").innerHTML = `No trainer in this capture: an OpenEnv server profiled on its own${n ? `, with <b>${n}</b> sandbox${n === 1 ? "" : "es"}` : ""}. Its rollouts, sandboxes, commands and model calls are in the drilldown's <b>Sandboxes</b> section below.`;
    return;
  }
  const t = R.trainers[0], N = S.nodes[t], pw = (N.b.sync_pause || 0) / S.dur, tok = S.req.tok || 1, lost = 1 - (S.req.fateTok[0] || 0) / tok;
  let h = R.steps.length ? "" : `<b class="r">No optimizer step</b> in this run${noStepWhy() ? `: ${noStepWhy()}` : ""}. `;
  h += `In this window the trainer computed for <b>${pct(N.busy)}</b> of the time.`;
  const parts = [];
  if (N.wait > 0.03) parts.push(`<b class="r">${pct(N.wait)}</b> waiting for rollouts`);
  if (pw > 0.03) parts.push(`<b class="r">${pct(pw)}</b> stuck in a <code>/pause</code> request queued in vLLM's API servers`);
  if (parts.length) h += ` It spent ${parts.join(" and ")}.`;
  if (S.req.n && lost > 0.05) h += ` <b class="r">${pct(lost)}</b> of the tokens vLLM generated were never trained on.`;
  $("#lede").innerHTML = h;
}

// why a run with a trainer made no step, from what the bundle holds (null when it cannot tell)
function noStepWhy() {
  const n = R.rollouts?.id?.length || 0, scoreHook = (R.meta.capture_status?.hooks_ok || []).includes("loop.score");
  if (!n) return "no rollout was recorded";
  if (scoreHook && !(R.lanes.rollout || []).some((s) => s.name === "score")) return `${fmtI(n)} rollouts ran, but no rollout group was scored (the score hook was attached and recorded none), so no batch reached the trainer`;
  return null;
}
function renderStory(S) {
  const F = R.meta.findings;
  let items = F?.items;
  if (!items?.length) {
    // no hand-written findings for this run: rank what the numbers show
    const t = R.trainers[0], N = S.nodes[t] || { wait: 0, b: {} }, pw = (N.b.sync_pause || 0) / S.dur;
    items = [
      [t ? N.wait : 0, { h: `The trainer is starved for rollouts ${pct(N.wait)} of the time`, p: `The rollout worker holds new rollouts back ${pct(S.gated)} of the time and vLLM is paused ${pct(S.paused, 1)}.`, go: { layer: "blocking", node: "queue" }, btn: "Show the blocking layer" }],
      [pw, { h: `/pause requests take ${pct(pw)} of the trainer's time`, p: "The request waits in the vLLM API servers while the engine keeps generating on old weights.", go: { layer: "blocking", node: "sync" }, btn: "Show weight sync" }],
      [S.staleTok, { h: `${pct(S.staleTok)} of generated tokens are dropped as stale`, p: "They were generated by a policy more than max_staleness versions behind the trainer.", go: { layer: "waste", node: "queue" }, btn: "Show the waste layer" }],
      R.sbx ? sbFinding() : sbxPending() ? null : toolFinding(S),   // a sandbox run's finding once its sandboxes are read
    ].filter((x) => x && x[0] > 0.05).sort((a, b) => b[0] - a[0]).map((x) => x[1]);
  }
  $("#rank").innerHTML = items.map((f, i) => `<li><span class="n">${i + 1}</span><div><h3>${esc(f.h)}</h3><p>${esc(f.p)}</p>${f.go ? `<button data-i="${i}">${esc(f.btn || "Show")} →</button>` : ""}</div></li>`).join("") || `<li><div><p>No bottleneck above 5% in this window.</p></div></li>`;
  $$("#rank button").forEach((b) => (b.onclick = () => goTo(items[+b.dataset.i].go)));
}
// jump the map, timeline and drilldown to what a finding talks about
function goTo(g) {
  if (g.sbx) { Object.assign(SBV, { at: null, lvl: null, page: 0 }); sbxShow("all"); return; }   // the whole list, no filter left from before
  if (g.layer) setLayer(g.layer);
  if (g.steps) {
    const ss = R.steps.filter((s) => s.step >= g.steps[0] && s.step <= g.steps[1]);
    if (ss.length) zoomTo(ss[0].t0, ss[ss.length - 1].t1);
  } else setView(...steadyWindow(), true);
  if (g.node) {
    select(g.node);
    if (g.tab) { DRILL.tab = g.tab; renderDrill(); }
    const id = g.tab?.startsWith("cpu:vllm_api") ? "api" : g.node;
    for (const k in MAP.nodes) MAP.nodes[k].g.classList.toggle("sel", k === id);
  }
  $("#stage").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- run index
const RUNS = { page: 0, per: 6 };
function renderRuns(runs, cur) {
  if (!runs?.length) return;
  $("#runscard").hidden = false;
  // trainer columns when a run has a trainer, sandbox columns when a run has sandboxes (an OpenEnv server profiled on its
  // own). The columns that need steps come last, so a run without steps shows one "no steps" cell across them.
  const host = runs.some((r) => r.commands_host);
  const cols = [
    ...(runs.some((r) => r.busy != null) ? [
    ["busy", "Trainer computing", (v) => pct(v), false], ["wait", "Starved for rollouts", (v) => pct(v), true], ["tok_s", "Generated tok/s", (v) => fmtN(v), false],
    ["step_mean", "Mean step", (v) => fmtS(v), true, 1], ["pause_wait", "Stuck in weight sync", (v) => pct(v, v < 0.1 ? 1 : 0), true, 1], ["pause_max", "Worst weight sync", (v) => fmtS(v), true, 1],
    ["stale_tok", "Tokens dropped stale", (v) => pct(v), true, 1], ["samples_min", "Trained samples/min", (v) => fmtN(v), false, 1], ["trained_tok_min", "Trained tok/min", (v) => fmtN(v), false, 1]] : []),
    ...(runs.some((r) => r.sandboxes != null) ? [["sandboxes", "Sandboxes", fmtI, false], ["rollouts", "Rollouts", fmtI, false], ["commands", host ? "Commands" : "Commands inside", fmtI, false]] : []),
  ];
  const tips = { samples_min: "training rows per minute: a run whose agents fork into many rows counts each row; compare runs on trained tok/min", trained_tok_min: "sampled (trained) tokens per minute, over the same steps as the other step columns", commands: host ? "commands run inside the sandboxes; for a run without the in-box kit (capture level host), the host's exec calls into them, marked “host”" : "" };
  // an index row or a bundle's summary can come from anyone: its numbers are numbers or null
  runs = runs.map((r) => ({ ...r, nostep_why: typeof r.nostep_why === "string" ? r.nostep_why : null, ...Object.fromEntries(["steps", "wall_s", ...cols.map((c) => c[0])].map((k) => [k, numOnly(r[k] ?? null)])) }));
  const nStep = cols.filter((c) => c[4]).length;
  const max = Object.fromEntries(cols.map(([k]) => [k, arrMax(runs.map((r) => r[k] || 0), 1e-9)]));
  const pages = Math.ceil(runs.length / RUNS.per);
  RUNS.page = clamp(RUNS.page, 0, pages - 1);
  const rows = runs.slice(RUNS.page * RUNS.per, (RUNS.page + 1) * RUNS.per);
  $("#runs-count").textContent = `${runs.length} profiled run${runs.length > 1 ? "s" : ""}${pages > 1 ? ` · page ${RUNS.page + 1} of ${pages}` : ""}`;
  $("#runs-pager").hidden = pages < 2;
  $("#runs-prev").onclick = () => { RUNS.page--; renderRuns(runs, cur); };
  $("#runs-next").onclick = () => { RUNS.page++; renderRuns(runs, cur); };
  $("#runs").innerHTML = `<thead><tr><th>Run</th>${cols.map((c) => `<th${tips[c[0]] ? ` title="${esc(tips[c[0]])}"` : ""}>${c[1]}</th>`).join("")}</tr></thead><tbody>` + rows.map((r) => {
    // a run with a trainer and fewer than two steps: one muted cell across the step columns, with why when the bundle knows
    const nostep = r.step_mean == null && r.busy != null;
    return `<tr data-f="${esc(r.file)}" class="${r.file === cur ? "cur" : ""}"><td class="rn"><b>${esc(r.label)}${r.local ? `<span class="tag">${r.kept ? "local" : "local, this session only"}</span><button class="forget" data-n="${esc(r.file.slice(6))}" title="Take this file off the list (and out of the browser's storage)">forget</button>` : ""}${r.tag ? `<span class="tag ${r.tag === "fix" ? "fix" : ""}">${esc(r.tag)}</span>` : ""}</b><span>${esc(r.date)} UTC${r.trl ? ` · trl ${esc(r.trl)}` : ""} · ${r.steps ? `${r.steps} steps in ` : nostep ? "whole run, " : ""}${fmtS(r.wall_s)}</span></td>` +
    cols.map(([k, , f, bad, st]) => st && nostep ? (k === "step_mean" ? `<td colspan="${nStep}" class="nostep">${r.steps ? `${r.steps} step` : "no steps"}${r.nostep_why ? `: ${esc(r.nostep_why)}` : ""}</td>` : "")
      : `<td><div class="mv${bad ? " bad" : ""}"><span>${r[k] == null ? "–" : f(r[k])}</span><i style="width:${r[k] == null ? 0 : Math.max(2, (100 * r[k]) / max[k])}%"></i></div>${k === "pause_wait" && r.sync === "lora_adapter" ? `<div class="sync" title="adapter-only LoRA sync: the whole sync (adapter files, /v1/load_lora_adapter, pause and resume) counts">LoRA adapter</div>` : ""}${k === "commands" && r.commands_host ? `<div class="sync" title="no in-box kit: the host's exec calls into the sandboxes">host exec calls</div>` : ""}</td>`).join("") + `</tr>`;
  }).join("") + `</tbody>`;
  $$("#runs .forget").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); forget(b.dataset.n).catch(fail); }));
  $$("#runs tbody tr").forEach((tr) => (tr.onclick = () => { if (tr.dataset.f !== cur) showRun(tr.dataset.f).catch(fail); }));
}

// ---------------------------------------------------------------- boot
// Runs come from three places: index.json next to the page (agprof view, or a deployed folder), .agprof files dropped
// on the page (kept in the browser's private storage when it allows, so they are still listed after a reload), and
// ?run=<url of a .agprof>. Switching runs never reloads the page.
let ALLRUNS = [], WIRED = false, LOADSEQ = 0, CURRENT = null;
const BUNDLES = new Map();    // file -> opened bundle
const RUNCACHE = new Map();   // file -> run object, prepped on its first showing (prep() adds to it)
const fail = (e) => { $("#loading").hidden = false; $("#loading").textContent = "Failed to load run: " + e.message; console.error(e); };
async function addFiles(files) {
  const good = [...files].filter((f) => f.name.endsWith(".agprof"));
  if (!good.length) return alert("Drop .agprof files (the bundle written by profile() or agprof build).");
  let first = null;
  for (const f of good) {
    const key = "local:" + f.name;
    try {
      const b = await AG.open(AG.fileSource(f));
      let kept = true;
      try { await AG.saveLocal(f); } catch (e) { kept = false; console.info("not kept across reloads:", f.name, e.message); }
      BUNDLES.set(key, b); RUNCACHE.delete(key);
      ALLRUNS = [{ ...b.manifest.summary, file: key, local: true, kept }, ...ALLRUNS.filter((r) => r.file !== key)];
      first ||= key;
    } catch (e) { alert(`${f.name}: ${e.message}`); }
  }
  if (first) await showRun(first).catch(fail);
}
async function forget(name) {
  const key = "local:" + name;
  await AG.forgetLocal(name);
  BUNDLES.delete(key); RUNCACHE.delete(key);
  ALLRUNS = ALLRUNS.filter((r) => r.file !== key);
  if (CURRENT === key || !ALLRUNS.length) { if (ALLRUNS.length) await showRun(ALLRUNS[0].file).catch(fail); else showEmpty(); }
  else renderRuns(ALLRUNS, CURRENT);
}
function showEmpty() {
  CURRENT = null;
  for (const id of ["runscard", "budcard", "stage", "tlcard", "drill", "aboutcard"]) $("#" + id).hidden = true;
  $("#capnote").hidden = true;
  $("#loading").hidden = false;
  $("#loading").innerHTML = "No run yet. Drop a <code>.agprof</code> file anywhere on this page, or use <b>Add .agprof</b> above.";
  try { const u = new URL(location.href); u.searchParams.delete("run"); history.replaceState(null, "", u); } catch (e) {}
}
function wireDrop() {
  const z = $("#dropzone");
  let depth = 0;
  addEventListener("dragenter", (e) => { if (e.dataTransfer?.types?.includes("Files")) { depth++; z.hidden = false; } });
  addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; z.hidden = true; } });
  addEventListener("dragover", (e) => e.preventDefault());
  addEventListener("drop", (e) => { e.preventDefault(); depth = 0; z.hidden = true; if (e.dataTransfer?.files?.length) addFiles(e.dataTransfer.files); });
  $("#addfile").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };
}
async function boot() {
  try { const t = localStorage.getItem("theme"); if (t) document.documentElement.setAttribute("data-theme", t); } catch (e) {}
  const params = new URLSearchParams(location.search);
  wireDrop();
  try { const r = await fetch("index.json"); if (r.ok) ALLRUNS = await r.json(); } catch (e) {}
  const local = [];
  for (const f of await AG.listLocal()) {
    try {
      const b = await AG.open(AG.fileSource(f));
      BUNDLES.set("local:" + f.name, b);
      local.push({ ...b.manifest.summary, file: "local:" + f.name, local: true, kept: true });
    } catch (e) { console.info("dropping an unreadable stored bundle:", f.name, e.message); await AG.forgetLocal(f.name); }
  }
  ALLRUNS = [...local, ...ALLRUNS];
  let file = params.get("run") || local[0]?.file || (ALLRUNS.find((r) => r.step_mean != null) || ALLRUNS[0])?.file;   // the newest training run first
  // ?run= can name any URL, and a bundle is drawn as part of this page: one from another origin is opened only if the
  // reader agrees
  if (file && !file.startsWith("local:") && !ALLRUNS.some((r) => r.file === file)) {
    let origin = null;
    try { origin = new URL(file, location.href).origin; } catch (e) {}
    if (origin !== location.origin && !confirm("This link opens a profile from another site:\n" + file + "\n\nOpen it?")) file = ALLRUNS[0]?.file;
  }
  if (file?.startsWith("local:") && !BUNDLES.has(file)) file = ALLRUNS[0]?.file;   // a local run this browser no longer has
  if (!file) return showEmpty();
  await showRun(file);
}
// Load a run and redraw everything in place.
async function showRun(file) {
  const seq = ++LOADSEQ, runs = ALLRUNS;
  RUNS.page = Math.floor(Math.max(0, runs.findIndex((r) => r.file === file)) / RUNS.per);
  renderRuns(runs, file);
  $("#loading").textContent = "Loading run…"; $("#loading").hidden = false;
  const t0 = performance.now();
  AG.timing.marks.length = 0;
  if (!RUNCACHE.has(file)) {
    if (!BUNDLES.has(file)) BUNDLES.set(file, await AG.open(await AG.urlSource(file)));
    await quickTeams(BUNDLES.get(file), seq);
    RUNCACHE.set(file, await AG.materialize(BUNDLES.get(file)));
  }
  const run = RUNCACHE.get(file);
  if (seq !== LOADSEQ) return;   // another run was clicked meanwhile
  const t1 = performance.now();
  playing = false; playT = null; selNode = null; STATS = null; DRILL.tab = null; DRILL.drawn = null; BUD.zoom = null; MW.clear();
  TL.pin = null; TL.hover = null; TL.drag = null; TOOLS = TOOLS_DEFAULT(); SBV = SBV_DEFAULT(); PG = {};
  if (run.lanes) R = run; else prep(run);
  // the first view's extras before the first paint (a teams run opens on Teams; a capture with no trainer on its
  // sandboxes or tool calls); every other one when a view needs it (waitPane), not before: over a slow link (a
  // forwarded port) a prefetch of every view's data would queue ahead of what is on screen
  await Promise.all([R.has("teams") ? "teams" : R.trainers.length || R.has("sandbox_overview") ? null : "sbx", "toolsum", "sbxsum"].filter((g) => g && pending(g)).map(need));
  if (seq !== LOADSEQ) return;
  R.srvOpen = false;
  R.causeSeg = buildCauseSeg();
  R.hot = {};
  for (const k of Object.keys(R.flames || {})) R.hot[k] = hotFrame(k);
  $("#loading").hidden = true; $("#d-pane").inert = false;
  for (const id of ["budcard", "stage", "tlcard", "aboutcard"]) $("#" + id).hidden = false;
  renderHeader();
  buildMap();
  readout();
  if (!WIRED) { wire(); WIRED = true; }
  const [a, b] = steadyWindow();
  W = [a, b]; VIEW = [a, b];
  $("#winlabel").textContent = `map shows ${fmtS(a)} → ${fmtS(b)} (${fmtS(b - a)})`;
  refresh();
  select(R.has("teams") ? "teams" : R.trainers[0] || "rollout");   // a teams run opens on its Teams section
  // no trainer (an OpenEnv server profiled on its own): the drilldown opens on its sandboxes, else on its tool calls
  if (!R.trainers.length && R.sbx && !R.teams) sbxShow("all", false);
  else if (!R.trainers.length && (R.tl || R.tools_overview)) { DRILL.tab = "tools"; renderDrill(); }
  renderCapture(run.meta.capture_status, run.meta.load_problems);
  CURRENT = file;
  window.__timing = { file, load_ms: Math.round(t1 - t0), render_ms: Math.round(performance.now() - t1), marks: AG.timing.marks.slice() };
  window.AGPROF_SHOWN = (window.AGPROF_SHOWN || 0) + 1;
  if (FIRST !== seq) window.AGPROF_FIRST = (window.AGPROF_FIRST || 0) + 1;
  try { const u = new URL(location.href); u.searchParams.set("run", file); history.replaceState(null, "", u); } catch (e) {}
  window.AGPROF_LOADED = (window.AGPROF_LOADED || 0) + 1;
}
// A teams run: its All teams overview from the teams index alone (a few hundred KB) while the rest of the run is read
// (spans, requests and series: megabytes, seconds over a slow link), then the whole page in its place. The overview is
// inert until then: opening a team, sorting or paging draw through the whole page.
async function quickTeams(b, seq) {
  const ex = b.manifest.extras?.teams;
  if (typeof ex !== "string") return;
  const teams = await ((b.early ||= {}).teams = b.json(ex)).catch(() => null);
  if (!teams || seq !== LOADSEQ) return;
  R = { meta: b.manifest.meta, teams, quick: true, member: (n) => b.json(n) };
  tmNorm();
  for (const id of ["budcard", "stage", "tlcard", "aboutcard"]) $("#" + id).hidden = true;
  $("#loading").textContent = "Loading the rest of this run (map, timeline)…";
  $("#drill").hidden = false;
  for (const id of ["d-pick", "d-tabs", "d-desc"]) $("#" + id).innerHTML = "";
  $("#d-eyebrow").textContent = "drilldown"; $("#d-title").textContent = "Teams";
  tmQuick();
  FIRST = seq; window.AGPROF_FIRST = (window.AGPROF_FIRST || 0) + 1;   // a run's first paint (the page tests wait on it)
}
let FIRST = 0;
function tmQuick() { const p = $("#d-pane"); p.innerHTML = ""; tmAll(p); p.inert = true; }
// what was not captured, and why: an interrupted run, a hook that did not attach, a section that failed to load
function renderCapture(c, problems) {
  const out = [];
  if (c?.complete === false) out.push("This run was interrupted: the capture ends where the data ends.");
  for (const [k, v] of Object.entries(c?.hooks || {})) if (!String(v).startsWith("off")) out.push(`Hook <code>${esc(k)}</code> did not attach (${esc(v)}), so what depends on it is missing.`);
  if (c?.hook_errors) out.push(`${esc(c.hook_errors)} record(s) were lost to errors inside the hooks.`);
  const procs = R.trainers.length || R.vllms.length || R.lanes.rollout;   // no trainer, rollout worker or vLLM (an OpenEnv server profiled on its own): no stacks to miss
  for (const [k, v] of Object.entries(c?.collectors?.flames || {})) if (procs && v && v.ok === false) out.push(`CPU stacks for <code>${esc(k)}</code> not captured: ${esc(String(v.log || "no output from py-spy")).slice(-200)}`);
  for (const [k, v] of Object.entries(c?.build_problems || {})) out.push(`Section <code>${esc(k)}</code> failed to build: ${esc(v)}`);
  for (const p of problems || []) out.push(`Could not load ${esc(p)}`);
  const el = $("#capnote");
  el.hidden = !out.length;
  el.innerHTML = out.map((x) => `<div>${x}</div>`).join("");
}
boot().catch(fail);
