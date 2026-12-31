// ---------------------------------------------------------------- flame graph (icicle)
function stacksToTree(stacks, rootName) {
  const root = { name: rootName, v: 0, ch: new Map() };
  for (const [st, n] of Object.entries(stacks)) {
    root.v += n;
    let cur = root;
    for (const f of st.split(";")) {
      if (!cur.ch.has(f)) cur.ch.set(f, { name: f, v: 0, ch: new Map() });
      cur = cur.ch.get(f); cur.v += n;
    }
  }
  const fin = (n) => { n.ch = [...n.ch.values()].sort((a, b) => b.v - a.v); n.ch.forEach(fin); return n; };
  return fin(root);
}
const BLOCK_RE = /\b(wait|_wait|wait_for|acquire|sleep|select|poll|epoll_wait|recv|recv_into|readinto|recvfrom|join|_wait_for_tstate_lock|futex|pthread_cond_wait|cudaStreamSynchronize|cudaDeviceSynchronize|cudaEventSynchronize|synchronize|item)\b/;
function frameKind(name) {
  const fn = name.split(" (")[0];
  if (BLOCK_RE.test(fn) || /queue\.py.*\bget\b|^get \(.*queues?\.py/.test(name)) return "block";
  if (/torch|cuda|nccl|triton/i.test(name)) return "torch";
  if (/vllm/.test(name)) return "vllm";
  if (/trl\//.test(name) || /trl\b/.test(name)) return "trl";
  if (/asyncio|aiohttp|httpx|uvicorn|zmq|selectors|socket/.test(name)) return "io";
  if (/\.py/.test(name)) return "py";
  return "native";
}
const KIND_COL = { block: "--c-wait", torch: "--c-fwd", vllm: "--c-gen", trl: "--c-opt", io: "--c-score", py: "--c-collate", native: "--c-other" };

const SW = (c) => `<i style="display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px;background:${c}"></i>`;
const KIND_LABEL = { block: "blocking call (wait, lock, sleep, socket read, CUDA sync)", torch: "torch / CUDA", vllm: "vLLM", trl: "TRL", io: "asyncio / HTTP / IPC", py: "other Python", native: "native code" };
class Flame {
  constructor(canvas, root, opts = {}) {
    this.c = canvas; this.root = root; this.zoom = root; this.opts = opts; this.rects = [];
    canvas.onmousemove = (e) => this.hover(e);
    canvas.onmouseleave = hideTip;
    canvas.onclick = (e) => this.click(e);
    this.draw();
  }
  path(n) { const p = []; const walk = (x, acc) => { if (x === n) { p.push(...acc, x); return true; } return x.ch.some((c) => walk(c, [...acc, x])); }; walk(this.root, []); return p; }
  draw() {
    const RH = this.opts.rh || 19;
    const depth = (n) => 1 + arrMax(n.ch.filter((c) => c.v / this.zoom.v > 0.002).map(depth), 0);
    const anc = this.path(this.zoom);
    const rows = Math.min(60, anc.length - 1 + depth(this.zoom));
    const [ctx, w] = setupCanvas(this.c, rows * RH + 2);
    ctx.fillStyle = cssv("--panel"); ctx.fillRect(0, 0, w, rows * RH + 2);
    ctx.font = `${RH > 22 ? 12.5 : 11.5}px ${cssv("--font-mono")}`; ctx.textBaseline = "middle";
    this.rects = [];
    const box = (n, x, y, ww, faded) => {
      const col = this.opts.color ? this.opts.color(n) : cssv("--c-fwd");
      ctx.fillStyle = col; ctx.globalAlpha = faded ? 0.35 : 0.85;
      ctx.fillRect(x + 0.5, y + 0.5, Math.max(0.5, ww - 1), RH - 1); ctx.globalAlpha = 1;
      if (this.opts.hatch && this.opts.hatch(n) && ww > 4) { ctx.save(); ctx.beginPath(); ctx.rect(x, y, ww, RH); ctx.clip(); ctx.strokeStyle = cssv("--panel"); ctx.globalAlpha = 0.5; for (let k = -RH; k < ww; k += 6) { ctx.beginPath(); ctx.moveTo(x + k, y + RH); ctx.lineTo(x + k + RH, y); ctx.stroke(); } ctx.restore(); }
      if (ww > 30) { ctx.fillStyle = cssv("--ink"); const lbl = this.opts.label ? this.opts.label(n) : n.name; const maxc = Math.floor((ww - 6) / 7); ctx.fillText(lbl.length > maxc ? lbl.slice(0, Math.max(0, maxc - 1)) + "…" : lbl, x + 4, y + RH / 2 + 1); }
      this.rects.push({ n, x, y, w: ww, h: RH });
    };
    anc.slice(0, -1).forEach((a, i) => box(a, 0, i * RH, w, true));
    const lay = (n, x, y, ww, d) => {
      if (d >= rows) return;
      box(n, x, y, ww, false);
      let cx = x;
      for (const c of n.ch) { const cw = (ww * c.v) / n.v; if (cw >= 1) lay(c, cx, y + RH, cw, d + 1); cx += cw; }
    };
    lay(this.zoom, 0, (anc.length - 1) * RH, w, anc.length - 1);
    this.opts.onZoom && this.opts.onZoom(anc, this);
  }
  hit(e) { const b = this.c.getBoundingClientRect(); const x = e.clientX - b.left, y = e.clientY - b.top; for (let i = this.rects.length - 1; i >= 0; i--) { const r = this.rects[i]; if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) return r.n; } return null; }
  hover(e) {
    const n = this.hit(e); if (!n) return hideTip();
    const par = this.path(n).slice(-2)[0];
    const fv = this.opts.fmt || ((v) => fmtN(v));
    const col = this.opts.color ? this.opts.color(n) : cssv("--c-fwd"), kind = this.opts.kind ? this.opts.kind(n) : "";
    showTip(e, `${SW(col)}<b>${esc(this.opts.label ? this.opts.label(n) : n.name)}</b>${kind ? `<br><span class="muted">${esc(kind)}</span>` : ""}${this.opts.desc ? "<br>" + this.opts.desc(n) : ""}<br><span class="mono">${fv(n.v)} · ${pct(n.v / this.root.v, 1)} of total${par && par !== n ? " · " + pct(n.v / par.v, 1) + " of parent" : ""}</span>`);
  }
  click(e) { const n = this.hit(e); if (!n) return; this.zoom = n === this.zoom ? (this.path(n).slice(-2)[0] || this.root) : n; this.draw(); }
}
function crumbs(elc, anc, fl) {
  elc.innerHTML = anc.map((a, i) => (i < anc.length - 1 ? `<a data-i="${i}">${esc(trimFrame(a.name))}</a> ›` : `<span>${esc(trimFrame(a.name))}</span>`)).join(" ");
  $$("a", elc).forEach((a) => (a.onclick = () => { fl.zoom = anc[+a.dataset.i]; fl.draw(); }));
}
function trimFrame(n) { return n.length > 60 ? n.slice(0, 57) + "…" : n; }

// wall-time tree for a node over the window
function wallTree(node, S) {
  const mk = (name, v, ch = []) => ({ name, v, ch: ch.filter((c) => c.v > 0) });
  if (node.startsWith("trainer_r")) {
    const b = S.nodes[node].b;
    const sync = mk("weight sync", 0, ["sync_pause", "sync_transfer", "sync_resume", "sync"].map((k) => mk(k, b[k] || 0)));
    sync.v = sync.ch.reduce((a, c) => a + c.v, 0);
    const comp = mk("compute", 0, ["forward", "backward", "optimizer"].map((k) => mk(k, b[k] || 0)));
    comp.v = comp.ch.reduce((a, c) => a + c.v, 0);
    const kids = [mk("wait_data", b.wait_data || 0), mk("collate", b.collate || 0), comp, sync, mk("log", b.log || 0), mk("other", b.other || 0)];
    return mk(`trainer rank ${node.slice(9)}`, S.dur, kids);
  }
  if (node.startsWith("vllm_")) { const b = S.nodes[node].b; return mk(`vLLM ${node.slice(5)}`, S.dur, ["generating", "paused", "idle"].map((k) => mk(k, b[k]))); }
  if (node === "rollout") { const b = S.nodes.rollout.b; return mk("rollout worker", S.dur, [mk("generating", Math.max(0, S.dur - b.backpressure - b.score_block)), mk("backpressure", b.backpressure), mk("score_block", b.score_block)]); }
  if (node === "system") {
    const r = mk("all lanes (lane-seconds)", 0, R.trainers.concat(R.vllms, ["rollout"]).map((n) => wallTree(n, S)));
    r.v = r.ch.reduce((a, c) => a + c.v, 0);
    return r;
  }
  return mk(node, S.dur);
}
function wallColor(n) {
  const k = { "weight sync": "sync", compute: "forward" }[n.name] || n.name;
  if (STAGES[k]) return stageColor(k);
  return cssv("--c-collate");
}

// ---------------------------------------------------------------- drilldown
const DRILL = { tab: null, drawn: null };
function select(id) {
  selNode = id;
  for (const k in MAP.nodes) MAP.nodes[k].g.classList.toggle("sel", k === id);
  DRILL.tab = null;
  renderDrill();
}
function setLayer(l) {
  layer = l;
  $$("#layers button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.l === l)));
  updateMap(STATS); drawLanes();
  if (playT != null) drawReplay(playT);
}
function flameKeys(node) {
  const F = R.flames || {};
  if (node === "rollout") return Object.keys(F).filter((k) => k.startsWith("rollout"));
  if (node.startsWith("trainer_r")) return Object.keys(F).filter((k) => k === node);
  if (node.startsWith("vllm_")) {
    const suf = "_" + node.slice(5);
    return Object.keys(F).filter((k) => (k.startsWith("vllm") && k.endsWith(suf)) || (node === "vllm_0" && k === "vllm_coordinator"));
  }
  if (node.startsWith("envsrv_")) return F[node] ? [node] : [];
  return [];
}
// force: redraw the Sandboxes section even when it already shows this tab (it does not depend on the window, so a pan
// of the timeline leaves it as it is)
function renderDrill(force) {
  if (!selNode || !STATS) return;
  const S = STATS, id = selNode;
  $("#drill").hidden = false;
  const tabs = [];
  const T = (k, label, fn) => tabs.push({ k, label, fn });
  let title, desc;
  if (id === "sync") {
    title = "Weight sync"; desc = "After each optimizer step the trainer pauses every vLLM server, streams the new weights over NCCL, then resumes generation.";
    T("sync", "Per step", paneSync);
    T("res", "NVLink", fine((p) => paneResources(p, "sync")));
  } else if (id.startsWith("trainer_r")) {
    title = `Trainer rank ${id.slice(9)}`; desc = "Each step: wait for a token-budget batch from the rollout queue, pack it into rows, forward + backward, optimizer step, then weight sync.";
    T("wall", "Wall-time flame", (p) => paneWall(p, id));
    T("steps", "Per step", paneSteps);
    if (R.kernels && (id === "trainer_r0")) T("gpu", "GPU kernels", paneKernels);
    for (const k of flameKeys(id)) T("cpu:" + k, "CPU stacks", (p) => paneCpu(p, k));
    T("res", "Resources", fine((p) => paneResources(p, id)));
  } else if (id.startsWith("vllm_")) {
    title = `vLLM server ${id.slice(5)}`; desc = "OpenAI-compatible vLLM server. Takes completion requests from the rollout worker, pauses during weight sync.";
    T("wall", "Wall-time flame", (p) => paneWall(p, id));
    T("load", "Load", fine((p) => paneVllmLoad(p, id)));
    T("req", "Requests", (p) => paneRequests(p, +id.slice(5)));
    for (const k of flameKeys(id)) T("cpu:" + k, `CPU: ${k.replace(/_\d+$/, "").replace("vllm_", "")}`, (p) => paneCpu(p, k));
    T("res", "Resources", fine((p) => paneResources(p, id)));
  } else if (id === "rollout") {
    title = "Rollout worker"; desc = R.trainers.length || R.vllms.length || R.lanes.rollout ? "Spawned child process running an asyncio loop: sends prompts to vLLM, gathers groups, computes rewards and advantages, drops stale samples, pushes to the queue." : `No trainer, rollout worker or vLLM in this capture (an OpenEnv server profiled on its own): its rollouts and model calls are under Tools${R.sbx ? ", its sandboxes under Sandboxes" : ""}.`;
    T("req", "Requests", (p) => paneRequests(p, null));
    if (R.tl || R.tools_overview || pending("tools")) T("tools", "Tools", R.tl || R.tools_overview ? paneTools : waitPane("tools"));
    if (R.loopStalls || pending("stalls")) T("loop", "Event loop stalls", R.loopStalls ? (p) => paneStalls(p, R.loopStalls, "rollout") : waitPane("stalls"));
    if (R.loopStalls && R.flames?.rollout) T("loopflame", "Event loop flame", (p) => paneCpu(p, "rollout", loopThread(R.loopStalls)));
    T("wall", "Wall-time flame", (p) => paneWall(p, id));
    for (const k of flameKeys(id)) T("cpu:" + k, /native/.test(k) ? "CPU stacks (native frames)" : /^rollout_w/.test(k) ? `CPU stacks: session worker ${k.slice(9)}` : /^rollout_child_/.test(k) ? `CPU stacks: child ${k.slice(14)}` : "CPU stacks", (p) => paneCpu(p, k));
    T("res", "Resources", fine((p) => paneResources(p, id)));
  } else if (id === "sandboxes" && (R.sbx || sbxPending())) {
    title = "Sandboxes"; desc = "One sandbox per rollout, started by the OpenEnv server: each rollout's phases (start, agent install, agent run, verifier, stop), the commands the agent ran inside, the processes, and CPU stacks of the Python processes in sampled sandboxes.";
    if (R.sbx) sbxTabsFor(T); else T("all", "All rollouts", waitPane("sbx"));
  } else if (id === "teams" && (R.teams || R.meta.failed_extras?.teams || pending("teams"))) {
    const isSwarm = R.teams?.mode === "swarm";
    title = isSwarm ? "Swarm teams" : "Teams";
    desc = isSwarm
      ? "Orchestrator and subagent workers (pi-subagents): each actor's timeline (model calls, bash, file tools, subagent orchestration, waiting on children), parallel waves and straggler tails, orchestrator vs worker vLLM contention, and tool breakdowns."
      : "Teams of agents on a shared board (the async_grpo_teams example): each agent's time by state (model calls, tokenize, bash, board, podman exec, waiting for teammates), the round barriers and who held them, the board's own costs, CPU per process, thread and box, and the rollout worker's stacks.";
    if (R.teams) tmTabsFor(T);
    else if (pending("teams")) T("all", "All teams", waitPane("teams"));
    else T("all", "All teams", (p) => (p.innerHTML = `<p class="fl">${esc(R.meta.failed_extras.teams)}</p>`));
  } else if (id === "envsrv" && R.srv.length) {
    // several servers: a table of them first, then one server's view with previous / next and back to the table
    const s = R.srv.length === 1 ? R.srv[0] : R.srv[SRVV.cur] || null;
    title = s ? srvName(s) : `OpenEnv servers (${R.srv.length})`;
    desc = "The Harbor/OpenEnv server that runs every sandbox: their start, commands, file copies and stop, and the proxy for the agents' model calls, on one asyncio event loop in one thread. While that loop is blocked, every sandbox call waits.";
    if (!s) T("all", "All OpenEnv servers", paneSrvTable);
    else {
      T("loop", "Event loop stalls", (p) => { p.innerHTML = srvNav(s); const q = document.createElement("div"); p.appendChild(q); paneSrvLoop(q, s); srvNavWire(p); });
      if (R.flames?.[s.key]) T("cpu:" + s.key, "Event loop flame", (p) => { p.innerHTML = srvNav(s); const q = document.createElement("div"); p.appendChild(q); paneCpu(q, s.key); srvNavWire(p); });
    }
  } else if (id === "queue") {
    title = "Rollout queue"; desc = "Multiprocessing queue between the rollout child and trainer rank 0. Depth near zero while the trainer waits means generation is the limit.";
    T("q", "Depth and staleness", fine(paneQueue));
  } else if (id === "system") {
    title = "Whole system"; desc = "Every lane's wall time in the window, side by side. Click a block to zoom in.";
    T("wall", "Wall-time flame", (p) => paneWall(p, "system"));
  }
  $("#d-eyebrow").textContent = `drilldown · window ${fmtS(S.w0)} → ${fmtS(S.w1)}`;
  $("#d-title").textContent = title; $("#d-desc").textContent = desc;
  // component picker: the only way to change component while the system map is collapsed
  const comps = [...R.trainers.map((t) => [t, `Trainer rank ${t.slice(9)}`]), ["rollout", "Rollout worker"], ...(R.sbx || sbxPending() ? [["sandboxes", "Sandboxes"]] : []), ...(R.has("teams") ? [["teams", "Teams"]] : []), ...(R.srv.length ? [["envsrv", R.srv.length > 1 ? `OpenEnv servers (${R.srv.length})` : "OpenEnv server"]] : []), ["queue", "Rollout queue"], ...R.vllms.map((v) => [v, `vLLM ${v.slice(5)}`]), ["sync", "Weight sync"], ...(R.kernels ? [["__gpu", "GPU kernels"]] : []), ["system", "Whole system"]];
  $("#d-pick").innerHTML = comps.map(([k, l]) => `<button data-n="${k}" aria-pressed="${k === "__gpu" ? id === "trainer_r0" && DRILL.tab === "gpu" : k === id && !(k === "trainer_r0" && DRILL.tab === "gpu" && R.kernels)}">${l}</button>`).join("");
  $$("#d-pick button").forEach((b) => (b.onclick = () => { if (b.dataset.n === "envsrv") SRVV.cur = null; if (b.dataset.n !== "__gpu") return select(b.dataset.n); select("trainer_r0"); DRILL.tab = "gpu"; renderDrill(); }));
  if (!DRILL.tab || !tabs.find((t) => t.k === DRILL.tab)) DRILL.tab = tabs[0].k;
  $("#d-tabs").innerHTML = tabs.map((t) => `<button role="tab" data-k="${t.k}" aria-selected="${t.k === DRILL.tab}">${t.label}</button>`).join("");
  $$("#d-tabs button").forEach((b) => (b.onclick = () => { DRILL.tab = b.dataset.k; renderDrill(); }));
  const pane = $("#d-pane"), key = id === "sandboxes" || id === "teams" ? id + ":" + DRILL.tab : null;
  if (key && !force && DRILL.drawn === key && pane.firstChild) return;
  pane.innerHTML = "";
  tabs.find((t) => t.k === DRILL.tab).fn(pane);
  DRILL.drawn = pane.querySelector(".ld") ? null : key;   // a pane waiting for its data is drawn again when it lands
}
// a pane whose data is not read yet: a line saying so, the read, then the pane itself once need(g) resolves
const sbxPending = () => pending("sbx") && R.has("sandboxes");
// a pane of samples or requests: before the full series is read (a run opened on its page overview), a loading line
const fine = (fn) => (R.fine ? fn : waitPane("series"));
const waitPane = (g) => (p) => {
  p.innerHTML = `<p class="small ld">Loading…</p>`;
  const id = selNode, tab = DRILL.tab;
  // then the whole page again: the timeline lanes and the header use the same data
  need(g).then(() => { if (selNode === id && DRILL.tab === tab && p.querySelector(".ld")) { renderHeader(); refresh(); } });
};
function paneWall(p, id) {
  p.innerHTML = `<div class="crumbs"></div><canvas class="flame"></canvas><p class="small">Width = wall time in the window. Red blocks are time spent blocked on another component. Click to zoom, click the top bar to zoom out.</p>`;
  new Flame($("canvas", p), wallTree(id, STATS), { color: wallColor, fmt: fmtS, onZoom: (a, f) => crumbs($(".crumbs", p), a, f), label: (n) => (STAGES[n.name] ? stageLabel(n.name) : n.name), hatch: (n) => STAGES[n.name]?.blocked, kind: (n) => (STAGES[n.name]?.blocked ? "blocked on another component" : (typeof WHAT !== "undefined" && WHAT[n.name]) || "") });
}
// thread: open zoomed on that thread's root (a flame with one root per thread)
function paneCpu(p, key, thread) {
  const F = R.flames[key];
  const tot = Object.values(F.stacks).reduce((a, b) => a + b, 0);
  cpuFlame(p, F.stacks, F.rate_hz, key, thread, `py-spy, ${fmtN(tot)} samples at ${esc(F.rate_hz)} Hz over ${fmtS(F.window[1] - F.window[0])} (t = ${fmtS(F.window[0])} → ${fmtS(F.window[1])}) of <b>${esc(key)}</b>${F.thread ? `, its ${esc(F.thread)} thread only (“${esc(SRV_IDLE)}” is the loop waiting for I/O: ${pct((F.idle_samples || 0) / Math.max(1, F.total_samples || tot))} of the samples)` : ""}.`);
}
// the CPU stacks flame every component uses: folded stacks {"frame;frame": samples} at `rate` Hz, a heading, the
// kind legend, zoom by click, and the top self time (of the thread zoomed on, when `thread` names one)
function cpuFlame(p, stacks, rate, rootName, thread, head) {
  const tot = Object.values(stacks).reduce((a, b) => a + b, 0), root = stacksToTree(stacks, rootName);
  const z = thread && root.ch.find((c) => c.name.endsWith(": " + thread));
  p.innerHTML = `<div class="small">${head} Hatched red frames are blocking calls (waits, locks, sleeps, socket reads, CUDA syncs).</div>
  <div class="crumbs"></div><canvas class="flame"></canvas>
  <div class="legend" style="border:0;padding:0">${Object.entries(KIND_COL).map(([k, c]) => `<span><i style="background:var(${c})"></i>${{ block: "blocking", torch: "torch / CUDA", vllm: "vLLM", trl: "TRL", io: "asyncio / HTTP / IPC", py: "other Python", native: "native" }[k]}</span>`).join("")}</div>
  <h4 style="margin:8px 0 0;font-size:14px">Top self time</h4><div class="selftop"></div>`;
  const fl = new Flame($("canvas", p), root, { color: (n) => cssv(KIND_COL[frameKind(n.name)]), hatch: (n) => frameKind(n.name) === "block", kind: (n) => KIND_LABEL[frameKind(n.name)], fmt: (v) => `${fmtN(v)} samples (${fmtS(v / rate)})`, onZoom: (a, f) => crumbs($(".crumbs", p), a, f) });
  if (z) { fl.zoom = z; fl.draw(); }
  // self time table (of that thread only when zoomed on one)
  const self = new Map();
  for (const [st, n] of Object.entries(stacks)) if (!z || st.startsWith(z.name + ";")) { const f = st.split(";").pop(); self.set(f, (self.get(f) || 0) + n); }
  const top = [...self.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12);
  $(".selftop", p).innerHTML = `<table><tr><th>frame</th><th>kind</th><th class="n">share</th></tr>${top.map(([f, n]) => `<tr><td class="mono" style="font-size:12px;word-break:break-all">${esc(f)}</td><td>${frameKind(f)}</td><td class="n">${pct(n / (z ? z.v : tot), 1)}</td></tr>`).join("")}</table>`;
}
function paneKernels(p) {
  const K = R.kernels;
  // communication kernels run on their own stream: `comm` says how much of their time nothing else ran on the GPU
  const CM = K.comm && K.comm.wall_ms > 0 ? K.comm : null, fa = CM ? CM.alone_ms / CM.wall_ms : 0;
  const KV = { ...K.by_category };
  if (CM && KV.nccl) { KV["nccl alone"] = KV.nccl * fa; KV["nccl overlapped"] = KV.nccl * (1 - fa); delete KV.nccl; }
  const cats = Object.entries(KV).sort((a, b) => b[1] - a[1]);
  const tot = cats.reduce((a, c) => a + c[1], 0);
  const CC = { gemm: "--c-fwd", attention: "--c-bwd", nccl: "--c-xfer", "nccl alone": "--heat3", nccl_alone: "--heat3", "nccl overlapped": "--c-xfer", elementwise: "--c-score", optimizer: "--c-opt", memcpy: "--c-gen", other: "--c-collate", idle: "--c-idle" };
  // overlapped communication is hatched: it is on the GPU, and mostly not on the step's critical path
  const BG = (k) => (k === "nccl overlapped" ? `repeating-linear-gradient(135deg, var(--c-xfer) 0 2px, color-mix(in srgb, var(--c-xfer) 28%, transparent) 2px 6px)` : `var(${CC[k] || "--c-other"})`);
  p.innerHTML = `<div class="small">torch.profiler on rank 0, steps ${K.steps?.join("–")} (t = ${fmtS(K.window[0])} → ${fmtS(K.window[1])}). Idle = GPU stream had nothing running.</div>
  <div class="why" style="border:0;padding:0"><div class="w sev0"><div class="bars" style="height:22px">${cats.map(([k, v]) => `<span data-kc="${k}" style="width:${(100 * v) / tot}%;background:${BG(k)}"></span>`).join("")}</div><div class="bl">${cats.map(([k, v]) => `<span data-kc="${k}"><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${BG(k)};margin-right:4px"></i>${k} ${pct(v / tot)} (${fmtS(v / 1000)})</span>`).join("")}</div></div></div>
  ${CM ? `<div class="kcomm"><b>Communication (NCCL):</b> ${fmtS(CM.wall_ms / 1000)} on the GPU in this window. <span class="kc-a">${fmtS(CM.alone_ms / 1000)} alone</span> (nothing else was running, so the step waits for it) and <span class="kc-o">${fmtS(CM.overlapped_ms / 1000)} overlapped with compute</span> (removing it would save little). ${pct(fa)} of it is alone.</div>` : ""}
  <canvas class="ktl" style="width:100%;height:34px;display:block"></canvas>
  ${K.stacks && Object.keys(K.stacks).length ? `<div class="klay"></div><h4 style="margin:10px 0 0;font-size:14px">GPU time flame: phase → module → kernel</h4><div class="small">Click a block to zoom in.</div><div class="crumbs"></div><canvas class="flame"></canvas>` : ""}
  <h4 style="margin:6px 0 0;font-size:14px">Top kernels</h4><div class="ktop"></div>`;
  const KCDESC = { idle: "No kernel was running on the GPU: the trainer was waiting for data, on the CPU, or between launches.", elementwise: "Element-wise tensor ops: adds, multiplies, casts, activations, layer norm pieces, copies between dtypes.", gemm: "Matrix multiplies: the linear layers (projections and MLP).", nccl: "NCCL collectives between trainer ranks: FSDP all-gather of parameters, reduce-scatter of gradients, broadcasts.", attention: "The attention kernel itself (flash attention forward and backward).", memcpy: "Copies between host and GPU memory.", optimizer: "Optimizer update kernels.", other: "Kernels that match none of the categories above." };
  KCDESC["nccl alone"] = "NCCL kernels running while no other kernel ran on this GPU. The step is waiting for the communication: this is roughly what removing it would give back.";
  KCDESC["nccl overlapped"] = "NCCL kernels running at the same time as compute kernels, on another stream. They show up as GPU time but mostly do not make the step longer.";
  $$("[data-kc]", p).forEach((e) => { const k = e.dataset.kc, v = KV[k]; e.onmousemove = (ev) => showTip(ev, `${SW(cssv(CC[k] || "--c-other"))}<b>${esc(k)}</b><br>${fmtS(v / 1000)} · ${pct(v / tot)} of the profiled window<br><span class="muted">${KCDESC[k] || ""}</span>`); e.onmouseleave = hideTip; });
  if (K.timeline?.length) {
    const c = $(".ktl", p); const [ctx, w, h] = setupCanvas(c, 34);
    const a = K.window[0], b = K.window[1];
    ctx.fillStyle = cssv("--c-idle"); ctx.fillRect(0, 4, w, 20);
    for (const [t0, t1, cat] of K.timeline) { if (cat === "nccl_alone") continue; ctx.fillStyle = cssv(CC[cat] || "--c-other"); ctx.fillRect(((t0 - a) / (b - a)) * w, 4, Math.max(0.5, ((t1 - t0) / (b - a)) * w), 20); }
    // communication alone on the GPU: thousands of sub-millisecond pieces. A pixel is marked only when they cover most of
    // the time it stands for, so the strip shows where the step really waits and not a smear.
    const cover = new Float32Array(Math.ceil(w) + 1), pxS = (b - a) / w;
    for (const [t0, t1, cat] of K.timeline) { if (cat !== "nccl_alone") continue; let x0 = (t0 - a) / pxS, x1 = (t1 - a) / pxS; for (let x = Math.max(0, Math.floor(x0)); x <= Math.min(cover.length - 1, Math.floor(x1)); x++) cover[x] += Math.min(x1, x + 1) - Math.max(x0, x); }
    ctx.fillStyle = cssv(CC.nccl_alone);
    for (let x = 0; x < cover.length; x++) if (cover[x] > 0.5) ctx.fillRect(x, 4, 1, 20);
    ctx.fillStyle = cssv("--muted"); ctx.font = `10.5px ${cssv("--font-mono")}`; ctx.fillText("GPU stream activity, rank 0 (gaps = idle)", 2, 33);
    c.onmousemove = (e) => { const bb = c.getBoundingClientRect(); const t = a + ((e.clientX - bb.left) / bb.width) * (b - a); const hit = K.timeline.find((x) => x[2] === "nccl_alone" && x[0] <= t && x[1] >= t) || K.timeline.find((x) => x[0] <= t && x[1] >= t); showTip(e, `<span class="mono">${fmtS(t)}</span><br>${SW(cssv(hit ? CC[hit[2]] || "--c-other" : "--c-idle"))}<b>${hit ? esc(hit[2] === "nccl_alone" ? "nccl, alone on the GPU" : hit[2]) : "idle"}</b>${hit ? ` <span class="mono">${fmtS(hit[1] - hit[0])}</span>` : "<br>no kernel running on the GPU"}`); };
    c.onmouseleave = hideTip;
  }
  if (K.stacks && Object.keys(K.stacks).length) {
    kernelTables($(".klay", p), K);
    new Flame($(".flame", p), stacksToTree(K.stacks, "GPU time"), { rh: 28, color: (n) => cssv(CC[kcat(n.name)] || "--c-fwd"), kind: (n) => "GPU kernel category: " + kcat(n.name), fmt: (v) => fmtS(v / 1000), onZoom: (a, f) => crumbs($(".crumbs", p), a, f) });
  }
  const mx = arrMax(K.top.map((k) => k.cuda_ms));
  $(".ktop", p).innerHTML = `<table><tr><th>kernel</th><th>category</th><th class="n">calls</th><th class="n">GPU time</th><th style="width:22%"></th></tr>${K.top.slice(0, 20).map((k) => `<tr><td class="mono" style="font-size:12px;word-break:break-all">${esc(k.name.slice(0, 110))}${CM?.kernels?.[k.name] ? `<div class="kc-n">alone on the GPU <b>${fmtS(CM.kernels[k.name].alone_ms / 1000)}</b> of ${fmtS(CM.kernels[k.name].wall_ms / 1000)} · the rest overlaps compute</div>` : ""}</td><td>${k.category}</td><td class="n">${fmtN(k.calls)}</td><td class="n">${fmtS(k.cuda_ms / 1000)}</td><td><div class="kbar" style="width:${(100 * k.cuda_ms) / mx}%;background:var(${CC[k.category] || "--c-other"})"></div></td></tr>`).join("")}</table>`;
}
// GPU time per layer and per module, from the profiler's module stacks ("phase;model;layers.3;mlp;down_proj;kernel" -> ms)
const KPH = [["forward", "forward", "--c-fwd"], ["recompute", "backward: recompute (gradient checkpointing reruns the forward)", "--c-collate"], ["backward", "backward: gradients", "--c-bwd"]];
const KM = { metric: "total", layer: null };
function kernelTables(box, K) {
  const layers = new Map(), mods = new Map(), outside = new Map(), perLayer = new Map();
  const zero = () => ({ forward: 0, recompute: 0, backward: 0, other: 0 });
  const add = (m, k, ph, v) => { if (!m.has(k)) m.set(k, zero()); m.get(k)[ph] += v; };
  let total = 0;
  for (const [key, ms] of Object.entries(K.stacks)) {
    const parts = key.split(";"); total += ms;
    const ph = parts[0] === "backward" ? (parts[1] === "recompute" ? "recompute" : "backward") : parts[0] === "forward" ? "forward" : "other";
    const li = parts.findIndex((x) => /^layers\.\d+$/.test(x));
    if (li < 0) { add(outside, parts.slice(0, -1).filter((x) => x !== "model").join(" · ") || parts[0], ph, ms); continue; }
    const L = +parts[li].slice(7);
    add(layers, L, ph, ms);
    const path = parts.slice(li + 1, -1);
    add(mods, path.join(".") || (ph === "backward" ? "(whole layer: backward kernels carry no module)" : "(layer itself)"), ph, ms);
    if (!perLayer.has(L)) perLayer.set(L, { mods: new Map(), kern: new Map() });
    const P = perLayer.get(L);
    add(P.mods, path.join(".") || (ph === "backward" ? "gradients (whole layer)" : "(layer itself)"), ph, ms);
    const kk = parts[parts.length - 1] + "\u0001" + ph; P.kern.set(kk, (P.kern.get(kk) || 0) + ms);
  }
  const sum = (o) => o.forward + o.recompute + o.backward + o.other;
  const val = (o) => (KM.metric === "total" ? sum(o) : o[KM.metric]);
  const nStep = K.steps?.length || 2;
  const tipOf = (name, o) => `<b>${esc(name)}</b><br>` + KPH.map(([k, l, c]) => `${SW(cssv(c))}${l.split(":")[0] === "backward" ? l.replace("backward: ", "") : l}: <b>${o[k] ? fmtS(o[k] / 1000) : "–"}</b>`).join("<br>") + (o.other ? `<br>${SW(cssv("--c-other"))}other: <b>${fmtS(o.other / 1000)}</b>` : "") + `<br><span class="muted">total ${fmtS(sum(o) / 1000)} · ${pct(sum(o) / total, 1)} of GPU kernel time · ${fmtS(sum(o) / 1000 / nStep)} per step</span>`;
  const TIPS = [];
  const tip = (name, o) => { TIPS.push(tipOf(name, o)); return `data-kt="${TIPS.length - 1}"`; };
  const bar = (o, mx) => `<div class="kstack" style="width:${(100 * sum(o)) / mx}%">${KPH.map(([k, , c]) => o[k] ? `<span style="flex:${o[k]};background:var(${c})"></span>` : "").join("")}${o.other ? `<span style="flex:${o.other};background:var(--c-other)"></span>` : ""}</div>`;
  const cell = (v, c) => `<td class="n">${v ? `<i class="kdot" style="background:var(${c})"></i>${fmtS(v / 1000)}` : "–"}</td>`;
  const table = (title, note, rows, first, click) => {
    const mx = arrMax(rows.map(([, o]) => sum(o)), 1e-9), [shown, pgBar] = pgRows("km-" + first, rows);
    return `<h4 style="margin:14px 0 0;font-size:14px">${title}</h4><div class="small">${note}</div><table class="klt"><tr><th>${first}</th><th class="n">forward</th><th class="n">recompute</th><th class="n">gradients</th><th class="n">total</th><th class="n">share</th><th style="width:34%"></th></tr>` +
      shown.map(([k, o, id]) => `<tr ${tip(String(k), o)} ${click && id != null ? `data-layer="${id}" class="clk${KM.layer === id ? " on" : ""}"` : ""}><td class="mono">${esc(String(k))}</td>${cell(o.forward, "--c-fwd")}${cell(o.recompute, "--c-collate")}${cell(o.backward, "--c-bwd")}<td class="n"><b>${fmtS(sum(o) / 1000)}</b></td><td class="n">${pct(sum(o) / total, 1)}</td><td>${bar(o, mx)}</td></tr>`).join("") + `</table>${pgBar}`;
  };
  const legend = `<div class="bl" style="margin-top:6px;display:flex;gap:16px;flex-wrap:wrap">${KPH.map(([, l, c]) => `<span><i style="display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;background:var(${c})"></i>${l}</span>`).join("")}</div>`;
  const lrows = [...layers.entries()].sort((a, b) => a[0] - b[0]).map(([k, o]) => ["layer " + k, o, k]);
  const lsum = lrows.reduce((a, [, o]) => a + sum(o), 0);
  const mrows = [...mods.entries()].sort((a, b) => sum(b[1]) - sum(a[1]));
  const orows = [...outside.entries()].sort((a, b) => sum(b[1]) - sum(a[1])).filter(([, o]) => sum(o) / total >= 0.001);

  // model map: one block per part of the model, in execution order, coloured by GPU time
  const heat = (f) => `color-mix(in srgb, var(--heat3) ${Math.round(8 + 80 * clamp(f, 0, 1))}%, var(--panel))`;
  const pre = orows.filter(([k]) => /^forward$|embed/.test(k)), post = orows.filter(([k]) => !/^forward$|embed/.test(k));
  const blocks = [...pre.map(([k, o]) => [k === "forward" ? "embed + glue" : k, o, null]), ...lrows.map(([k, o, id]) => [String(id), o, id]), ...post.map(([k, o]) => [k.replace(/^(forward|backward) · /, ""), o, null])];
  const bmx = arrMax(blocks.map(([, o]) => val(o)), 1e-9);
  const metrics = [["total", "Total"], ["forward", "Forward"], ["recompute", "Recompute"], ["backward", "Gradients"]];
  let h = `<h4 style="margin:12px 0 0;font-size:14px">Model map: GPU kernel time per block</h4><div class="small">${fmtS(total / 1000)} of kernel time over ${nStep} profiled steps on rank 0; ${pct(lsum / total)} is inside the ${lrows.length} transformer layers. Darker = more time. Click a layer to open it.</div>
    <div class="seg" id="km-metric" style="margin:8px 0 6px">${metrics.map(([k, l]) => `<button data-m="${k}" aria-pressed="${KM.metric === k}">${l}</button>`).join("")}</div>
    <div class="kmap">${blocks.map(([k, o, id]) => `<div class="kb${id != null ? " lay" : " wide"}${KM.layer === id && id != null ? " on" : ""}" ${id != null ? `data-layer="${id}"` : ""} ${tip(id != null ? "layer " + id : k, o)} style="background:${heat(val(o) / bmx)}"><b>${esc(k)}</b><span>${val(o) >= 1 ? fmtS(val(o) / 1000) : "–"}</span></div>`).join("")}</div>
    <div class="small" style="margin-top:4px">Memory per block is not in this capture: torch.profiler ran without memory profiling.</div><div id="km-detail"></div>`;
  h += legend
    + table("By module, summed over layers", "Forward and recompute kernels are attributed to the submodule that launched them. Gradient kernels are attributed to the layer only.", mrows, "module")
    + table("Per layer", "One row per transformer layer. Hover a row for the split; click it to open the layer.", lrows, "layer", true)
    + (orows.length ? table("Outside the layers", "Embedding, final norm, head and loss, NCCL collectives, optimizer and weight sync.", orows, "where") : "");
  box.innerHTML = h;

  const detail = () => {
    const L = KM.layer, D = $("#km-detail", box);
    if (L == null || !perLayer.has(L)) { D.innerHTML = ""; return; }
    const P = perLayer.get(L), lo = layers.get(L);
    // submodule tree of this layer: direct children as boxes, their children inside
    const tree = new Map();
    for (const [path, o] of P.mods) { const [top, ...rest] = path.split("."); if (!tree.has(top)) tree.set(top, { self: zero(), ch: new Map() }); const T = tree.get(top); if (rest.length) T.ch.set(rest.join("."), o); else T.self = o; }
    const tot = (T) => { const o = { ...T.self }; for (const c of T.ch.values()) for (const k in o) o[k] += c[k]; return o; };
    const tops = [...tree.entries()].map(([k, T]) => [k, T, tot(T)]);
    const mx = arrMax(tops.flatMap(([, T, o]) => [sum(o), ...[...T.ch.values()].map(sum)]), 1e-9);
    const kr = [...P.kern.entries()].map(([k, ms]) => { const [name, ph] = k.split("\u0001"); return [name, ph, ms]; }).sort((a, b) => b[2] - a[2]).slice(0, 12);
    const phc = { forward: "--c-fwd", recompute: "--c-collate", backward: "--c-bwd", other: "--c-other" };
    D.innerHTML = `<div class="kdetail"><div style="display:flex;align-items:baseline;gap:10px;flex-wrap:wrap"><h4 style="margin:0;font-size:15px">Layer ${L}</h4><span class="mono small">${fmtS(sum(lo) / 1000)} · ${pct(sum(lo) / total, 1)} of GPU kernel time · forward ${fmtS(lo.forward / 1000)} · recompute ${fmtS(lo.recompute / 1000)} · gradients ${fmtS(lo.backward / 1000)}</span><span class="seg" style="margin-left:auto"><button id="km-prev">‹ layer ${L - 1}</button><button id="km-next">layer ${L + 1} ›</button><button id="km-close">Close</button></span></div>
      <div class="small">Blocks are this layer's submodules, sized equally and coloured by time. Hover for the split.</div>
      <div class="kmods">${tops.map(([k, T, o]) => `<div class="km" ${tip(`layer ${L} · ${k}`, o)} style="background:${heat(sum(o) / mx)}"><b>${esc(k)}</b><span>${fmtS(sum(o) / 1000)}</span>${T.ch.size ? `<div class="kmc">${[...T.ch.entries()].sort((a, b) => sum(b[1]) - sum(a[1])).map(([ck, co]) => `<div ${tip(`layer ${L} · ${k}.${ck}`, co)} style="background:${heat(sum(co) / mx)}"><b>${esc(ck)}</b><span>${fmtS(sum(co) / 1000)}</span></div>`).join("")}</div>` : ""}</div>`).join("")}</div>
      <h4 style="margin:10px 0 0;font-size:13px">Top kernels in layer ${L}</h4><table class="klt"><tr><th>kernel</th><th>phase</th><th>category</th><th class="n">GPU time</th><th style="width:24%"></th></tr>${kr.map(([n, ph, ms]) => `<tr><td class="mono" style="font-size:12px;word-break:break-all">${esc(n.slice(0, 100))}</td><td><i class="kdot" style="background:var(${phc[ph]})"></i>${ph === "backward" ? "gradients" : ph}</td><td>${kcat(n)}</td><td class="n">${fmtS(ms / 1000)}</td><td><div class="kbar" style="width:${(100 * ms) / kr[0][2]}%;background:var(${phc[ph]})"></div></td></tr>`).join("")}</table></div>`;
    const go = (n) => { if (perLayer.has(n)) { KM.layer = n; kernelTables(box, K); } };
    $("#km-prev", D).onclick = () => go(L - 1); $("#km-next", D).onclick = () => go(L + 1);
    $("#km-close", D).onclick = () => { KM.layer = null; kernelTables(box, K); };
    wireTips(D);
  };
  const wireTips = (root) => $$("[data-kt]", root).forEach((e) => { e.onmousemove = (ev) => showTip(ev, TIPS[+e.dataset.kt]); e.onmouseleave = hideTip; });
  detail();
  wireTips(box);
  $$("#km-metric button", box).forEach((b) => (b.onclick = () => { KM.metric = b.dataset.m; kernelTables(box, K); }));
  $$("[data-layer]", box).forEach((e) => (e.onclick = () => { const n = +e.dataset.layer; KM.layer = KM.layer === n ? null : n; kernelTables(box, K); if (KM.layer != null) $("#km-detail", box).scrollIntoView({ block: "nearest", behavior: "smooth" }); }));
}
function kcat(name) { const n = name.toLowerCase(); return /nccl/.test(n) ? "nccl" : /attn|attention|flash/.test(n) ? "attention" : /gemm|matmul|linear|cutlass|nvjet|mm\b/.test(n) ? "gemm" : /elementwise|silu_|catarray/.test(n) ? "elementwise" : /adam|optim/.test(n) ? "optimizer" : /memcpy|copy/.test(n) ? "memcpy" : "other"; }

function lineChart(c, series, w0, w1, opts = {}) {
  const [ctx, w, h] = setupCanvas(c, opts.h || 90);
  ctx.fillStyle = cssv("--bg"); ctx.fillRect(0, 0, w, h);
  const [i0, i1] = idxRange(w0, w1);
  let mx = opts.max || 0;
  if (!opts.max) for (const s of series) for (let k = i0; k < Math.min(i1, s.arr.length); k++) mx = Math.max(mx, s.arr[k] || 0);
  mx = mx || 1;
  const X = (t) => ((t - w0) / (w1 - w0)) * w, Y = (v) => h - 12 - (v / mx) * (h - 18);
  if (opts.shade) for (const [a, b, col] of opts.shade) { ctx.fillStyle = col; ctx.globalAlpha = 0.25; ctx.fillRect(X(a), 0, Math.max(1, X(b) - X(a)), h - 12); ctx.globalAlpha = 1; }
  for (const s of series) {
    ctx.strokeStyle = s.c; ctx.lineWidth = 1.3; ctx.beginPath();
    const step = Math.max(1, Math.floor((i1 - i0) / w));
    for (let k = i0; k < Math.min(i1, s.arr.length); k += step) { const x = X(R.st[k]), y = Y(s.arr[k] || 0); k === i0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
    ctx.stroke();
  }
  ctx.fillStyle = cssv("--muted"); ctx.font = `10px ${cssv("--font-mono")}`;
  ctx.fillText(fmtN(mx) + (opts.unit || ""), 2, 10); ctx.fillText(fmtS(w0), 2, h - 2); const e = fmtS(w1); ctx.fillText(e, w - ctx.measureText(e).width - 2, h - 2);
  c.onmousemove = (ev) => {
    const bb = c.getBoundingClientRect(), t = w0 + ((ev.clientX - bb.left) / bb.width) * (w1 - w0), k = idxAt(t);
    const sh = (opts.shade || []).find((s) => s[0] <= t && s[1] >= t);
    showTip(ev, `<span class="mono">${fmtS(t)}</span>` + series.map((s, i) => `<br>${SW(s.c)}${esc(s.name || opts.title || "series " + (i + 1))}: <b>${s.arr[k] == null ? "no sample" : fmtN(s.arr[k]) + (opts.unit || "")}</b>`).join("") + (sh ? `<br>${SW(sh[2])}<span class="muted">${esc(opts.shadeLabel || "vLLM paused for weight sync")}</span>` : ""));
  };
  c.onmouseleave = hideTip;
}
function pausedShade(lanes, w0, w1) {
  const out = [];
  for (const l of lanes) for (const s of R.lanes[l] || []) if ((s.name === "paused" || s.name === "sync") && s.t1 >= w0 && s.t0 <= w1) out.push([s.t0, s.t1, stageColor("paused")]);
  return out;
}
function miniGrid(p, items) {
  p.insertAdjacentHTML("beforeend", `<div class="grid2">${items.map((it, i) => `<div class="mini"><h5>${esc(it.title)}<span>${esc(it.sub || "")}</span></h5><canvas data-i="${i}"></canvas></div>`).join("")}</div>`);
  items.forEach((it, i) => lineChart($(`canvas[data-i="${i}"]`, p), it.series, W[0], W[1], { title: it.title.replace(/<[^>]+>/g, ""), ...it.opts }));
}
function paneResources(p, id) {
  const [w0, w1] = W;
  const items = [];
  const shade = pausedShade(R.vllms, w0, w1);
  if (id === "sync") {
    for (const g of Object.keys(R.series.gpu || {})) items.push({ title: `${gpuName(g)} NVLink`, sub: `tx/rx GB/s · ${R.gpuMeta[g]?.role}`, series: [{ name: "NVLink sent", arr: R.series.gpu[g].nvlink_tx_gbs || [], c: cssv("--c-xfer") }, { name: "NVLink received", arr: R.series.gpu[g].nvlink_rx_gbs || [], c: cssv("--c-fwd") }], opts: { unit: " GB/s", shade } });
  } else {
    for (const g of R.gpuOf[id] || []) {
      const G = R.series.gpu[g]; if (!G) continue;
      items.push({ title: `${gpuName(g)} utilization`, sub: `mean ${fmtN(agg(G.util, w0, w1))}%`, series: [{ arr: G.util, c: cssv("--c-fwd") }], opts: { max: 100, unit: "%", shade } });
      items.push({ title: `${gpuName(g)} memory`, sub: `peak ${fmtN(agg(G.mem_gb, w0, w1, "max"))} / ${fmtN(R.gpuMeta[g]?.mem_total_gb)} GB`, series: [{ arr: G.mem_gb, c: cssv("--c-bwd") }], opts: { max: R.gpuMeta[g]?.mem_total_gb, unit: " GB" } });
      items.push({ title: `${gpuName(g)} power`, sub: `mean ${fmtN(agg(G.power_w, w0, w1))} W`, series: [{ arr: G.power_w, c: cssv("--c-gen") }], opts: { unit: " W", shade } });
      items.push({ title: `${gpuName(g)} NVLink / PCIe`, sub: "tx, rx GB/s", series: [{ name: "NVLink sent", arr: G.nvlink_tx_gbs || [], c: cssv("--c-xfer") }, { name: "NVLink received", arr: G.nvlink_rx_gbs || [], c: cssv("--c-fwd") }, { name: "PCIe sent", arr: G.pcie_tx_gbs || [], c: cssv("--c-collate") }], opts: { unit: " GB/s", shade } });
    }
    const ros = id === "rollout" ? procsFor(id) : [];
    if (ros.length > 1) {
      // the rollout worker and its session worker processes (capture/workers.py), summed, in cores
      const tot = R.st.map((_, k) => ros.some((p) => R.series.proc[p].cpu_pct[k] != null) ? ros.reduce((a, p) => a + (R.series.proc[p].cpu_pct[k] || 0), 0) / 100 : null);
      items.push({ title: `Rollout side CPU, ${ros.length} processes`, sub: `mean ${fmtN(agg(tot, w0, w1))} · peak ${fmtN(agg(tot, w0, w1, "max"))} cores · ${ros.map((p) => `${p} ${fmtN(agg(R.series.proc[p].cpu_pct, w0, w1) / 100)}`).join(", ")}`, series: [{ arr: tot, c: cssv("--c-opt") }], opts: { unit: " cores", shade } });
    }
    for (const pr of procsFor(id)) {
      const P = R.series.proc[pr];
      items.push({ title: `${pr} CPU`, sub: `mean ${fmtN(agg(P.cpu_pct, w0, w1))}% · peak ${fmtN(agg(P.cpu_pct, w0, w1, "max"))}%`, series: [{ arr: P.cpu_pct, c: cssv("--c-opt") }], opts: { unit: "%", shade } });
      items.push({ title: `${pr} RSS`, sub: `peak ${fmtN(agg(P.rss_gb, w0, w1, "max"))} GB`, series: [{ arr: P.rss_gb, c: cssv("--c-bwd") }], opts: { unit: " GB" } });
    }
    if (id === "rollout" && R.series.host?.net_lo_rx_mbs) items.push({ title: "Loopback traffic", sub: "host-wide MB/s", series: [{ arr: R.series.host.net_lo_rx_mbs, c: cssv("--c-gen") }], opts: { unit: " MB/s", shade } });
  }
  p.innerHTML = `<p class="small">Gold shading: vLLM paused for weight sync.</p>`;
  miniGrid(p, items);
}
function paneVllmLoad(p, id) {
  const v = R.series.vllm?.[id.slice(5)] || {};
  const shade = pausedShade([id], W[0], W[1]);
  p.innerHTML = `<p class="small">From the server's Prometheus <code>/metrics</code>. Gold shading: paused for weight sync.</p>`;
  miniGrid(p, [
    { title: "Running / waiting requests", sub: `mean ${fmtN(agg(v.running, ...W))} / ${fmtN(agg(v.waiting, ...W))}`, series: [{ name: "running requests", arr: v.running || [], c: cssv("--c-gen") }, { name: "waiting requests", arr: v.waiting || [], c: cssv("--c-wait") }], opts: { shade } },
    { title: "Generation throughput", sub: `mean ${fmtN(agg(v.gen_tps, ...W))} tok/s`, series: [{ arr: v.gen_tps || [], c: cssv("--c-gen") }], opts: { unit: " tok/s", shade } },
    { title: "Prompt throughput", sub: `mean ${fmtN(agg(v.prompt_tps, ...W))} tok/s`, series: [{ arr: v.prompt_tps || [], c: cssv("--c-collate") }], opts: { unit: " tok/s", shade } },
    { title: "KV cache usage", sub: `peak ${pct(agg(v.kv_usage, ...W, "max"))}`, series: [{ arr: v.kv_usage || [], c: cssv("--c-bwd") }], opts: { max: 1, shade } },
    { title: "Preemptions (cumulative)", sub: "", series: [{ arr: v.preemptions || [], c: cssv("--c-wait") }], opts: {} },
  ]);
}
// a section left empty by a hook that did not attach: one line saying which, and why
const hookMissing = (k) => { const v = R.meta.capture_status?.hooks?.[k]; return v && !String(v).startsWith("off") ? ` (hook <code>${esc(k)}</code> did not attach: ${esc(v)})` : ""; };
function paneRequests(p, server) {
  if (!R.nReq) {
    const n = R.sbx?.ros?.reduce((a, r) => a + r.nModel, 0) || 0;
    p.innerHTML = `<p class="small">No vLLM request was recorded by the rollout worker${hookMissing("loop.requests")}.${n ? ` The agents made <b>${fmtI(n)}</b> model calls straight to vLLM, recorded per rollout: they are in the drilldown's Sandboxes section, and vLLM's own load is in the Load tab.` : ""}</p>${n ? `<button class="sbx-go">Open Sandboxes</button>` : ""}`;
    const b = $(".sbx-go", p); if (b) b.onclick = () => sbxShow("all");
    return;
  }
  let v = null;
  if (!R.fineReq) {   // the page's window: the bundle's sample of its requests (build/page_overview.py), else the requests
    const e = R.coarse?.reqv;
    if (!e || preAt(W[0], W[1]) !== 0) return waitPane("reqs")(p);
    if (!R.reqv?.v) {
      p.innerHTML = `<p class="small ld">Loading…</p>`;
      const id = selNode, tab = DRILL.tab;
      (R.reqv ||= { p: R.member(e).then((x) => (R.reqv.v = x)) }).p.then(() => { if (selNode === id && DRILL.tab === tab && p.querySelector(".ld")) paneRequests(p, server); });
      return;
    }
    v = R.reqv.v[server ?? "all"] || { n: 0, mx: 1, my: 1, a: W[0], sc: { t0: [], done: [], prompt: [], comp: [], fate: [] }, g: { t0: [], done: [], prompt: [], comp: [], fate: [], i: [] } };
  }
  const rs = reqStats(W[0], W[1], server);
  p.innerHTML = `<p class="small">${fmtN(rs.n)} requests finished in the window${server != null ? " on this server" : ""}. Latency = dispatch → last token. p50 ${fmtS(rs.p50)}, p90 ${fmtS(rs.p90)}, p99 ${fmtS(rs.p99)}.</p>
  <div class="legend" style="border:0;padding:0">${FATES.map((f, i) => `<span><i style="background:var(${f.c})"></i>${f.k} ${fmtN(rs.fate[i] || 0)}</span>`).join("")}</div>
  <div class="grid2"><div class="mini"><h5>Latency vs completion length<span>each dot is one request</span></h5><canvas class="sc" style="height:260px"></canvas></div>
  <div class="mini"><h5>Requests over time<span>dispatch → done, sorted by dispatch</span></h5><canvas class="gantt" style="height:260px"></canvas></div></div>`;
  // rows as R.reqs holds them: [t0, t_first, t_done, server, prompt, completion, version, fate]
  const rows = (c) => c.t0.map((_, i) => [c.t0[i], null, c.done[i], server, c.prompt[i], c.comp[i], null, c.fate[i]]);
  const reqs = v ? null : R.reqs.filter((r) => (r[2] ?? R.T) >= W[0] && (r[2] ?? R.T) <= W[1] && (server == null || r[3] === server) && r[2] != null);
  { // scatter
    const c = $(".sc", p); const [ctx, w, h] = setupCanvas(c, 260);
    ctx.fillStyle = cssv("--bg"); ctx.fillRect(0, 0, w, h);
    let mx = v ? v.mx : 1, my = v ? v.my : 1; if (!v) for (const r of reqs) { mx = Math.max(mx, r[5]); my = Math.max(my, r[2] - r[0]); }
    const X = (v) => 34 + (v / mx) * (w - 40), Y = (v) => h - 16 - (v / my) * (h - 24);
    const cols = FATES.map((f) => cssv(f.c));
    const sample = v ? rows(v.sc) : reqs.length > 20000 ? reqs.filter((_, i) => i % Math.ceil(reqs.length / 20000) === 0) : reqs;
    ctx.globalAlpha = 0.45;
    for (const r of sample) { ctx.fillStyle = cols[r[7]] || cols[3]; ctx.fillRect(X(r[5]) - 1.2, Y(r[2] - r[0]) - 1.2, 2.4, 2.4); }
    ctx.globalAlpha = 1; ctx.fillStyle = cssv("--muted"); ctx.font = `10px ${cssv("--font-mono")}`;
    ctx.fillText(fmtS(my), 2, 12); ctx.fillText("0", 2, h - 16); ctx.fillText(fmtN(mx) + " tokens", w - 70, h - 3);
    c.onmousemove = (e) => {
      const bb = c.getBoundingClientRect(), px = e.clientX - bb.left, py = e.clientY - bb.top;
      let best = null, bd = 64;
      for (const r of sample) { const dx = X(r[5]) - px, dy = Y(r[2] - r[0]) - py, q = dx * dx + dy * dy; if (q < bd) { bd = q; best = r; } }
      if (!best) return hideTip();
      showTip(e, reqTip(best, cols));
    };
    c.onmouseleave = hideTip;
  }
  { // gantt
    const c = $(".gantt", p); const [ctx, w, h] = setupCanvas(c, 260);
    ctx.fillStyle = cssv("--bg"); ctx.fillRect(0, 0, w, h);
    // the sample: every k-th request in dispatch order, each on its own row of all of them
    const rr = v ? rows(v.g) : reqs.slice().sort((a, b) => a[0] - b[0]), at = v ? v.g.i : null;
    const a = v ? v.a : arrMin(rr.slice(0, 1).map((r) => r[0]), W[0]), b = W[1];
    const X = (t) => ((t - a) / (b - a)) * w;
    const cols = FATES.map((f) => cssv(f.c));
    const n = v ? v.n : rr.length, rh = (h - 4) / Math.max(1, n);
    for (const [x0, x1] of pausedShade(R.vllms, a, b)) { ctx.fillStyle = stageColor("paused"); ctx.globalAlpha = 0.2; ctx.fillRect(X(x0), 0, X(x1) - X(x0), h); }
    ctx.globalAlpha = 0.7;
    rr.forEach((r, i) => { ctx.fillStyle = cols[r[7]] || cols[3]; ctx.fillRect(X(r[0]), 2 + (at ? at[i] : i) * rh, Math.max(0.5, X(r[2]) - X(r[0])), Math.max(0.5, at ? rh * (at[1] || 1) : rh)); });
    ctx.globalAlpha = 1;
    c.onmousemove = (e) => { const bb = c.getBoundingClientRect(), y = Math.floor((e.clientY - bb.top - 2) / rh), r = rr[at ? Math.floor(y / (at[1] || 1)) : y]; if (!r) return hideTip(); showTip(e, reqTip(r, cols)); };
    c.onmouseleave = hideTip;
  }
}
function reqTip(r, cols) {
  const f = FATES[r[7]] || FATES[3];
  return `${SW(cols[r[7]] || cols[3])}<b>${esc(f.k)}</b><br>${fmtN(r[5])} completion tokens in ${fmtS(r[2] - r[0])}<br><span class="mono">started ${fmtS(r[0])} · done ${fmtS(r[2])}${r[4] != null ? ` · prompt ${fmtN(r[4])} tokens` : ""}</span>`;
}
function paneSteps(p) {
  if (!R.steps.length) { p.innerHTML = `<p class="small">No optimizer step in this run, so there is nothing to show per step${noStepWhy() ? `: ${esc(noStepWhy())}` : ""}. Where the trainer's time went is in the time budget above and the Wall-time flame.</p>`; return; }
  const steps = STATS.steps;
  const keys = ["wait_data_s", "collate_s", "forward_s", "backward_s", "optimizer_s", "sync_s"];
  const names = ["wait_data", "collate", "forward", "backward", "optimizer", "sync"];
  p.innerHTML = `<p class="small">Each bar is one optimizer step on rank 0, split by stage. Hover for numbers, click a bar to select that step as the window.</p><canvas class="stp" style="width:100%;height:240px;display:block;cursor:pointer"></canvas>
  <div class="grid2"><div class="mini"><h5>Reward<span>mean per step</span></h5><canvas class="rw"></canvas></div><div class="mini"><h5>Staleness<span>mean / max per step</span></h5><canvas class="sl"></canvas></div></div>`;
  const c = $(".stp", p); const [ctx, w, h] = setupCanvas(c, 240);
  ctx.fillStyle = cssv("--bg"); ctx.fillRect(0, 0, w, h);
  const tot = (s) => s.t1 - s.t0;
  const mx = arrMax(steps.map(tot), 1e-6);
  const bw = (w - 40) / Math.max(1, steps.length);
  const bars = [];
  steps.forEach((s, i) => {
    let y = h - 16; const x = 36 + i * bw;
    keys.forEach((k, j) => { const v = s[k] || 0; const hh = (v / mx) * (h - 24); ctx.fillStyle = stageColor(names[j]); ctx.fillRect(x, y - hh, Math.max(1, bw - 1), hh); y -= hh; });
    const rest = Math.max(0, tot(s) - keys.reduce((a, k) => a + (s[k] || 0), 0));
    const hh = (rest / mx) * (h - 24); ctx.fillStyle = stageColor("other"); ctx.fillRect(x, y - hh, Math.max(1, bw - 1), hh);
    bars.push({ x, w: bw, s });
  });
  ctx.fillStyle = cssv("--muted"); ctx.font = `10px ${cssv("--font-mono")}`; ctx.fillText(fmtS(mx), 2, 10); ctx.fillText("0", 2, h - 16);
  if (steps.length) { ctx.fillText("step " + steps[0].step, 36, h - 3); const e = "step " + steps[steps.length - 1].step; ctx.fillText(e, w - ctx.measureText(e).width - 2, h - 3); }
  const hitb = (e) => { const b = c.getBoundingClientRect(); const x = e.clientX - b.left; return bars.find((r) => x >= r.x && x < r.x + r.w); };
  c.onmousemove = (e) => { const r = hitb(e); if (!r) return hideTip(); const s = r.s; showTip(e, `<b>step ${s.step}</b> · ${fmtS(tot(s))}<br>${keys.map((k, j) => `${SW(stageColor(names[j]))}${stageLabel(names[j])}: <b>${fmtS(s[k])}</b>`).join("<br>")}<br><span class="mono">${fmtN(s.tokens)} tokens · staleness ${fmtN(s.staleness_mean)} · reward ${s.reward_mean?.toFixed(3)}</span>`); };
  c.onmouseleave = hideTip;
  c.onclick = (e) => { const r = hitb(e); if (r) setWindow(r.s.t0, r.s.t1); };
  const series1 = (c2, ks, cols) => {
    const [cx, ww, hh] = setupCanvas(c2, 90); cx.fillStyle = cssv("--bg"); cx.fillRect(0, 0, ww, hh);
    let lo = Infinity, hi = -Infinity; for (const s of steps) for (const k of ks) if (s[k] != null) { lo = Math.min(lo, s[k]); hi = Math.max(hi, s[k]); }
    if (!isFinite(lo)) return; if (hi === lo) hi = lo + 1;
    ks.forEach((k, j) => { cx.strokeStyle = cols[j]; cx.beginPath(); steps.forEach((s, i) => { const x = (i / Math.max(1, steps.length - 1)) * (ww - 4) + 2, y = hh - 12 - ((s[k] - lo) / (hi - lo)) * (hh - 20); i ? cx.lineTo(x, y) : cx.moveTo(x, y); }); cx.stroke(); });
    cx.fillStyle = cssv("--muted"); cx.font = `10px ${cssv("--font-mono")}`; cx.fillText(hi.toFixed(2), 2, 10); cx.fillText(lo.toFixed(2), 2, hh - 2);
  };
  series1($(".rw", p), ["reward_mean"], [cssv("--c-score")]);
  series1($(".sl", p), ["staleness_mean", "staleness_max"], [cssv("--c-wait"), cssv("--c-collate")]);
}
function paneSync(p) {
  const ln = R.trainers[0];
  const syncs = (R.lanes[ln] || []).filter((s) => s.name === "sync" && s.t1 >= W[0] && s.t0 <= W[1]);
  const subs = (R.lanes[ln] || []).filter((s) => s.name.startsWith("sync_"));
  p.innerHTML = `<p class="small">${syncs.length} syncs in the window, mean ${fmtS(syncs.reduce((a, s) => a + s.t1 - s.t0, 0) / Math.max(1, syncs.length))}. Bars split each sync into pause, NCCL transfer and resume.</p><canvas class="sy" style="width:100%;height:200px;display:block"></canvas>`;
  const c = $(".sy", p); const [ctx, w, h] = setupCanvas(c, 200);
  ctx.fillStyle = cssv("--bg"); ctx.fillRect(0, 0, w, h);
  const mx = arrMax(syncs.map((s) => s.t1 - s.t0), 1e-6);
  const bw = (w - 40) / Math.max(1, syncs.length);
  const bars = [];
  syncs.forEach((s, i) => {
    const x = 36 + i * bw; let y = h - 14;
    const parts = subs.filter((u) => u.t0 >= s.t0 - 1e-3 && u.t1 <= s.t1 + 1e-3);
    const list = parts.length ? parts : [{ name: "sync", t0: s.t0, t1: s.t1 }];
    for (const u of list) { const hh = ((u.t1 - u.t0) / mx) * (h - 22); ctx.fillStyle = stageColor(u.name); ctx.fillRect(x, y - hh, Math.max(1, bw - 1), hh); y -= hh; }
    bars.push({ x, w: bw, s, list });
  });
  ctx.fillStyle = cssv("--muted"); ctx.font = `10px ${cssv("--font-mono")}`; ctx.fillText(fmtS(mx), 2, 10);
  c.onmousemove = (e) => { const b = c.getBoundingClientRect(); const x = e.clientX - b.left; const r = bars.find((r) => x >= r.x && x < r.x + r.w); if (!r) return hideTip(); showTip(e, `<b>sync after step ${r.s.step ?? "?"}</b> · ${fmtS(r.s.t1 - r.s.t0)}<br>${r.list.map((u) => `${SW(stageColor(u.name))}${esc(stageLabel(u.name))}: <b>${fmtS(u.t1 - u.t0)}</b>`).join("<br>")}${r.s.attrs ? "<br><span class='mono'>" + esc(JSON.stringify(r.s.attrs)) + "</span>" : ""}`); };
  c.onmouseleave = hideTip;
  paneResourcesInto(p);
}
function paneResourcesInto(p) { const d = document.createElement("div"); p.appendChild(d); paneResources(d, "sync"); }
function paneQueue(p) {
  if (!R.series.queue?.depth?.some((v) => v != null)) {
    p.innerHTML = `<p class="small">No queue samples in this capture${hookMissing("loop.gauges")}.${R.roRun ? " Below: rollouts running and model calls in flight, counted from the rollouts' own records." : ""}</p>`;
    if (R.roRun) { const q = document.createElement("div"); p.appendChild(q); miniGrid(q, [{ title: "Rollouts running", sub: `peak ${fmtI(arrMax(R.roRun))}`, series: [{ arr: R.roRun, c: cssv("--c-gen") }], opts: {} }, ...(R.mcRun ? [{ title: "Model calls in flight", sub: `mean ${fmtN(agg(R.mcRun, ...W))}`, series: [{ arr: R.mcRun, c: cssv("--k-model") }], opts: {} }] : [])]); }
    return;
  }
  p.innerHTML = "";
  miniGrid(p, [
    { title: "Queue depth", sub: `mean ${fmtN(agg(R.series.queue?.depth, ...W))}, empty ${pct(STATS.nodes.queue.empty)}`, series: [{ arr: R.series.queue?.depth || [], c: cssv("--c-score") }], opts: { shadeLabel: "trainer rank 0 waiting for data", shade: R.trainers.length ? (R.lanes[R.trainers[0]] || []).filter((s) => s.name === "wait_data" && s.t1 >= W[0] && s.t0 <= W[1]).map((s) => [s.t0, s.t1, stageColor("wait_data")]) : [] } },
    { title: "Requests in flight", sub: "rollout worker → vLLM", series: [{ arr: R.series.queue?.in_flight || [], c: cssv("--c-gen") }], opts: {} },
  ]);
  p.insertAdjacentHTML("afterbegin", `<p class="small">Red shading on the depth chart: trainer rank 0 waiting for data.</p>`);
}

// ---------------------------------------------------------------- tooltip
function showTip(e, html) {
  tip.innerHTML = html; tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 14;
  tip.style.left = Math.max(4, x) + "px"; tip.style.top = Math.max(4, y) + "px";
}
function hideTip() { tip.hidden = true; }

