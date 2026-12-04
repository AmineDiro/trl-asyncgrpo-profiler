// ---------------------------------------------------------------- system map
// Nodes are HTML cards positioned over an SVG edge layer; both use the same 1200 x 520 coordinate space.
const MAP = { nodes: {}, edges: {}, geo: {}, sel: null };
const VB = [1200, 520];
const LAYERS = {
  time: "Where each component's wall time went in the window.",
  blocking: "Who waits on whom. Red arrows run from the waiter to what it waits on; the numbers follow the causal chain.",
  waste: "What became of the generated tokens: trained on, dropped as stale, or dropped for equal rewards. Edge width = share of tokens.",
  cpu: "CPU per process (1 core = 100%) with the hottest frame from py-spy.",
  gpu: "GPU utilization and power. The trainer bar is GPU time by kernel category from torch.profiler.",
  mem: "GPU memory, KV cache and host memory per process.",
  net: "Bytes on the wire: NVLink during the weight transfer, loopback HTTP between the processes.",
};
const KCOL = { gemm: "--c-fwd", attention: "--c-bwd", elementwise: "--c-score", nccl: "--c-xfer", optimizer: "--c-opt", memcpy: "--c-gen", other: "--c-other", idle: "--c-idle" };
const NUM = ["①", "②", "③", "④", "⑤"];

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
// hottest self frame of a py-spy profile
function hotFrame(key) {
  const F = R.flames?.[key];
  if (!F) return null;
  const self = {}; let tot = 0;
  for (const [st, n] of Object.entries(F.stacks)) { const leaf = st.slice(st.lastIndexOf(";") + 1); self[leaf] = (self[leaf] || 0) + n; tot += n; }
  const top = Object.entries(self).filter((e) => !/^thread|^process/.test(e[0])).sort((a, b) => b[1] - a[1])[0];
  return top ? { name: top[0].replace(/\s*\(.*$/, ""), share: top[1] / tot } : null;
}

function buildMap() {
  const wrap = $("#map");
  wrap.innerHTML = "";
  const svg = el("svg", { id: "map-svg", viewBox: `0 0 ${VB[0]} ${VB[1]}` }, wrap);
  const defs = el("defs", {}, svg);
  for (const [id, c] of [["arr", "--muted"], ["arr-red", "--heat3"], ["arr-sync", "--c-pause"]]) {
    const m = el("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 11, markerHeight: 11, markerUnits: "userSpaceOnUse", orient: "auto-start-reverse" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 z", style: `fill:var(${c})` }, m);
  }
  const nV = R.vllms.length, nT = R.trainers.length;
  const col = (n, i, x, w) => { const top = 128, bot = 432, gap = 12, hh = Math.min(210, (bot - top - gap * (n - 1)) / n), y0 = top + (bot - top - n * hh - gap * (n - 1)) / 2; return { x, y: y0 + i * (hh + gap), w, h: hh }; };
  const geo = (MAP.geo = {});
  R.vllms.forEach((v, i) => (geo[v] = col(nV, i, 16, 216)));
  R.trainers.forEach((t, i) => (geo[t] = col(nT, i, 966, 218)));
  geo.api = { x: 302, y: 175, w: 172, h: 210 };
  geo.rollout = { x: 544, y: 175, w: 182, h: 210 };
  geo.queue = { x: 796, y: 205, w: 100, h: 150 };
  geo.drop = { x: 750, y: 422, w: 192, h: 80 };
  geo.prompts = { x: 580, y: 444, w: 110, h: 38 };
  const cy = (g) => g.y + g.h / 2;

  const gE = el("g", {}, svg), gB = el("g", {}, svg);
  MAP.gB = gB; MAP.edges = {};
  const edge = (id, d, lx, ly, o = {}) => {
    const g = el("g", { class: "edge " + (o.cls || "") }, gE);
    const p = el("path", { d, class: "base", "marker-end": `url(#${o.m || "arr"})` }, g);
    el("path", { d, class: "flow" }, g);
    const t = el("text", { x: lx, y: ly, "text-anchor": o.anchor || "middle" }, g);
    MAP.edges[id] = { g, p, t };
    if (o.click) { g.style.cursor = "pointer"; g.addEventListener("click", o.click); }
  };
  const a = geo.api, r = geo.rollout, q = geo.queue, dr = geo.drop, yc = cy(r);
  edge("pr", `M${geo.prompts.x + 55},${geo.prompts.y} L${geo.prompts.x + 55},${r.y + r.h + 4}`, 0, 0);
  edge("req", `M${r.x},${yc - 12} L${a.x + a.w + 4},${yc - 12}`, (r.x + a.x + a.w) / 2, yc - 22);
  edge("ret", `M${a.x + a.w},${yc + 12} L${r.x - 4},${yc + 12}`, (r.x + a.x + a.w) / 2, yc + 32);
  R.vllms.forEach((v) => {
    const g = geo[v], y1 = cy(g), y0 = clamp(y1, a.y + 30, a.y + a.h - 30), x1 = g.x + g.w;
    edge("in_" + v, `M${a.x},${y0 - 12} C${a.x - 26},${y0 - 12} ${x1 + 26},${y1 - 12} ${x1 + 4},${y1 - 12}`, (a.x + x1) / 2, Math.min(y0, y1) - 22);
    edge("out_" + v, `M${x1},${y1 + 12} C${x1 + 26},${y1 + 12} ${a.x - 26},${y0 + 12} ${a.x - 4},${y0 + 12}`, (a.x + x1) / 2, Math.max(y0, y1) + 32);
  });
  edge("rq", `M${r.x + r.w},${yc} L${q.x - 4},${yc}`, (r.x + r.w + q.x) / 2, yc - 10);
  R.trainers.forEach((t, i) => {
    const g = geo[t], x0 = q.x + q.w;
    edge("q_" + t, `M${x0},${yc - 10} C${x0 + 22},${yc - 10} ${g.x - 22},${cy(g) - 10} ${g.x - 4},${cy(g) - 10}`, (x0 + g.x) / 2, Math.min(yc, cy(g)) - 20);
  });
  edge("qd", `M${q.x + q.w / 2},${q.y + q.h} L${q.x + q.w / 2},${dr.y - 4}`, q.x + q.w / 2 + 10, (q.y + q.h + dr.y) / 2 + 4, { anchor: "start" });
  edge("rd", `M${r.x + r.w - 26},${r.y + r.h} C${r.x + r.w - 26},${dr.y + 40} ${dr.x - 30},${dr.y + 40} ${dr.x - 4},${dr.y + 40}`, r.x + r.w - 36, dr.y + 76, { anchor: "end" });
  const t0 = geo[R.trainers[0]], v0 = geo[R.vllms[0]];
  if (t0 && v0) {
    edge("ctl", `M${t0.x + 56},${t0.y} C${t0.x + 56},${62} ${a.x + a.w / 2},${62} ${a.x + a.w / 2},${a.y - 4}`, (t0.x + a.x + a.w / 2) / 2 + 30, 88, { cls: "ctl", m: "arr-sync", click: () => select("sync") });
    edge("nccl", `M${t0.x + t0.w / 2 + 40},${t0.y} C${t0.x + t0.w / 2 + 40},${-4} ${v0.x + v0.w / 2},${-4} ${v0.x + v0.w / 2},${v0.y - 4}`, 600, 24, { cls: "nccl", m: "arr-sync", click: () => select("sync") });
  }

  MAP.nodes = {};
  const mk = (id, title, sub, cls = "") => {
    const g = geo[id];
    const d = document.createElement("div");
    d.className = "node " + cls; d.tabIndex = 0; d.setAttribute("role", "button"); d.dataset.id = id;
    d.style.cssText = `left:${(g.x / VB[0]) * 100}%;top:${(g.y / VB[1]) * 100}%;width:${(g.w / VB[0]) * 100}%;height:${(g.h / VB[1]) * 100}%`;
    d.innerHTML = `<span class="badge"></span><div class="nh"><b>${esc(title)}</b><span>${esc(sub || "")}</span></div><div class="now"></div><div class="big"></div><div class="cap"></div><div class="nbar"></div><div class="meters"></div>`;
    wrap.appendChild(d);
    const pick = () => {
      if (id === "prompts") return;
      select(id === "api" ? R.vllms[0] : id === "drop" ? "queue" : id);
      if (id === "api") { const k = Object.keys(R.flames || {}).find((k) => k.startsWith("vllm_api")); if (k) { DRILL.tab = "cpu:" + k; renderDrill(); } }
      for (const k in MAP.nodes) MAP.nodes[k].g.classList.toggle("sel", k === id);
    };
    d.addEventListener("click", pick);
    d.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    MAP.nodes[id] = { g: d, geo: g, big: $(".big", d), cap: $(".cap", d), bar: $(".nbar", d), meters: $(".meters", d), now: $(".now", d), badge: $(".badge", d) };
  };
  const dev = (node) => { const g = R.gpuOf[node]?.[0]; return g == null ? "" : `GPU ${g}${R.gpuMeta[g]?.host != null ? " · h" + R.gpuMeta[g].host : ""} · ${(R.gpuMeta[g]?.name || "").replace(/^NVIDIA\s+/, "").replace(/\s+SXM.*$/, "")}`; };
  R.vllms.forEach((v) => mk(v, nV > 1 ? `vLLM engine ${v.slice(5)}` : "vLLM engine", dev(v)));
  if (nV > 2) R.vllms.forEach((v) => MAP.nodes[v].g.classList.add("dense"));  // short cards: headline and bar only
  mk("api", "vLLM API servers", "HTTP · CPU");
  mk("rollout", "Rollout worker", "subprocess");
  mk("queue", "Queue", "", "tank");
  R.trainers.forEach((t) => mk(t, `Trainer rank ${t.slice(9)}`, dev(t)));
  mk("drop", "Thrown away", "", "sink");
  mk("prompts", "Prompts", "", "chipnode");
  MAP.depthMax = arrMax((R.series.queue?.depth || []).map((x) => x || 0), 1);
}

function card(id, o) {
  const n = MAP.nodes[id];
  if (!n) return;
  n.big.textContent = o.big ?? "";
  n.big.classList.toggle("long", (o.big || "").length > 10);
  n.cap.innerHTML = o.cap ?? "";
  const m = o.meter != null && isFinite(o.meter) ? clamp(o.meter, 0, 1) : null;
  n.bar.innerHTML = o.parts
    ? o.parts.filter((p) => p[0] > 0.002).map((p) => `<i style="flex:${p[0]};background:${p[1]}" title="${esc(p[2])} ${pct(p[0])}"></i>`).join("")
    : m != null ? `<i style="flex:${m};background:${cssv("--c-opt")}"></i><i style="flex:${1 - m}"></i>` : "";
  n.bar.style.display = o.parts || m != null ? "flex" : "none";
  n.meters.innerHTML = (o.meters || []).map((x) => `<div><span>${x[0]}</span><b><i style="width:${clamp(x[1] || 0, 0, 1) * 100}%"></i></b><span>${x[2]}</span></div>`).join("");
  const h = clamp(o.heat || 0, 0, 1);
  n.g.style.background = h > 0.02 ? `color-mix(in srgb, var(--heat3) ${Math.round(8 + h * 42)}%, var(--panel))` : "";
  n.g.classList.toggle("hot", h > 0.3);
  n.badge.textContent = o.badge || "";
  if (o.fill != null) n.g.style.setProperty("--fill", clamp(o.fill, 0, 1) * 100 + "%");
}
function setEdge(id, o = {}) {
  const e = MAP.edges[id];
  if (!e) return;
  e.t.textContent = o.label || "";
  e.p.style.strokeWidth = o.w ?? 1.6;
  e.g.classList.toggle("red", !!o.red);
  e.g.classList.toggle("off", !!o.off);
  e.p.setAttribute("marker-end", `url(#${o.red ? "arr-red" : e.g.classList.contains("ctl") || e.g.classList.contains("nccl") ? "arr-sync" : "arr"})`);
  // dashes march faster when more flows
  e.g.style.setProperty("--dur", o.rate ? clamp(1.6 / o.rate, 0.25, 6) + "s" : "0s");
}

function updateMap(S) {
  if (!S || !MAP.nodes.queue || $("#stage").classList.contains("nomap")) return;   // setMap(true) draws it when it opens
  const L = layer, w0 = S.w0, w1 = S.w1, dur = S.dur;
  $("#layer-desc").textContent = LAYERS[L];
  $("#map").dataset.layer = L;
  const t0n = R.trainers[0];
  const pw = t0n ? (S.nodes[t0n].b.sync_pause || 0) / dur : 0;
  const pauses = t0n ? R.lanes[t0n].filter((s) => s.name === "sync_pause" && s.t1 >= w0 && s.t0 <= w1) : [];
  const pMean = pauses.length ? pauses.reduce((a, s) => a + s.t1 - s.t0, 0) / pauses.length : null;
  const pMax = pauses.reduce((a, s) => Math.max(a, s.t1 - s.t0), 0);
  const xfers = t0n ? R.lanes[t0n].filter((s) => s.name === "sync_transfer" && s.t1 >= w0 && s.t0 <= w1) : [];
  const xMean = xfers.length ? xfers.reduce((a, s) => a + s.t1 - s.t0, 0) / xfers.length : null;
  const apiP = R.procIds.filter((p) => /^vllm_api_/.test(p));
  const cpuOf = (p) => agg(R.series.proc[p]?.cpu_pct, w0, w1), rssOf = (p) => agg(R.series.proc[p]?.rss_gb, w0, w1, "max");
  const apiCpu = apiP.map(cpuOf), apiMean = apiCpu.some((x) => x != null) ? apiCpu.reduce((a, x) => a + (x || 0), 0) / apiCpu.length : null;
  const hot = (k) => (R.hot?.[k] ? `hot frame: <b>${esc(R.hot[k].name)}</b> ${pct(R.hot[k].share)}` : "no py-spy profile");
  const cores = (x) => (x == null ? "no data" : (x / 100).toFixed(2) + " cores");
  const nd = (x, s) => (x == null ? "no data" : s);
  const stSum = (k) => S.steps.reduce((a, s) => a + (s[k] || 0), 0);
  const trained = stSum("samples"), staleDrop = stSum("dropped_stale"), pulled = trained + staleDrop || 1;
  const rs = S.req, tok = rs.tok || 1;
  const fateParts = FATES.map((f, i) => [(rs.fateTok[i] || 0) / tok, cssv(f.c), f.k]);
  const Nr = S.nodes.rollout, Nq = S.nodes.queue;
  const apiSat = pw > 0.05 || (apiMean != null && apiMean >= 85);

  // ---- trainers
  for (const t of R.trainers) {
    const N = S.nodes[t], b = N.b, g = R.gpuOf[t]?.[0], gm = R.gpuMeta[g], ps = (b.sync_pause || 0) / dur;
    const stages = TRAINER_ORDER.concat(["other"]).map((k) => [k, (b[k] || 0) / dur]);
    let o;
    if (L === "time") o = { big: `${pct(N.busy)} computing`, cap: `starved for rollouts ${pct(N.wait)} · stuck in /pause ${pct(ps)}<br>mean step ${fmtS(S.stepMean)} · ${fmtN((trained / dur) * 60)} samples/min`, parts: stages.map(([k, f]) => [f, stageColor(k), stageLabel(k)]) };
    else if (L === "blocking") o = { big: `${pct(N.wait + ps)} blocked`, cap: `${pct(N.wait)} starved for rollouts<br>${pct(ps)} waiting on /pause`, parts: stages.map(([k, f]) => [f, STAGES[k]?.blocked ? stageColor(k) : cssv("--soft"), stageLabel(k)]), heat: N.wait + ps };
    else if (L === "waste") o = { big: `${fmtN(trained)} trained`, cap: `samples used in ${S.steps.length} steps<br>${fmtN(staleDrop)} more pulled, then dropped as stale`, parts: [[trained / pulled, cssv("--c-fwd"), "trained"], [staleDrop / pulled, cssv("--c-wait"), "dropped stale"]], heat: (staleDrop / pulled) * 0.5 };
    else if (L === "cpu") { const c = cpuOf(t); o = { big: cores(c), cap: `${hot(t)}<br>RSS ${fmtN(rssOf(t))} GB`, meter: c == null ? null : c / 100 }; }
    else if (L === "gpu") {
      const u = gpuAgg(t, "util", w0, w1), K = t === t0n && R.kernels?.by_category;
      const kt = K ? Object.values(K).reduce((a, x) => a + x, 0) : 0;
      o = { big: nd(u, `${fmtN(u)}% utilized`), cap: `${nd(u, fmtN(gpuAgg(t, "power_w", w0, w1)) + " W")}${K ? `<br>bar: kernel time in steps ${R.kernels.steps?.join("–")}` : ""}`, heat: u == null ? 0 : (1 - u / 100) * 0.7,
        parts: K ? Object.entries(K).sort((x, y) => y[1] - x[1]).map(([k, v]) => [v / kt, cssv(KCOL[k] || "--c-other"), k]) : null, meter: K || u == null ? null : u / 100 };
    } else if (L === "mem") { const m = gpuAgg(t, "mem_gb", w0, w1, "max"); o = { big: nd(m, `${fmtN(m)} GB`), cap: `peak of ${fmtN(gm?.mem_total_gb)} GB GPU memory<br>host RSS ${fmtN(rssOf(t))} GB`, meter: m == null ? null : m / (gm?.mem_total_gb || 1) }; }
    else { const tx = gpuAgg(t, "nvlink_tx_gbs", w0, w1, "max"); o = { big: nd(tx, `${fmtN(tx)} GB/s`), cap: `peak NVLink out (weight transfer)<br>PCIe ${fmtN(gpuAgg(t, "pcie_tx_gbs", w0, w1, "max"))} GB/s` }; }
    card(t, o);
  }
  // ---- vLLM engines
  R.vllms.forEach((v) => {
    const N = S.nodes[v], i = v.slice(5), ep = "vllm_engine_" + i, g = R.gpuOf[v]?.[0], gm = R.gpuMeta[g], r1 = N.req, tk = r1.tok || 1;
    let o;
    if (L === "time") o = { big: `${pct(N.gen)} generating`, cap: `${fmtN(r1.tok / dur)} tok/s returned${N.running != null ? ` · ${fmtN(N.running)} running` : ""}<br>paused for sync ${pct(N.paused, 1)}`, parts: [[N.gen, stageColor("generating"), "generating"], [N.paused, stageColor("paused"), "paused"], [N.idle, stageColor("idle"), "idle"]] };
    else if (L === "blocking") o = { big: `${pct(N.paused + N.idle, 1)} stalled`, cap: pw > 0.05 ? `keeps generating on old weights<br>while /pause is queued` : `paused ${pct(N.paused, 1)} · no requests ${pct(N.idle)}`, parts: [[N.gen, cssv("--soft"), "generating"], [N.paused, stageColor("paused"), "paused"], [N.idle, stageColor("idle"), "idle"]], heat: (N.paused + N.idle) * 0.8 };
    else if (L === "waste") o = { big: `${fmtN(r1.tok)} tokens`, cap: `${pct((r1.fateTok[0] || 0) / tk)} trained on<br>${pct((r1.fateTok[1] || 0) / tk)} stale by the time they landed`, parts: FATES.map((f, j) => [(r1.fateTok[j] || 0) / tk, cssv(f.c), f.k]), heat: (1 - (r1.fateTok[0] || 0) / tk) * 0.5 };
    else if (L === "cpu") { const c0 = cpuOf(ep), cw = cpuOf("vllm_worker_" + i), c = c0 == null ? null : c0 + (cw || 0); o = { big: cores(c), cap: `engine core${cw != null ? " + GPU worker" : ""}<br>${hot(ep)}`, meter: c == null ? null : c / 200 }; }
    else if (L === "gpu") { const u = gpuAgg(v, "util", w0, w1); o = { big: nd(u, `${fmtN(u)}% utilized`), cap: `${nd(u, fmtN(gpuAgg(v, "power_w", w0, w1)) + " W")}<br>KV cache peak ${pct(N.kvMax)}`, meter: u == null ? null : u / 100, heat: u == null ? 0 : (1 - u / 100) * 0.7 }; }
    else if (L === "mem") { const m = gpuAgg(v, "mem_gb", w0, w1, "max"); o = { big: nd(m, `${fmtN(m)} GB`), cap: `of ${fmtN(gm?.mem_total_gb)} GB (vLLM preallocates)<br>KV cache peak ${pct(N.kvMax)} · RSS ${fmtN(rssOf(ep))} GB`, meter: N.kvMax }; }
    else { const rx = gpuAgg(v, "nvlink_rx_gbs", w0, w1, "max"); o = { big: nd(rx, `${fmtN(rx)} GB/s`), cap: `peak NVLink in (new weights)` }; }
    card(v, o);
  });
  // ---- API servers
  {
    const meters = apiP.map((p, i) => [`api ${i}`, (apiCpu[i] || 0) / 100, apiCpu[i] == null ? "–" : fmtN(apiCpu[i]) + "%"]);
    MAP.nodes.api.meters.classList.toggle("cols", apiP.length > 3);
    const hMax = agg(R.health, w0, w1, "max");
    const rss = apiP.map(rssOf).filter((x) => x != null).reduce((a, x) => a + x, 0);
    let o;
    if (L === "time") o = { big: `${apiP.length || "?"} servers`, cap: apiMean != null ? `each at <b>${fmtN(apiMean)}%</b> of a core<br>${fmtN(rs.n / dur)} responses/s through them` : `${fmtN(rs.n / dur)} responses/s · ${fmtN(rs.tok / dur)} tok/s<br>no CPU samples in this window`, meters };
    else if (L === "blocking") o = { big: pMean == null ? "no sync" : fmtS(pMean), cap: `mean wait of a /pause request · worst ${fmtS(pMax)}<br>${hMax != null ? `slowest /health reply ${fmtS(hMax)}` : "the engine pauses in under 1 s once it gets it"}`, meters, heat: clamp(pw * 2.2, 0, 1) };
    else if (L === "waste") o = { big: `${fmtN(rs.n)} responses`, cap: `${fmtN(rs.tok / (rs.n || 1))} tokens each on average<br>p50 latency ${fmtS(rs.p50)} · p99 ${fmtS(rs.p99)}` };
    else if (L === "cpu") o = { big: apiMean == null ? "no data" : cores(apiMean * apiP.length), cap: hot(Object.keys(R.flames || {}).find((k) => k.startsWith("vllm_api")) || ""), meters, heat: apiMean == null ? 0 : clamp(apiMean / 100, 0, 1) * 0.7 };
    else if (L === "gpu") o = { big: "no GPU", cap: "HTTP, detokenizing, logprobs and<br>response building all run on CPU" };
    else if (L === "mem") o = { big: rss ? `${fmtN(rss)} GB` : "no data", cap: "host RSS, all API servers" };
    else { const lo = agg(R.series.host?.net_lo_rx_mbs, w0, w1); o = { big: nd(lo, `${fmtN(lo)} MB/s`), cap: "loopback traffic on the host<br>(requests in, completions out)" }; }
    card("api", o);
  }
  // ---- rollout worker
  {
    const sb = (Nr.b.score_block || 0) / dur, c = cpuOf("rollout");
    let o;
    if (L === "time" || L === "blocking") o = { big: `on hold ${pct(Nr.gated)}`, cap: `${L === "blocking" ? "not starting new rollouts: max_staleness budget is full" : `${fmtN(Nr.reqps)} req/s`}${Nr.inflight != null ? `<br>${fmtN(Nr.inflight)} of ${fmtN(slotCap())} rollouts running` : ""}<br>blocked on queue put ${pct(sb, 1)}`, parts: [[Math.max(0, 1 - Nr.gated - sb), L === "blocking" ? cssv("--soft") : stageColor("generating"), "dispatching"], [Nr.gated, stageColor("backpressure"), "new rollouts on hold"], [sb, stageColor("score_block"), "blocked on put"]], heat: L === "blocking" ? Nr.gated * 0.8 : 0 };
    else if (L === "waste") o = { big: `${pct((rs.fate[2] || 0) / (rs.n || 1))} equal rewards`, cap: "groups whose rewards are all equal<br>carry no signal and are dropped here", heat: ((rs.fate[2] || 0) / (rs.n || 1)) * 0.8 };
    else if (L === "cpu") o = { big: cores(c), cap: `${hot("rollout")}<br>RSS ${fmtN(rssOf("rollout"))} GB`, meter: c == null ? null : c / 100 };
    else if (L === "gpu") o = { big: "no GPU", cap: "tokenizing, HTTP, rewards and<br>advantages all run on CPU" };
    else if (L === "mem") { const m = rssOf("rollout"); o = { big: nd(m, `${fmtN(m)} GB`), cap: "host RSS (in-flight requests + queue feeder)" }; }
    else { const lo = agg(R.series.host?.net_lo_tx_mbs, w0, w1); o = { big: nd(lo, `${fmtN(lo)} MB/s`), cap: "loopback traffic on the host" }; }
    card("rollout", o);
  }
  // ---- queue and sink
  card("queue", L === "waste"
    ? { big: pct(staleDrop / pulled), cap: "stale, of the samples the trainer pulled", fill: staleDrop / pulled, heat: (staleDrop / pulled) * 0.6 }
    : { big: Nq.depth == null ? "–" : fmtN(Nq.depth), cap: Nq.depth == null ? "no data here" : `mean depth<br>empty ${pct(Nq.empty)}`, fill: (Nq.depth || 0) / MAP.depthMax });
  const lost = 1 - (rs.fateTok[0] || 0) / tok;
  card("drop", { big: `${pct(lost)} of tokens`, cap: `stale ${pct((rs.fateTok[1] || 0) / tok)} · equal rewards ${pct((rs.fateTok[2] || 0) / tok)}`, heat: L === "waste" || L === "blocking" ? lost * 0.9 : lost * 0.35 });
  card("prompts", { big: "", cap: "" });

  // ---- edges
  const rate = rs.n / dur, starved = S.wait;
  const waste = L === "waste", blk = L === "blocking", net = L === "net";
  const W8 = (f) => 1.5 + 12 * clamp(f, 0, 1);
  setEdge("pr", { rate: rate / 2 });
  setEdge("req", { label: `${fmtN(rate)} req/s`, w: 2, rate });
  setEdge("ret", { label: `${fmtN(rs.tok / dur)} tok/s`, w: waste ? W8(1) : 3.2, rate });
  R.vllms.forEach((v) => { const sh = (S.nodes[v].req.tok || 0) / tok; setEdge("in_" + v, { w: 2, rate: rate * sh }); setEdge("out_" + v, { w: waste ? W8(sh) : 3.2, rate: rate * sh, label: R.vllms.length > 1 ? `${fmtN(S.nodes[v].req.tok / dur)} tok/s` : "" }); });
  setEdge("rq", { w: waste ? W8(1 - (rs.fateTok[2] || 0) / tok) : 2.4, rate: rate * 0.8, label: waste ? "scored" : "" });
  R.trainers.forEach((t, i) => setEdge("q_" + t, { w: waste ? W8((rs.fateTok[0] || 0) / tok / R.trainers.length) : 2.4, rate: (trained / dur) * 2, label: i === 0 && !blk ? `${fmtN((trained / dur) * 60)}/min` : "" }));
  setEdge("qd", { w: waste || blk ? W8((rs.fateTok[1] || 0) / tok) : 2, red: waste || blk, rate: staleDrop / dur, label: blk ? "" : `${pct((rs.fateTok[1] || 0) / tok)} stale` });
  setEdge("rd", { w: waste ? W8((rs.fateTok[2] || 0) / tok) : 1.6, red: waste, rate: 0.3, label: `${pct((rs.fateTok[2] || 0) / tok)} equal rewards` });
  setEdge("ctl", { w: blk ? 2 + 14 * pw : 2, red: blk && pw > 0.02, label: blk ? "" : `/pause → /resume (HTTP)${pMean != null ? " · waits " + fmtS(pMean) : ""}` });
  const nvl = t0n ? gpuAgg(t0n, "nvlink_tx_gbs", w0, w1, "max") : null;
  setEdge("nccl", { w: net && nvl ? 2 + Math.min(10, nvl / 4) : 2, label: `new weights over NCCL${xMean != null ? " · " + fmtS(xMean) + " per sync" : ""}${net && nvl ? ` · peak ${fmtN(nvl)} GB/s` : ""}` });

  // ---- blocking overlay: the causal chain, numbered
  MAP.gB.innerHTML = "";
  let chain = "";
  if (blk) {
    const red = (d, w, label, lx, ly, anchor = "middle") => {
      if (d) el("path", { d, class: "redarrow", "stroke-width": w, "marker-end": "url(#arr-red)" }, MAP.gB);
      el("text", { x: lx, y: ly, "text-anchor": anchor, class: "redlabel" }, MAP.gB).textContent = label;
    };
    const G = MAP.geo, q = G.queue, a = G.api, r = G.rollout, dr = G.drop;
    let n = 0; const steps = [];
    if (apiSat) { MAP.nodes.api.badge.textContent = String(n + 1); MAP.nodes.api.g.classList.add("hot"); steps.push(`${NUM[n++]} API servers are CPU-bound${apiMean != null ? ` (${fmtN(apiMean)}% of a core each)` : ""}`); }
    if (pw > 0.02) { red(null, 0, `${NUM[n]} trainer stuck in /pause ${pct(pw)}`, (G[t0n].x + a.x + a.w / 2) / 2 + 30, 84); steps.push(`${NUM[n++]} the trainer's /pause request queues there: ${pct(pw)} of its time`); }
    if (S.staleTok > 0.05) { red(null, 0, `${NUM[n]} ${pct(S.staleTok)} stale`, q.x + q.w / 2 - 12, (q.y + q.h + dr.y) / 2 + 12, "end"); steps.push(`${NUM[n++]} vLLM keeps generating on old weights: ${pct(S.staleTok)} of tokens land stale`); }
    if (starved > 0.02) {
      const g = G[t0n], y = g.y + g.h / 2 + 26;
      red(`M${g.x - 4},${y} C${g.x - 26},${y} ${q.x + q.w + 26},${q.y + q.h - 26} ${q.x + q.w + 6},${q.y + q.h - 26}`, 2 + 12 * starved, `${NUM[n]} starved ${pct(starved)}`, g.x - 8, Math.max(y + 34, q.y + q.h + 18), "end");
      steps.push(`${NUM[n++]} the trainer waits for fresh rollouts: ${pct(starved)}`);
    }
    if (Nr.gated > 0.02) red(`M${r.x + r.w - 40},${r.y - 4} C${r.x + r.w - 20},${r.y - 54} ${q.x + 30},${q.y - 70} ${q.x + 44},${q.y - 6}`, 2 + 10 * Nr.gated, `on hold ${pct(Nr.gated)}`, r.x + r.w + 26, r.y - 46);
    chain = steps.join("  →  ");
  }
  mapLegend(chain);
}

function mapLegend(chain) {
  const key = (names) => names.map((n) => `<span><i style="background:${stageColor(n)}"></i>${stageLabel(n)}</span>`).join("");
  let h;
  if (layer === "blocking") h = chain ? `<span class="chain">${esc(chain)}</span>` : `<span>Nothing blocks for more than 2% of this window.</span>`;
  else if (layer === "waste") h = FATES.map((f) => `<span><i style="background:var(${f.c})"></i>${f.k}</span>`).join("");
  else if (layer === "gpu") h = Object.entries(KCOL).map(([k, c]) => `<span><i style="background:var(${c})"></i>${k}</span>`).join("");
  else if (layer === "time") h = key(["wait_data", "sync_pause", "sync_transfer", "forward", "backward", "optimizer", "collate", "generating", "paused", "idle", "backpressure"]);
  else h = `<span>Sampled with psutil and NVML. A window with no samples shows “no data”.</span>`;
  $("#legend").innerHTML = h;
}

// ---------------------------------------------------------------- one instant on the map (timeline hover, replay)
function drawReplay(t) {
  if ($("#stage").classList.contains("nomap")) return;
  const m = $("#map");
  m.classList.toggle("scrub", t != null);
  for (const id in MAP.nodes) { MAP.nodes[id].now.textContent = ""; MAP.nodes[id].now.style.background = ""; }
  for (const id in MAP.edges) MAP.edges[id].g.classList.remove("halt", "live");
  $("#map-clock").textContent = "";
  if (t == null) { if (m.dataset.scrubbed) { delete m.dataset.scrubbed; updateMap(STATS); } return; }
  m.dataset.scrubbed = 1;
  const st = stateAt(t), k = idxAt(t), tel = t <= (R.st[R.st.length - 1] ?? 0) + 3;
  const step = R.steps.find((s) => s.t0 <= t && s.t1 >= t);
  $("#map-clock").textContent = `the map at ${fmtS(t)}${step ? " · step " + step.step : ""}`;
  const now = (id, txt, c) => { const n = MAP.nodes[id]; if (!n) return; n.now.textContent = txt; n.now.style.background = c || ""; n.now.style.color = c ? "var(--on-stage)" : ""; };
  let pausing = false, xfer = false;
  for (const ln of R.trainers) {
    const s = st[ln];
    now(ln, s ? stageLabel(s.name).replace(/ \(.*/, "") : "untracked", s ? stageColor(s.name) : "");
    if (s?.name === "sync_pause") pausing = true;
    if (s?.name === "sync_transfer") xfer = true;
  }
  let allPaused = R.vllms.length > 0;
  R.vllms.forEach((v, i) => {
    const s = st[v];
    now(v, s.paused ? "paused" : `generating${tel && s.running != null ? " · " + fmtN(s.running) + " running" : ""}`, s.paused ? stageColor("paused") : stageColor("generating"));
    if (s.paused) { MAP.edges["in_" + v]?.g.classList.add("halt"); MAP.edges["out_" + v]?.g.classList.add("halt"); } else allPaused = false;
  });
  if (allPaused) for (const id of ["req", "ret"]) MAP.edges[id]?.g.classList.add("halt");
  const apiP = R.procIds.filter((p) => /^vllm_api_/.test(p));
  now("api", pausing ? "/pause queued" : tel && apiP.length ? apiP.map((p) => fmtN(R.series.proc[p].cpu_pct?.[k])).join(" / ") + "% CPU" : "serving", pausing ? cssv("--heat3") : "");
  now("rollout", `${fmtN(st.rollouts)} generating${st.gated ? " · new ones on hold" : ""}`, st.gated ? stageColor("backpressure") : "");
  if (tel && st.depth != null) { now("queue", `${fmtN(st.depth)} queued`); MAP.nodes.queue.g.style.setProperty("--fill", clamp(st.depth / MAP.depthMax, 0, 1) * 100 + "%"); }
  if (pausing) MAP.edges.ctl?.g.classList.add("live");
  if (xfer) MAP.edges.nccl?.g.classList.add("live");
}
