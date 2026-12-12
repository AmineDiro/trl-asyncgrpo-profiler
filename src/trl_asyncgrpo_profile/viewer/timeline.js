// ---------------------------------------------------------------- timeline
const TL = { rows: [], lab: 130 };
function tlRows() {
  const rows = R.trainers.length ? [{ id: "steps", label: "steps", h: 24 }] : [];   // no trainer (an OpenEnv server profiled on its own): no steps
  for (const t of R.trainers) {
    rows.push({ id: t, label: `trainer r${t.slice(9)}`, h: 52, kind: "trainer" });
    if (t === R.trainers[0] && R.causeSeg?.length) rows.push({ id: "cause", label: "↳ waiting because", h: 16, kind: "cause" });
  }
  for (const v of R.vllms) rows.push({ id: v, label: `vLLM ${v.slice(5)}`, h: 52, kind: "vllm" });
  if (R.trainers.length || R.series.queue) rows.push({ id: "rollout", label: "rollouts running", h: 72, kind: "rollout" });   // not for an OpenEnv server profiled on its own
  const TH = toolsHead();
  if (TH && R.series.tools) rows.push({ id: "tools", label: TH.tw && TH.n ? "tool calls, task waits" : TH.tw ? "task waits" : "tool calls", h: 104, kind: "tools" });
  if (R.sbx) rows.push({ id: "sandboxes", label: "sandboxes", h: 70, kind: "sandboxes" });
  // one OpenEnv server: its own row. Several: one summary row (every server's stalls drawn together), collapsed until
  // clicked open, then one row per server; R.srvOpen keeps the choice for this run
  if (R.srv.length === 1) rows.push({ id: R.srv[0].key, label: "OpenEnv server event loop", h: 30, kind: "envsrv", srv: R.srv[0] });
  else if (R.srv.length) {
    rows.push({ id: "envsrv_all", label: `${R.srvOpen ? "▾" : "▸"} OpenEnv server event loop (${R.srv.length} servers)`, h: 44, kind: "envsrv", srv: R.srvAll, group: true });
    if (R.srvOpen) for (const s of R.srv) rows.push({ id: s.key, label: `OpenEnv server ${s.i}`, h: 26, kind: "envsrv", srv: s });
  }
  if (R.http_errors?.rows?.length) rows.push({ id: "httperr", label: "failed requests", h: 16, kind: "httperr" });
  if (R.series.queue?.loop_lag_s?.some((v) => v > 0.05)) rows.push({ id: "looplag", label: "TRL rollout worker event loop", h: 30, kind: "heat", arr: R.series.queue.loop_lag_s, c: "--c-wait", max: 1 });
  if (R.series.queue?.depth?.some((v) => v != null)) rows.push({ id: "queue", label: "queue depth", h: 40, kind: "series", arr: R.series.queue.depth, c: "--c-score" });
  const gpuRow = (g, key, lab, c, max) => R.series.gpu?.[g]?.[key] && rows.push({ id: `gpu${g}.${key}`, label: lab, h: 26, kind: "heat", arr: R.series.gpu[g][key], c, max });
  const gpus = Object.keys(R.series.gpu || {}).sort((a, b) => +a - +b);
  const ka = R.series.vllm_health?.keepalive_latency_max_s, ac = R.series.api_conns;
  if (R.health) rows.push({ id: "health", label: ka ? "new-conn delay" : "API reply delay", h: 26, kind: "heat", arr: R.health, c: "--c-wait", max: 10 });
  if (ka) rows.push({ id: "health_ka", label: "keep-alive delay", h: 26, kind: "heat", arr: ka, c: "--c-wait", max: 10 });
  if (ac?.accept_queue) rows.push({ id: "acceptq", label: "accept queue", h: 34, kind: "series", arr: ac.accept_queue, c: "--c-wait" });
  if (ac && !R.connSum) { const ks = Object.keys(ac).filter((k) => k.startsWith("api_")); R.connSum = R.st.map((_, i) => { let s = null; for (const k of ks) if (ac[k][i] != null) s = (s || 0) + ac[k][i]; return s; }); }
  if (ac) rows.push({ id: "conns", label: "open connections", h: 34, kind: "series", arr: R.connSum, c: "--c-fwd" });
  if (layer === "cpu") for (const p of R.procIds.filter((p) => /^(trainer|rollout|vllm_(api|engine|worker))/.test(p))) rows.push({ id: "proc." + p, label: p.replace(/_/g, " "), h: 26, kind: "heat", arr: R.series.proc[p].cpu_pct, c: "--c-opt", max: null });
  else if (layer === "mem") for (const g of gpus) gpuRow(g, "mem_gb", `${gpuName(g)} mem`, "--c-bwd", R.gpuMeta[g]?.mem_total_gb);
  else if (layer === "net") { for (const g of gpus) { gpuRow(g, "nvlink_tx_gbs", `${gpuName(g)} NVL tx`, "--c-xfer", null); gpuRow(g, "nvlink_rx_gbs", `${gpuName(g)} NVL rx`, "--c-xfer", null); } if (R.series.host?.net_lo_rx_mbs) rows.push({ id: "lo", label: "loopback rx", h: 26, kind: "heat", arr: R.series.host.net_lo_rx_mbs, c: "--c-gen", max: null }); }
  else for (const g of gpus) gpuRow(g, "util", `${gpuName(g)} util`, "--c-fwd", 100);
  let y = 24;
  for (const r of rows) { r.y = y; y += r.h + 6; }
  TL.rows = rows; TL.h = y + 4;
}
// a lane's label in as many lines as it needs to fit `w` px (at 12 px when it takes more than one)
function laneLabel(ctx, text, w) {
  if (ctx.measureText(text).width <= w) return [text];
  const font = ctx.font; ctx.font = `12px ${cssv("--font-sans")}`;
  const out = [];
  for (const word of text.split(" ")) { const cur = out.length ? out[out.length - 1] + " " + word : null; if (cur != null && ctx.measureText(cur).width <= w) out[out.length - 1] = cur; else out.push(word); }
  ctx.font = font;
  return out;
}
function setupCanvas(c, h) {
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || c.parentElement.clientWidth, cw = Math.round(w * dpr), ch = Math.round(h * dpr);
  c.style.height = h + "px";
  const ctx = c.getContext("2d");
  // a new backing store only when the size changes; reset() clears the canvas and its state as a resize does
  if (c.width !== cw || c.height !== ch) { c.width = cw; c.height = ch; } else if (ctx.reset) ctx.reset(); else c.width = cw;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, w, h];
}
function drawOverview() {
  const c = $("#overview");
  const [ctx, w, h] = setupCanvas(c, 76);
  const x = (t) => TL.lab + (t / R.T) * (w - TL.lab - 8);
  ctx.fillStyle = cssv("--panel"); ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = cssv("--muted"); ctx.font = `13px ${cssv("--font-sans")}`;
  ctx.fillText(R.trainers.length ? "trainer r0" : "whole run", 8, 22);
  if (R.vllms.length) ctx.fillText("vLLM paused", 8, 47);
  const ln = R.trainers[0];
  for (const s of R.leaf[ln] || []) { ctx.fillStyle = stageColor(s.name); ctx.fillRect(x(s.t0), 8, Math.max(0.5, x(s.t1) - x(s.t0)), 22); }
  for (const v of R.vllms) for (const s of R.lanes[v] || []) if (s.name === "paused") { ctx.fillStyle = stageColor("paused"); ctx.fillRect(x(s.t0), 36, Math.max(0.8, x(s.t1) - x(s.t0)), 16); }
  // everything outside the view is dimmed; the view box has grab handles on both edges
  const a = x(VIEW[0]), b = Math.max(x(VIEW[1]), a + 3);
  ctx.fillStyle = cssv("--panel"); ctx.globalAlpha = 0.62;
  ctx.fillRect(TL.lab, 3, a - TL.lab, h - 20); ctx.fillRect(b, 3, w - 8 - b, h - 20); ctx.globalAlpha = 1;
  ctx.strokeStyle = cssv("--ink"); ctx.lineWidth = 2; ctx.strokeRect(a, 3, b - a, h - 20);
  ctx.fillStyle = cssv("--ink");
  for (const xx of [a, b]) ctx.fillRect(xx - 3, (h - 20) / 2 - 7, 6, 18);
  ctx.fillStyle = cssv("--muted"); ctx.font = `12px ${cssv("--font-mono")}`;
  for (let t = 0, st = niceStep(R.T, w - TL.lab); t <= R.T; t += st) ctx.fillText(fmtS(t).replace(" ", ""), x(t) + 2, h - 3);
  if (TL.hover) { ctx.fillStyle = cssv("--ink"); ctx.fillRect(x(TL.hover.t) - 0.5, 0, 1, h - 16); }
  if (playT != null) { ctx.fillStyle = cssv("--heat3"); ctx.fillRect(x(playT) - 1, 0, 2, h); }
  TL.ox = x; TL.ow = w;
}
// The trainer lane. A step is many micro-batches (forward, backward) with waits for data before and between them, so
// its spans are often thinner than a pixel. Drawing each at a minimum width smears them and the last one drawn wins:
// a step that waited most of its time then looks computed. Here every pixel column takes the colour of the stage that
// covers most of the time it stands for, and stays empty when the stages cover less than half of it.
function drawTrainerLane(ctx, X, r, v0, v1, clipL, w) {
  const sp = R.leaf[r.id] || [], pxS = (v1 - v0) / Math.max(1, w - clipL - 8);
  const n = Math.ceil(w - clipL - 8) + 1, names = [], cover = [];
  for (let k = 0; k < sp.length; k++) {
    const s = sp[k]; if (s.t0 > v1) break; if (s.t1 < v0) continue;
    const x0 = (Math.max(s.t0, v0) - v0) / pxS, x1 = (Math.min(s.t1, v1) - v0) / pxS;
    if (x1 - x0 >= 2) { ctx.fillStyle = stageColor(s.name); ctx.fillRect(clipL + x0, r.y, x1 - x0, r.h); continue; }
    let j = names.indexOf(s.name); if (j < 0) { j = names.length; names.push(s.name); cover.push(new Float32Array(n)); }
    for (let x = Math.max(0, Math.floor(x0)); x <= Math.min(n - 1, Math.floor(x1)); x++) cover[j][x] += Math.max(0, Math.min(x1, x + 1) - Math.max(x0, x));
  }
  for (let x = 0; x < n; x++) {
    let best = -1, bv = 0, tot = 0;
    for (let j = 0; j < names.length; j++) { const v = cover[j][x]; tot += v; if (v > bv) { bv = v; best = j; } }
    if (best >= 0 && tot > 0.5) { ctx.fillStyle = stageColor(names[best]); ctx.fillRect(clipL + x, r.y, 1, r.h); }
  }
}
// per step, from rank 0's spans: time waiting for data, micro-batches, forward and backward time
function stepParts(step) {
  if (!R._stepParts) {
    R._stepParts = new Map();
    for (const s of R.leaf[R.trainers[0]] || []) {
      if (s.step == null) continue;
      let p = R._stepParts.get(s.step); if (!p) R._stepParts.set(s.step, (p = { wait: 0, fwd: 0, bwd: 0, mb: 0, first: null }));
      const d = s.t1 - s.t0;
      if (s.name === "wait_data") p.wait += d; else if (s.name === "forward") { p.fwd += d; p.mb++; if (p.first == null) p.first = s.t0; } else if (s.name === "backward") p.bwd += d;
    }
  }
  return R._stepParts.get(step);
}
function stepPartsText(s) {
  const p = stepParts(s.step); if (!p) return "";
  const dur = s.t1 - s.t0;
  return `Waiting for data <b>${fmtS(p.wait)}</b> (${pct(p.wait / Math.max(1e-9, dur))} of the step), then computing: <b>${fmtN(p.mb)}</b> micro-batch${p.mb === 1 ? "" : "es"}, forward <b>${fmtS(p.fwd)}</b>, backward <b>${fmtS(p.bwd)}</b>.${p.first != null ? ` The first forward starts ${fmtS(p.first - s.t0)} into the step.` : ""}`;
}
function drawLanes() {
  tlRows();
  const c = $("#lanes");
  const [ctx, w, h] = setupCanvas(c, TL.h);
  const [v0, v1] = VIEW;
  const X = (t) => TL.lab + ((t - v0) / (v1 - v0)) * (w - TL.lab - 8);
  TL.x = X; TL.w = w;
  ctx.fillStyle = cssv("--panel"); ctx.fillRect(0, 0, w, h);
  // grid
  ctx.font = `12px ${cssv("--font-mono")}`; ctx.fillStyle = cssv("--muted"); ctx.strokeStyle = cssv("--soft"); ctx.lineWidth = 1;
  const gs = niceStep(v1 - v0, w - TL.lab), pw = R.meta.pyspy_window;
  // the py-spy band's label sits on the ruler at the band's start; tick labels under it are left out
  const pwA = pw && pw[1] >= v0 && pw[0] <= v1 ? Math.max(TL.lab, X(pw[0])) : null, pwB = pwA == null ? null : Math.min(w - 8, X(pw[1])), pwLab = pwA != null && pwB - pwA > 100;
  for (let t = Math.ceil(v0 / gs) * gs; t <= v1; t += gs) { const xx = X(t); ctx.beginPath(); ctx.moveTo(xx, 20); ctx.lineTo(xx, h); ctx.stroke(); if (!pwLab || xx + 60 < pwA || xx > pwA + 100) ctx.fillText(fmtS(t).replace(" ", ""), xx + 2, 14); }
  const clipL = TL.lab;
  for (const r of TL.rows) {
    ctx.fillStyle = cssv("--muted"); ctx.font = `13px ${cssv("--font-sans")}`;
    ctx.textBaseline = "middle";
    const lines = laneLabel(ctx, r.label, TL.lab - 12), fs = lines.length > 1 ? 12 : 13;
    ctx.font = `${fs}px ${cssv("--font-sans")}`;
    lines.forEach((l, k) => ctx.fillText(l, 8, r.y + r.h / 2 + (k - (lines.length - 1) / 2) * (fs + 2)));
    ctx.textBaseline = "alphabetic";
    ctx.save(); ctx.beginPath(); ctx.rect(clipL, r.y, w - clipL - 8, r.h); ctx.clip();
    ctx.fillStyle = cssv("--soft"); ctx.fillRect(clipL, r.y, w - clipL - 8, r.h);
    if (r.id === "steps") {
      if (!R.steps.length) { ctx.fillStyle = cssv("--muted"); ctx.font = `12px ${cssv("--font-sans")}`; ctx.fillText(`no optimizer step in this run${noStepWhy() ? ": " + noStepWhy().replace(/ \(.*?\)/, "") : ""}`, clipL + 6, r.y + 16); }
      R.steps.forEach((s, k) => {
        if (s.t1 < v0 || s.t0 > v1) return;
        ctx.fillStyle = k % 2 ? cssv("--line") : cssv("--soft"); ctx.fillRect(X(s.t0), r.y, X(s.t1) - X(s.t0), r.h);
        if (X(s.t1) - X(s.t0) > 22) { ctx.fillStyle = cssv("--ink"); ctx.font = `12px ${cssv("--font-mono")}`; ctx.fillText(String(s.step), X(s.t0) + 4, r.y + 17); }
      });
    } else if (r.kind === "cause") {
      for (const [a, b, k] of R.causeSeg) { if (b < v0 || a > v1) continue; ctx.fillStyle = cssv(CAUSES[k].c); ctx.fillRect(X(a), r.y + 2, Math.max(0.6, X(b) - X(a)), r.h - 4); }
    } else if (r.kind === "trainer") drawTrainerLane(ctx, X, r, v0, v1, clipL, w);
    else if (r.kind === "vllm") {
      const arr = R.series.vllm?.[r.id.slice(5)]?.running;
      if (arr) drawArea(ctx, X, arr, r, v0, v1, stageColor("generating"));
      for (const s of R.lanes[r.id] || []) if (s.name === "paused" && s.t1 >= v0 && s.t0 <= v1) { ctx.fillStyle = stageColor("paused"); ctx.fillRect(X(s.t0), r.y, Math.max(0.8, X(s.t1) - X(s.t0)), r.h); }
    } else if (r.kind === "rollout") {
      // slots lane: height = concurrent rollout slots. Orange = requests generating. Hatched = slots the gate keeps
      // empty (the worker starts no new group). Both can be true at once, which is the point of drawing them together.
      const cap = slotCap(), top = r.y + 14, hh = r.h - 14 - 6, base = top + hh;
      ctx.fillStyle = hatch(ctx, cssv("--c-bp"));
      for (const s of R.lanes.rollout || []) if (s.name === "backpressure" && s.t1 >= v0 && s.t0 <= v1) ctx.fillRect(X(s.t0), top, Math.max(0.8, X(s.t1) - X(s.t0)), hh);
      const arr = R.roRun || R.series.queue?.in_flight;
      if (arr) {
        const [i0, i1] = idxRange(v0, v1), a = Math.max(0, i0 - 1), b = Math.min(arr.length, i1 + 1);
        if (b > a) {
          ctx.beginPath(); ctx.moveTo(X(R.st[a]), base);
          for (let k = a; k < b; k++) ctx.lineTo(X(R.st[k]), base - clamp((arr[k] || 0) / cap, 0, 1) * hh);
          ctx.lineTo(X(R.st[b - 1]), base); ctx.closePath();
          ctx.fillStyle = cssv("--soft"); ctx.fill(); ctx.fillStyle = stageColor("generating"); ctx.globalAlpha = 0.8; ctx.fill(); ctx.globalAlpha = 1;
        }
      }
      ctx.strokeStyle = cssv("--ink"); ctx.globalAlpha = 0.55; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(clipL, top + 0.5); ctx.lineTo(w - 8, top + 0.5); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
      // model calls in flight, from the rollouts' records: a line on the same scale
      if (R.mcRun) {
        const [i0, i1] = idxRange(v0, v1);
        ctx.strokeStyle = cssv("--k-model"); ctx.lineWidth = 1.2; ctx.beginPath();
        for (let k = Math.max(0, i0 - 1); k < Math.min(R.mcRun.length, i1 + 1); k++) { const yy = base - clamp(R.mcRun[k] / cap, 0, 1) * hh; if (k === Math.max(0, i0 - 1)) ctx.moveTo(X(R.st[k]), yy); else ctx.lineTo(X(R.st[k]), yy); }
        ctx.stroke();
      }
      ctx.fillStyle = cssv("--muted"); ctx.font = `11px ${cssv("--font-mono")}`; ctx.fillText(R.slotSeen ? `up to ${fmtI(cap)} rollouts at once (no cap reported, from the rollouts' records)` : `${fmtN(cap)} rollouts allowed at once`, clipL + 4, r.y + 10);
      for (const s of R.lanes.rollout || []) {
        if (s.t1 < v0 || s.t0 > v1) continue;
        if (s.name === "score") { ctx.fillStyle = stageColor("score"); ctx.fillRect(X(s.t0), base + 1, Math.max(1, X(s.t1) - X(s.t0)), 5); }
        else if (s.name === "score_block") { ctx.fillStyle = cssv("--heat3"); ctx.fillRect(X(s.t0), base + 1, Math.max(1, X(s.t1) - X(s.t0)), 5); }
      }
    } else if (r.kind === "tools") drawToolsLane(ctx, X, r, v0, v1, clipL, w);
    else if (r.kind === "sandboxes") drawSandboxLane(ctx, X, r, v0, v1, clipL, w);
    else if (r.kind === "envsrv") drawSrvLane(ctx, X, r, v0, v1, clipL, w);
    else if (r.kind === "httperr") drawHttpErrLane(ctx, X, r, v0, v1);
    else if (r.kind === "series") drawArea(ctx, X, r.arr, r, v0, v1, cssv(r.c));
    else if (r.kind === "heat") drawHeat(ctx, X, r.arr, r, v0, v1, cssv(r.c), r.max);
    // sampled rows end where the telemetry sampler stopped; say so instead of looking idle
    const stEnd = R.st[R.st.length - 1] ?? 0;
    if ((r.kind === "heat" || r.kind === "series") && R.T - stEnd > 30 && stEnd < v1) {
      const xa = Math.max(clipL, X(stEnd));
      ctx.fillStyle = cssv("--panel"); ctx.globalAlpha = 0.75; ctx.fillRect(xa, r.y, w - xa, r.h); ctx.globalAlpha = 1;
      if (r.kind === "series") { ctx.fillStyle = cssv("--muted"); ctx.font = `12px ${cssv("--font-sans")}`; ctx.textBaseline = "middle"; ctx.fillText(`no telemetry after ${fmtS(stEnd)} (sampler crashed)`, xa + 8, r.y + r.h / 2); ctx.textBaseline = "alphabetic"; }
    }
    ctx.restore();
  }
  // the main py-spy run (every trainer rank, vLLM, the rollout worker): sampling slows them, so a light hatched band
  // through every lane says when it ran
  if (pwA != null) {
    ctx.fillStyle = hatch(ctx, cssv("--muted")); ctx.globalAlpha = 0.3; ctx.fillRect(pwA, 20, pwB - pwA, h - 20); ctx.globalAlpha = 1;
    if (pwLab) { ctx.fillStyle = cssv("--muted"); ctx.font = `11px ${cssv("--font-sans")}`; ctx.fillText("py-spy sampling", pwA + 4, 14); }
  }
  // step boundaries run through every lane so a moment lines up across rows
  ctx.strokeStyle = cssv("--ink"); ctx.globalAlpha = 0.12; ctx.lineWidth = 1;
  for (const st of R.steps) { if (st.t0 < v0 || st.t0 > v1) continue; const xx = Math.round(X(st.t0)) + 0.5; ctx.beginPath(); ctx.moveTo(xx, 20); ctx.lineTo(xx, h); ctx.stroke(); }
  ctx.globalAlpha = 1;
  // hovered or pinned span: a band through all lanes
  for (const [sp, al] of [[TL.pin, 0.16], [TL.hover?.span, 0.1]]) {
    if (!sp || sp.t1 < v0 || sp.t0 > v1) continue;
    const a = Math.max(clipL, X(sp.t0)), b = Math.min(w - 8, X(sp.t1));
    ctx.fillStyle = cssv("--ink"); ctx.globalAlpha = al; ctx.fillRect(a, 20, Math.max(1.5, b - a), h - 20); ctx.globalAlpha = 1;
    ctx.strokeStyle = cssv("--ink"); ctx.lineWidth = 1; ctx.strokeRect(a + 0.5, 20.5, Math.max(1.5, b - a) - 1, h - 21);
  }
  if (TL.drag?.clip) { ctx.fillStyle = cssv("--fresh"); ctx.globalAlpha = 0.22; const a = X(TL.drag.t0), b = X(TL.drag.t1); ctx.fillRect(Math.min(a, b), 0, Math.abs(b - a), h); ctx.globalAlpha = 1; }
  if (TL.hover && !TL.drag) { const xx = Math.round(X(TL.hover.t)) + 0.5; ctx.strokeStyle = cssv("--ink"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(xx, 0); ctx.lineTo(xx, h); ctx.stroke(); }
  if (playT != null && playT >= v0 && playT <= v1) { ctx.fillStyle = cssv("--heat3"); ctx.fillRect(X(playT) - 1, 20, 2, h); }
  // ruler strip: drag here to zoom to a clip
  ctx.fillStyle = cssv("--ink"); ctx.globalAlpha = 0.04; ctx.fillRect(clipL, 0, w - clipL - 8, 19); ctx.globalAlpha = 1;
}
// the lanes' legend: it depends on the run and the theme only, so refresh() writes it
function renderTlLegend() {
  const lg = [["wait_data"], ["collate"], ["forward"], ["backward"], ["optimizer"], ["sync_pause"], ["sync_transfer"], ["sync_resume"], ["generating"], ["paused"], ["score"]];
  const roLane = R.trainers.length || R.series.queue;   // the lanes a capture with no trainer does not have
  $("#tl-legend").innerHTML = (R.trainers.length ? lg.map(([n]) => `<span><i style="background:${stageColor(n)}"></i>${stageLabel(n)}</span>`).join("") : "")
    + (R.causeSeg?.length ? `<span class="sep">trainer waits because:</span>` + Object.values(CAUSES).map((c) => `<span><i style="background:var(${c.c})"></i>${c.label}</span>`).join("") : "")
    + (roLane ? `<span class="sep">rollouts running:</span><span><i style="background:${stageColor("generating")}"></i>${R.roRun ? "rollouts running" : "requests generating"}</span>${R.mcRun ? `<span><i style="background:var(--k-model);height:2px;vertical-align:3px"></i>model calls in flight</span>` : ""}<span><i class="hat"></i>new rollouts on hold (could run, not started)</span>` : "")
    + (toolsHead() ? `<span class="sep">tool calls:</span><span><i style="background:${cssv("--c-score")}"></i>calls running</span><span><i style="background:${cssv("--c-wait")}"></i>calls ${toolsHead().waitWord}</span>${toolsHead().limit ? `<span><i style="background:${cssv("--c-pause")}"></i>one call takes every slot</span>` : ""}${toolsHead().tw ? `<span><i style="background:${cssv("--c-other")}"></i>tasks parked (not calls)</span>` : ""}`
      + `<div class="tl-note" style="border-left-color:var(--c-wait)"><b>Tool calls lane.</b> ${toolsHead().limit ? "Calls running, up to the pool size (dashed line), and calls waiting for a slot on their own scale; each label gives the largest number. The strip along the top marks a call that takes every slot: hatched while it collects them, solid while it runs. While it is there no other call can start, so the waiting band grows." : "No limit was declared or found for the calls of this run, so there is no pool and no slot: the bands are how many calls run and how many have not started yet, each on its own scale."}${toolsHead().tw ? " <b>Tasks parked</b> are tasks of a rollout waiting for something that is not a call (a teammate's message, an event, a future). They are not tool calls and hold nothing." : ""}</div>` : "")
    + (R.sbx ? sbLaneLegend() : "") + srvLegend()
    + (R.meta.pyspy_window ? `<div class="tl-note" style="border-left-color:var(--muted)"><b>Grey hatched band.</b> Profiling can slow training while it runs: the band (${fmtS(R.meta.pyspy_window[0])} → ${fmtS(R.meta.pyspy_window[1])}) is when py-spy sampled every process, so a stall inside it may come from the profiler, not the run. Hover it for details.</div>` : "")
    + (!roLane ? "" : `<div class="tl-note"><b>Rollouts running lane.</b> Its height is how many rollouts may run at once. Orange is how many are running. Hatching is room for more that the worker is not using: it puts new rollouts on hold once queued and running rollouts already cover <code>max_staleness</code> training steps. Running rollouts keep generating, so orange and hatching show together. <b>Waiting because</b> is coloured only while the trainer waits for data. Hover any lane for what its colour means at that moment.</div>`);
}
// concurrent rollout slots: the worker's cap (max_concurrent_rollouts, lowered by the KV-cache controller)
function slotCap() {
  if (R.slotCap) return R.slotCap;
  let m = 0;
  for (const v of R.series.queue?.kv_cap || []) m = Math.max(m, v || 0);
  if (!m) m = +R.meta.config?.max_concurrent_rollouts || 0;
  if (!m) for (const v of R.roRun || R.series.queue?.in_flight || []) m = Math.max(m, v || 0);
  if (!m) return (R.slotCap = 1);
  R.slotSeen = !R.series.queue?.kv_cap?.some((v) => v) && !+R.meta.config?.max_concurrent_rollouts && !!R.roRun;
  return (R.slotCap = m);
}
const HATCH = {};
function hatch(ctx, color) {
  if (HATCH[color]) return HATCH[color];
  const p = document.createElement("canvas"); p.width = p.height = 7;
  const g = p.getContext("2d");
  g.fillStyle = color; g.globalAlpha = 0.16; g.fillRect(0, 0, 7, 7); g.globalAlpha = 0.9;
  g.strokeStyle = color; g.lineWidth = 1.4; g.beginPath(); g.moveTo(-1, 8); g.lineTo(8, -1); g.moveTo(-4.5, 4.5); g.lineTo(4.5, -4.5); g.moveTo(2.5, 11.5); g.lineTo(11.5, 2.5); g.stroke();
  return (HATCH[color] = ctx.createPattern(p, "repeat"));
}
function drawArea(ctx, X, arr, r, v0, v1, color, alpha = 0.55) {
  const [i0, i1] = idxRange(v0, v1);
  let mx = 0; for (let k = 0; k < arr.length; k++) mx = Math.max(mx, arr[k] || 0);
  mx = mx || 1;
  ctx.beginPath(); ctx.moveTo(X(R.st[i0] ?? v0), r.y + r.h);
  // a missed sample (null) is skipped, so the line runs between its neighbours instead of dropping to zero
  for (let k = Math.max(0, i0 - 1); k < Math.min(arr.length, i1 + 1); k++) if (arr[k] != null) ctx.lineTo(X(R.st[k]), r.y + r.h - (arr[k] / mx) * r.h);
  ctx.lineTo(X(R.st[Math.min(arr.length, i1 + 1) - 1] ?? v1), r.y + r.h); ctx.closePath();
  ctx.fillStyle = color; ctx.globalAlpha = alpha; ctx.fill(); ctx.globalAlpha = 1;
}
function drawHeat(ctx, X, arr, r, v0, v1, color, max) {
  const [i0, i1] = idxRange(v0, v1);
  let mx = max; if (!mx) { mx = 0; for (const v of arr) mx = Math.max(mx, v || 0); mx = mx || 1; }
  const dt = R.st.length > 1 ? R.st[1] - R.st[0] : 0.5;
  ctx.fillStyle = color;
  // samples narrower than a pixel: one rect per pixel column, at the highest of its samples (a long run zoomed out
  // has tens of thousands, and a rect each made every redraw slow)
  let px = null, pa = 0, pw = 0;
  const flush = () => { if (px != null && pa >= 0.02) { ctx.globalAlpha = pa; ctx.fillRect(px, r.y, pw, r.h); } };
  for (let k = Math.max(0, i0 - 1); k < Math.min(arr.length, i1 + 1); k++) {
    const a = clamp((arr[k] || 0) / mx, 0, 1), x = X(R.st[k]), w = Math.max(0.6, X(R.st[k] + dt) - x);
    if (w < 1 && px != null && Math.floor(x) === Math.floor(px)) { pa = Math.max(pa, a); pw = Math.max(pw, x + w - px); continue; }
    flush(); px = x; pa = a; pw = w;
  }
  flush();
  ctx.globalAlpha = 1;
}
function tlHit(ev) {
  const c = $("#lanes"), b = c.getBoundingClientRect();
  const px = ev.clientX - b.left, py = ev.clientY - b.top;
  const t = VIEW[0] + ((px - TL.lab) / (TL.w - TL.lab - 8)) * (VIEW[1] - VIEW[0]);
  const row = TL.rows.find((r) => py >= r.y - 3 && py <= r.y + r.h + 3);
  return { t, row, px, py };
}
// the span under the cursor, if the row has spans
function spanAt(row, t) {
  if (!row) return null;
  const find = (arr, ok) => { for (const s of arr || []) { if (s.t0 > t) break; if (s.t1 >= t && ok(s)) return s; } return null; };
  if (row.id === "steps") { const s = R.steps.find((s) => s.t0 <= t && s.t1 >= t); return s ? { ...s, name: "step", lane: "steps" } : null; }
  if (row.kind === "trainer" || row.kind === "cause") {
    // several spans can cover t (a profiler window wraps whole steps): the shortest one is the stage
    let best = null;
    for (const s of R.leaf[row.kind === "cause" ? R.trainers[0] : row.id] || []) { if (s.t0 > t) break; if (s.t1 >= t && (!best || s.t1 - s.t0 < best.t1 - best.t0)) best = s; }
    return best;
  }
  if (row.kind === "vllm") return find(R.lanes[row.id], (s) => s.name === "paused");
  if (row.kind === "rollout") return find(R.lanes.rollout, (s) => s.name === "backpressure" || s.name === "score_block") || find(R.lanes.rollout, () => true);
  return null;
}
const CAUSES = {
  paused: { label: "vLLM is paused for a weight sync", c: "--c-pause", why: "Generation is stopped while the new weights are sent, so nothing new can arrive." },
  gated: { label: "new rollouts are on hold, running ones not done", c: "--c-bp", why: "The rollout worker is not starting new rollouts: queued and running rollouts already cover <code>max_staleness</code> training steps. The trainer has to wait for the running ones to finish." },
  tail: { label: "only a few rollouts are still running", c: "--c-idle", why: "Most rollouts have finished. The last long ones hold up the next batch." },
  gen: { label: "vLLM is at full load", c: "--c-gen", why: "Every allowed rollout is running. They take longer than the trainer needs to consume them." },
};
// what each trainer stage is, for the hover card
const WHAT = {
  wait_data: "Blocked reading the rollout queue: nothing to train on yet.", fetch: "Waiting for rank 0 to hand over this rank's share of the batch.",
  collate: "Packing samples into rows on the CPU.", forward: "Forward pass on the GPU.", backward: "Backward pass on the GPU.", clip: "Gradient clipping.",
  optimizer: "Optimizer step.", sync_pause: "Asked vLLM to pause and waiting for its reply.", sync_transfer: "Sending the new weights to vLLM over NCCL.",
  sync_resume: "Telling vLLM to resume generating.", log: "Logging metrics.",
};
// hover card: what the colour under the cursor means, in that lane, at that moment; inside the py-spy band, a warning
const PYSPY_TIP = "py-spy was sampling every process here (and the processes in the sandboxes); this can slow the rollout worker and vLLM, so stalls inside this band may be caused by the profiler.";
function laneTip(hv) {
  const pw = R.meta.pyspy_window, tip = rowTip(hv);
  if (!hv || !pw || hv.t < pw[0] || hv.t > pw[1]) return tip;
  return (tip ? tip + "<br>" : "") + `<span class="small"><b>py-spy sampling</b> (${fmtS(pw[0])} → ${fmtS(pw[1])}): ${PYSPY_TIP}</span>`;
}
function rowTip(hv) {
  const r = hv?.row; if (!r) return "";
  const t = hv.t, k = idxAt(t), tel = t <= (R.st[R.st.length - 1] ?? 0) + 3;
  const sw = (c) => `<i style="display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;background:${c}"></i>`;
  const card = (c, title, body, extra) => `<span class="mono">${esc(r.label.replace("↳ ", ""))} · ${fmtS(t)}</span><br>${sw(c)}<b>${title}</b>${body ? `<br>${body}` : ""}${extra ? `<br><span class="mono">${extra}</span>` : ""}`;
  if (r.id === "steps") { const s = R.steps.find((s) => s.t0 <= t && s.t1 >= t); return s ? card(cssv("--line"), `Step ${s.step}`, `Took ${fmtS(s.t1 - s.t0)}.${s.samples != null ? ` Trained on ${fmtN(s.samples)} samples, dropped ${fmtN(s.dropped_stale)} as stale.` : ""}<br>${stepPartsText(s)}`) : ""; }
  if (r.kind === "trainer") { const s = hv.span; return s ? card(stageColor(s.name), esc(stageLabel(s.name)), WHAT[s.name] || "", `${fmtS(t - s.t0)} into ${fmtS(s.t1 - s.t0)}${s.step != null ? ` · step ${s.step}` : ""}`) + (r.id === R.trainers[0] && s.step != null && R.steps.find((q) => q.step === s.step) ? `<br><span class="small">Step ${s.step}: ${stepPartsText(R.steps.find((q) => q.step === s.step))}</span>` : "") : card(cssv("--c-other"), "untracked", "Time between the instrumented stages."); }
  if (r.kind === "cause") {
    const cs = (R.causeSeg || []).find((c) => c[0] <= t && c[1] >= t);
    return cs ? card(cssv(CAUSES[cs[2]].c), `Trainer waits because ${CAUSES[cs[2]].label}`, CAUSES[cs[2]].why) : card(cssv("--soft"), "Trainer is not waiting here", "This strip is only coloured while trainer rank 0 waits for data. The colour says what the rest of the system was doing.");
  }
  if (r.kind === "vllm") {
    const st = stateAt(t)[r.id], run = R.series.vllm?.[r.id.slice(5)]?.running?.[k];
    return st?.paused ? card(stageColor("paused"), "paused for a weight sync", "The engine holds its running requests while new weights load.") : card(stageColor("generating"), `${tel && run != null ? fmtN(run) + " requests running" : "generating"}`, "Height = requests this engine is decoding right now.");
  }
  if (r.kind === "tools") return toolsLaneTip(card, t, k);
  if (r.kind === "sandboxes") return sandboxLaneTip(card, t);
  if (r.kind === "envsrv") return srvLaneTip(card, r, t);
  if (r.kind === "httperr") return httpErrLaneTip(card, t);
  if (r.kind === "rollout") {
    const st = stateAt(t), out = st.rollouts, cap = slotCap(), free = Math.max(0, cap - out);
    return st.gated ? card(stageColor("backpressure"), `${fmtN(out)} rollouts running, new ones on hold`, `Up to ${fmtN(cap)} may run at once, so ${fmtN(free)} more could start. The worker is not starting them: queued and running rollouts already cover <code>max_staleness</code> training steps. The running ones keep generating.`)
      : card(stageColor("generating"), `${fmtN(out)} of ${fmtN(cap)} rollouts running`, R.roRun ? `Counted from the rollouts' own records (the worker reported no gauge)${R.mcRun ? `; <b>${fmtI(R.mcRun[k])}</b> of them waiting on a model call` : ""}.` : "The worker starts a new rollout whenever one finishes.");
  }
  const v = r.arr?.[k];
  if (!tel || v == null) return card(cssv("--soft"), "no sample here", "");
  const unit = r.id === "looplag" ? " s: the TRL rollout worker's event loop was blocked this long (code that did not yield)" : r.id === "queue" ? " samples waiting for the trainer" : r.id === "acceptq" ? " connections waiting to be accepted" : r.id === "conns" ? " open connections" : /^health/.test(r.id) ? " s to answer /health" : /util$/.test(r.id) ? "% GPU utilization" : /^proc\./.test(r.id) ? "% of one core" : /mem_gb$/.test(r.id) ? " GB" : "";
  return card(cssv(r.c), `${fmtN(v)}${unit}`, "");
}
// precomputed once: for every moment the trainer waits on data, what the rest of the system was doing
function buildCauseSeg() {
  const lane = R.trainers[0], out = [];
  if (!lane) return out;
  const meanRun = {};
  for (const v of R.vllms) meanRun[v] = agg(R.series.vllm?.[v.slice(5)]?.running, 0, R.T) || 0;
  const iv = (ln, names) => (R.lanes[ln] || []).filter((s) => names.includes(s.name)).map((s) => [s.t0, s.t1]).sort((a, b) => a[0] - b[0]);
  const paused = R.vllms.flatMap((v) => iv(v, ["paused"])).sort((a, b) => a[0] - b[0]), gated = iv("rollout", ["backpressure"]);
  const inIv = (L, t) => { let lo = 0, hi = L.length - 1, best = -1; while (lo <= hi) { const m = (lo + hi) >> 1; if (L[m][0] <= t) { best = m; lo = m + 1; } else hi = m - 1; } for (let k = best; k >= 0 && k > best - 8; k--) if (L[k][1] >= t) return true; return false; };
  const stEnd = R.st[R.st.length - 1] ?? 0;
  for (const s of R.lanes[lane]) {
    if (s.name !== "wait_data") continue;
    const dt = Math.max(0.05, (s.t1 - s.t0) / 400);
    for (let t = s.t0; t < s.t1; t += dt) {
      let k;
      if (inIv(paused, t)) k = "paused";
      else if (inIv(gated, t)) k = "gated";
      else if (t <= stEnd) { const i = idxAt(t); k = R.vllms.every((v) => (R.series.vllm?.[v.slice(5)]?.running?.[i] ?? 0) < 0.35 * Math.max(1, meanRun[v])) ? "tail" : "gen"; }
      else k = "gen";
      const b = Math.min(s.t1, t + dt), last = out[out.length - 1];
      if (last && last[2] === k && Math.abs(last[1] - t) < 1e-6) last[1] = b; else out.push([t, b, k]);
    }
  }
  return out;
}
const chip = (c, txt) => `<span class="rc"><i style="background:${c}"></i>${txt}</span>`;
function readout() {
  const el = $("#tl-read");
  const hv = TL.hover;
  if (!hv && !TL.pin) { el.innerHTML = `<span class="muted">Hover the lanes to read every lane at one instant. The map above follows the cursor. Click a span to pin its “meanwhile” summary.</span>`; return; }
  let h = "";
  if (hv) {
    const t = hv.t, st = stateAt(t), k = idxAt(t), stEnd = R.st[R.st.length - 1] ?? 0, tel = t <= stEnd + 3;
    const step = R.steps.find((s) => s.t0 <= t && s.t1 >= t);
    h += `<div class="rl"><b class="mono">${fmtS(t)}</b>${step ? ` <span class="muted">step ${step.step}</span>` : ""}`;
    for (const ln of R.trainers) { const s = st[ln]; h += chip(s ? stageColor(s.name) : cssv("--c-other"), `trainer r${ln.slice(9)}: <b>${s ? esc(stageLabel(s.name)) : "untracked"}</b>${s ? ` <span class="muted">(${fmtS(t - s.t0)} of ${fmtS(s.t1 - s.t0)})</span>` : ""}`); }
    const cs = (R.causeSeg || []).find((c) => c[0] <= t && c[1] >= t);
    if (cs) h += chip(cssv(CAUSES[cs[2]].c), `waiting because <b>${CAUSES[cs[2]].label}</b>`);
    R.vllms.forEach((v, i) => { const s = st[v]; h += chip(s.paused ? stageColor("paused") : stageColor("generating"), `vLLM ${v.slice(5)}: <b>${s.paused ? "paused" : "generating"}</b>${tel ? ` · ${fmtN(s.running ?? st.inflight[i])} running` : ""}`); });
    const out = st.rollouts, cap = slotCap();
    h += chip(stageColor("generating"), `<b>${fmtN(out)}</b> of ${fmtN(cap)} rollouts running`);
    h += chip(st.gated ? stageColor("backpressure") : cssv("--c-score"), st.gated ? `new rollouts <b>on hold</b> (${fmtN(Math.max(0, cap - out))} more could run)` : `new rollouts <b>starting</b>`);
    if (tel) {
      if (st.depth != null) h += chip(cssv("--c-score"), `queue <b>${fmtN(st.depth)}</b>`);
      const ka = R.series.vllm_health?.keepalive_latency_max_s, aq = R.series.api_conns?.accept_queue;
      if (R.health?.[k] != null) h += chip(cssv("--c-wait"), `${ka ? "new connection waits" : "API reply delay"} <b>${fmtS(R.health[k])}</b>`);
      if (ka?.[k] != null) h += chip(cssv("--c-fwd"), `keep-alive waits <b>${fmtS(ka[k])}</b>`);
      if (aq?.[k] != null) h += chip(cssv("--c-wait"), `accept queue <b>${fmtN(aq[k])}</b>`);
      for (const g of Object.keys(R.series.gpu || {})) h += chip(cssv("--c-fwd"), `${esc(gpuName(g))} <b>${fmtN(R.series.gpu[g].util?.[k])}%</b> · <b>${fmtN(R.series.gpu[g].power_w?.[k])} W</b>`);
      const hot = R.procIds.map((p) => [p, R.series.proc[p].cpu_pct?.[k]]).filter((x) => x[1] != null).sort((a, b) => b[1] - a[1])[0];
      if (hot) h += chip(cssv("--c-opt"), `hottest CPU: ${esc(hot[0])} <b>${fmtN(hot[1])}%</b>`);
    } else h += `<span class="muted">no sampled telemetry here</span>`;
    h += `</div>`;
  }
  const sp = TL.pin || hv?.span;
  if (sp) h += `<div class="rl rm">${meanwhile(sp)}</div>`;
  el.innerHTML = h;
}
// one sentence on what the rest of the system did while this span ran
const MW = new Map();
function meanwhile(sp) {
  const key = sp.lane + sp.name + sp.t0;
  if (MW.has(key)) return MW.get(key);
  const a = sp.t0, b = sp.t1, d = Math.max(1e-6, b - a);
  const paused = R.vllms.length ? R.vllms.reduce((x, v) => x + sumLane(v, ["paused"], a, b), 0) / R.vllms.length / d : 0;
  const gated = sumLane("rollout", ["backpressure"], a, b) / d;
  const run = R.vllms.map((v) => agg(R.series.vllm?.[v.slice(5)]?.running, a, b)).filter((x) => x != null);
  const depth = agg(R.series.queue?.depth, a, b);
  const step = R.steps.find((s) => s.t0 <= a + 1e-3 && s.t1 >= a - 1e-3) || R.steps.find((s) => s.t0 >= a);
  const hot = R.procIds.map((p) => [p, agg(R.series.proc[p].cpu_pct, a, b)]).filter((x) => x[1] != null).sort((x, y) => y[1] - x[1])[0];
  const what = sp.name === "step" ? `Step ${sp.step}` : `${esc(stageLabel(sp.name))}${sp.step != null ? ` (step ${sp.step})` : ""}`;
  const parts = [];
  parts.push(`vLLM paused <b>${pct(paused)}</b>`);
  parts.push(`new rollouts on hold <b>${pct(gated)}</b>`);
  if (run.length) parts.push(`vLLM ran <b>${fmtN(run.reduce((x, y) => x + y, 0))}</b> requests on average`);
  if (depth != null) parts.push(`queue held <b>${fmtN(depth)}</b>`);
  if (hot) parts.push(`hottest CPU ${esc(hot[0])} at <b>${fmtN(hot[1])}%</b>`);
  let h = `<b>${what}</b> lasted <b>${fmtS(d)}</b>. Meanwhile: ${parts.join(" · ")}.`;
  if (!R.fine) h += ` <span class="muted">The samples (vLLM running, queue, CPU) are read when you zoom in.</span>`;
  if (sp.name === "wait_data" || sp.name === "step") {
    const c = waitCauses(a, b);
    const tot = Object.values(c).reduce((x, y) => x + y, 0);
    if (tot > 0) h += ` Waiting was due to: ${Object.entries(c).filter((e) => e[1] > 0).sort((x, y) => y[1] - x[1]).map(([k, v]) => `${CAUSES[k].label} <b>${pct(v / tot)}</b>`).join(", ")}.`;
  }
  if (step && (sp.name === "wait_data" || sp.name === "step") && step.samples != null) h += ` Step ${step.step} trained on ${fmtN(step.samples)} samples and dropped ${fmtN(step.dropped_stale)} as stale.`;
  if (R.fine) MW.set(key, h);
  return h;
}

// ---------------------------------------------------------------- window control
function setWindow(a, b, keepView) {
  a = clamp(a, 0, R.T); b = clamp(b, 0, R.T);
  if (b - a < 0.5) b = Math.min(R.T, a + 0.5);
  W = [a, b];
  if (!keepView) VIEW = [a, b];
  $("#winlabel").textContent = `map shows ${fmtS(a)} → ${fmtS(b)} (${fmtS(b - a)})`;
  refresh();
}
// the visible range of the timeline; the map and stats follow it after a short pause
let linkTimer = null;
function setView(a, b, now) {
  const span = clamp(b - a, 0.05, R.T);
  a = clamp(a, 0, R.T - span); b = a + span;
  VIEW = [a, b];
  drawLanes(); drawOverview();
  $("#winlabel").textContent = `map shows ${fmtS(a)} → ${fmtS(b)} (${fmtS(b - a)})`;
  clearTimeout(linkTimer);
  linkTimer = setTimeout(() => setWindow(VIEW[0], VIEW[1], true), now ? 0 : 220);
}
function zoomAt(t, f) { setView(t - (t - VIEW[0]) * f, t + (VIEW[1] - t) * f); }
function panBy(dt) { setView(VIEW[0] + dt, VIEW[1] + dt); }
function zoomTo(a, b) { const p = (b - a) * 0.08; setView(a - p, b + p, true); }
let STATS = null;
function refresh() {
  if ((!R.fine || !R.fineReq) && preAt(W[0], W[1]) < 0) {   // a window the page overview has no numbers for: the samples first
    drawOverview(); drawLanes(); renderTlLegend();
    const lab = `map shows ${fmtS(W[0])} → ${fmtS(W[1])} (${fmtS(W[1] - W[0])})`;
    $("#winlabel").textContent = lab + " · reading the samples…";
    const run = R; Promise.all([need("series"), need("reqs")]).then(() => { if (R === run && R.fine && R.fineReq) { $("#winlabel").textContent = lab; refresh(); } });
    return;
  }
  STATS = computeStats(W[0], W[1]);
  renderBudget(STATS);
  updateMap(STATS);
  renderStory(STATS);
  drawOverview(); drawLanes(); renderTlLegend();
  if (playT != null) drawReplay(playT);
  renderDrill();
}
function stepNav(dir) {
  const mid = (VIEW[0] + VIEW[1]) / 2;
  let i = R.steps.findIndex((s) => s.t1 >= mid);
  if (i < 0) i = R.steps.length - 1;
  const cur = R.steps[i], p = cur ? (cur.t1 - cur.t0) * 0.08 : 0;
  const isStep = cur && Math.abs(cur.t0 - p - VIEW[0]) < 0.5 && Math.abs(cur.t1 + p - VIEW[1]) < 0.5;
  const j = clamp(isStep ? i + (dir === "next" ? 1 : -1) : i, 0, R.steps.length - 1);
  if (R.steps[j]) zoomTo(R.steps[j].t0, R.steps[j].t1);
}
function steadyWindow() {
  // skip the warm-up: first 15% of steps (min 2)
  if (R.steps.length < 4) return [0, R.T];
  const k = Math.max(2, Math.floor(R.steps.length * 0.15));
  return [R.steps[k].t0, R.steps[R.steps.length - 1].t1];
}

