// ---------------------------------------------------------------- interactions
function wire() {
  $$("#layers button").forEach((b) => (b.onclick = () => setLayer(b.dataset.l)));
  $$("[data-w]").forEach((b) => (b.onclick = () => {
    const k = b.dataset.w, span = VIEW[1] - VIEW[0], mid = (VIEW[0] + VIEW[1]) / 2;
    if (k === "all") setView(0, R.T, true);
    else if (k === "steady") setView(...steadyWindow(), true);
    else if (k === "in") zoomAt(mid, 0.6);
    else if (k === "out") zoomAt(mid, 1 / 0.6);
    else stepNav(k);
  }));
  // overview: drag the view box to move it, its edges to resize, anywhere else to draw a new one
  const ov = $("#overview");
  const ovPx = (e) => e.clientX - ov.getBoundingClientRect().left;
  const ovT = (px) => clamp(((px - TL.lab) / (TL.ow - TL.lab - 8)) * R.T, 0, R.T);
  const ovMode = (px) => { const a = TL.ox(VIEW[0]), b = TL.ox(VIEW[1]); return Math.abs(px - a) < 8 ? "l" : Math.abs(px - b) < 8 ? "r" : px > a && px < b ? "move" : "new"; };
  ov.onpointermove = (e) => { if (!TL.ovDrag) ov.style.cursor = { l: "ew-resize", r: "ew-resize", move: "grab", new: "crosshair" }[ovMode(ovPx(e))]; };
  ov.onpointerdown = (e) => {
    const px = ovPx(e); if (px < TL.lab) return;
    ov.setPointerCapture(e.pointerId);
    const m = ovMode(px), t0 = ovT(px), v = [...VIEW];
    TL.ovDrag = true; let moved = false;
    ov.onpointermove = (ev) => {
      const p = ovPx(ev), t = ovT(p); moved ||= Math.abs(p - px) > 3;
      if (!moved) return;
      if (m === "move") { ov.style.cursor = "grabbing"; setView(v[0] + (t - t0), v[1] + (t - t0)); }
      else if (m === "l") setView(Math.min(t, v[1] - 0.05), v[1]);
      else if (m === "r") setView(v[0], Math.max(t, v[0] + 0.05));
      else setView(Math.min(t0, t), Math.max(t0, t));
    };
    ov.onpointerup = () => {
      TL.ovDrag = false; ov.onpointerup = null;
      ov.onpointermove = (ev) => { if (!TL.ovDrag) ov.style.cursor = { l: "ew-resize", r: "ew-resize", move: "grab", new: "crosshair" }[ovMode(ovPx(ev))]; };
      if (!moved) { const half = (VIEW[1] - VIEW[0]) / 2; setView(t0 - half, t0 + half); }
    };
  };
  // lanes: drag = pan, shift-drag or drag on the ruler = zoom to a clip, wheel = zoom, double-click = zoom to the span
  const ln = $("#lanes");
  let raf = 0, last = null;
  const hoverAt = (e) => {
    const h = tlHit(e);
    TL.hover = h.px >= TL.lab ? { t: h.t, row: h.row, span: spanAt(h.row, h.t) } : null;
    last = e;
    if (!raf) raf = requestAnimationFrame(() => {
      raf = 0;
      const tp = TL.hover && !TL.drag ? laneTip(TL.hover) : "";
      if (tp) showTip(last, tp); else hideTip();
      drawLanes(); drawOverview(); readout(); drawReplay(TL.hover ? TL.hover.t : playT);
    });
    ln.style.cursor = TL.drag ? (TL.drag.clip ? "col-resize" : "grabbing") : h.py < 20 || e.shiftKey ? "col-resize" : "grab";
  };
  ln.onpointermove = hoverAt;
  ln.onpointerleave = () => { hideTip(); if (TL.drag) return; TL.hover = null; drawLanes(); drawOverview(); readout(); drawReplay(playT); };
  ln.onpointerdown = (e) => {
    const h0 = tlHit(e); if (h0.px < TL.lab || e.button !== 0) return;
    ln.setPointerCapture(e.pointerId);
    const clip = e.shiftKey || h0.py < 20, v = [...VIEW], x0 = e.clientX, perPx = (VIEW[1] - VIEW[0]) / (TL.w - TL.lab - 8);
    TL.drag = { clip, t0: h0.t, t1: h0.t, moved: false };
    const mv = (ev) => {
      TL.drag.moved ||= Math.abs(ev.clientX - x0) > 3;
      if (!TL.drag.moved) return;
      if (clip) { TL.drag.t1 = tlHit(ev).t; drawLanes(); }
      else { const dt = (ev.clientX - x0) * perPx; setView(v[0] - dt, v[1] - dt); }
      hoverAt(ev);
    };
    const up = (ev) => {
      ln.removeEventListener("pointermove", mv); ln.removeEventListener("pointerup", up);
      const d = TL.drag; TL.drag = null;
      if (d.moved && d.clip) { const a = Math.min(d.t0, d.t1), b = Math.max(d.t0, d.t1); if (b - a > 0.02) setView(a, b, true); else drawLanes(); }
      else if (!d.moved) {
        const sp = spanAt(h0.row, h0.t);
        if (h0.row?.kind === "sandboxes" && (R.sbx?.ros ? R.sbx.ros.some((r) => r.base <= h0.t && r.end >= h0.t) : !!R.sbx)) sbxAlive(h0.t);   // the rollouts alive here, in the drilldown's Sandboxes section
        else if (h0.row?.group) { R.srvOpen = !R.srvOpen; drawLanes(); }   // the OpenEnv servers' summary row opens or closes the group
        else if (h0.row?.kind === "envsrv") srvOpen(h0.row.srv.i);   // the OpenEnv server's view
        else if (h0.row?.id === "steps" && sp) zoomTo(sp.t0, sp.t1);
        else if (sp) { TL.pin = TL.pin && TL.pin.t0 === sp.t0 && TL.pin.name === sp.name ? null : { ...sp, lane: h0.row.id }; drawLanes(); readout(); }
        else { TL.pin = null; playT = h0.t; drawReplay(playT); drawOverview(); drawLanes(); readout(); }
      }
      hoverAt(ev);
    };
    ln.addEventListener("pointermove", mv); ln.addEventListener("pointerup", up);
  };
  ln.ondblclick = (e) => { const h = tlHit(e), sp = spanAt(h.row, h.t); if (sp) zoomTo(sp.t0, sp.t1); };
  ln.addEventListener("wheel", (e) => {
    e.preventDefault();
    const { t } = tlHit(e), per = (VIEW[1] - VIEW[0]) / (TL.w - TL.lab - 8);
    if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) panBy((e.deltaX || e.deltaY) * per);
    else zoomAt(t, Math.exp(e.deltaY * 0.0018));
  }, { passive: false });
  // keyboard while the pointer is over the timeline: W/S zoom, A/D pan, 0 = whole run, [ ] = previous / next step
  const card = $("#tlcard");
  card.onpointerenter = () => (TL.keys = true); card.onpointerleave = () => (TL.keys = false);
  addEventListener("keydown", (e) => {
    if (!TL.keys || e.target.closest?.("input,select,textarea")) return;
    const span = VIEW[1] - VIEW[0], mid = TL.hover?.t ?? (VIEW[0] + VIEW[1]) / 2;
    const k = e.key.toLowerCase();
    if (k === "w" || k === "+" || k === "=") zoomAt(mid, 0.7);
    else if (k === "s" || k === "-") zoomAt(mid, 1 / 0.7);
    else if (k === "a" || k === "arrowleft") panBy(-span * 0.2);
    else if (k === "d" || k === "arrowright") panBy(span * 0.2);
    else if (k === "0") setView(0, R.T, true);
    else if (k === "[" || k === "]") stepNav(k === "]" ? "next" : "prev");
    else return;
    e.preventDefault();
  });
  // the system map is collapsed by default; the choice is remembered per browser
  const setMap = (show) => {
    $("#stage").classList.toggle("nomap", !show);
    $("#maptoggle").textContent = (show ? "▾" : "▸") + " System map";
    $("#maptoggle").setAttribute("aria-expanded", String(show));
    $("#layerlbl").textContent = show ? "Layer" : "Timeline resource lanes";
    $('#layers button[data-l="time"]').textContent = show ? "Time" : "GPU util";
    $('#layers button[data-l="gpu"]').hidden = !show;
    try { localStorage.setItem("pm.map", show ? "1" : "0"); } catch (e) {}
    if (show && typeof STATS !== "undefined" && STATS) { updateMap(STATS); drawReplay(playT); }
  };
  let showMap = false;
  try { showMap = localStorage.getItem("pm.map") === "1"; } catch (e) {}
  setMap(showMap);
  $("#maptoggle").onclick = () => setMap($("#stage").classList.contains("nomap"));
  $("#play").onclick = () => {
    playing = !playing;
    $("#play").textContent = playing ? "❚❚ Pause" : "▶ Replay";
    $("#play").setAttribute("aria-pressed", String(playing));
    if (playing) { if (playT == null || playT < W[0] || playT >= W[1]) playT = W[0]; lastFrame = performance.now(); requestAnimationFrame(tick); }
  };
  $("#theme").onclick = () => {
    const cur = document.documentElement.getAttribute("data-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const nx = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", nx);
    try { localStorage.setItem("theme", nx); } catch (e) {}
    CSSV.clear(); refresh();
  };
  matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => { CSSV.clear(); refresh(); });
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { drawOverview(); drawLanes(); if (selNode !== "sandboxes") renderDrill(); else if (innerWidth !== SBV.w) sbxRender(); }, 120); });
}
function tick(now) {
  if (!playing) return;
  const dt = (now - lastFrame) / 1000; lastFrame = now;
  playT += dt * +$("#speed").value;
  if (playT > W[1]) playT = W[0];
  if (playT < VIEW[0] || playT > VIEW[1]) { const span = VIEW[1] - VIEW[0]; VIEW = [clamp(playT - span * 0.1, 0, R.T - span), 0]; VIEW[1] = VIEW[0] + span; }
  drawReplay(playT);
  drawOverview(); drawLanes();
  requestAnimationFrame(tick);
}

