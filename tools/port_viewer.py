"""Re-sync the viewer from the prototype's page and apply the library's changes on top: bundle loading, local files,
capture notes. reader.js is the library's own and is left alone.

    python tools/port_viewer.py /path/to/asyncgrpo-profile-map/app
"""
import os
import shutil
import sys

APP = sys.argv[1]
DST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "trl_asyncgrpo_profile", "viewer")
for f in os.listdir(APP):
    if f.endswith(".js") or f == "index.html":
        shutil.copy(os.path.join(APP, f), os.path.join(DST, f))
os.chdir(DST)


def sub(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80])
    return s.replace(a, b)


s = open("story.js").read()
i = s.index("// ---------------------------------------------------------------- boot")
s = s[:i] + r'''// ---------------------------------------------------------------- boot
// Runs come from three places: index.json next to the page (agprof view, or a deployed folder), .agprof files dropped
// on the page (kept in the browser's private storage when it allows, so they are still listed after a reload), and
// ?run=<url of a .agprof>. Switching runs never reloads the page.
let ALLRUNS = [], WIRED = false, LOADSEQ = 0, CURRENT = null;
const BUNDLES = new Map();    // file -> opened bundle
const RUNCACHE = new Map();   // file -> run object, kept untouched: prep() adds to its copy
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
  for (const id of ["runscard", "budcard", "stage", "tlcard", "aboutcard"]) $("#" + id).hidden = true;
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
  let file = params.get("run") || ALLRUNS[0]?.file;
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
    RUNCACHE.set(file, await AG.materialize(BUNDLES.get(file)));
  }
  const run = structuredClone(RUNCACHE.get(file));
  if (seq !== LOADSEQ) return;   // another run was clicked meanwhile
  const t1 = performance.now();
  playing = false; playT = null; selNode = null; STATS = null; DRILL.tab = null; BUD.zoom = null; MW.clear();
  TL.pin = null; TL.hover = null; TL.drag = null;
  prep(run);
  R.causeSeg = buildCauseSeg();
  R.hot = {};
  for (const k of Object.keys(R.flames || {})) R.hot[k] = hotFrame(k);
  $("#loading").hidden = true;
  for (const id of ["budcard", "stage", "tlcard", "aboutcard"]) $("#" + id).hidden = false;
  renderHeader();
  buildMap();
  readout();
  if (!WIRED) { wire(); WIRED = true; }
  const [a, b] = steadyWindow();
  W = [a, b]; VIEW = [a, b];
  $("#winlabel").textContent = `map shows ${fmtS(a)} → ${fmtS(b)} (${fmtS(b - a)})`;
  refresh();
  select(R.trainers[0]);
  renderCapture(run.meta.capture_status, run.meta.load_problems);
  CURRENT = file;
  window.__timing = { file, load_ms: Math.round(t1 - t0), render_ms: Math.round(performance.now() - t1), marks: AG.timing.marks.slice() };
  window.AGPROF_SHOWN = (window.AGPROF_SHOWN || 0) + 1;
  try { const u = new URL(location.href); u.searchParams.set("run", file); history.replaceState(null, "", u); } catch (e) {}
}
// what was not captured, and why: an interrupted run, a hook that did not attach, a section that failed to load
function renderCapture(c, problems) {
  const out = [];
  if (c?.complete === false) out.push("This run was interrupted: the capture ends where the data ends.");
  for (const [k, v] of Object.entries(c?.hooks || {})) if (!String(v).startsWith("off")) out.push(`Hook <code>${esc(k)}</code> did not attach (${esc(v)}), so what depends on it is missing.`);
  if (c?.hook_errors) out.push(`${c.hook_errors} record(s) were lost to errors inside the hooks.`);
  for (const [k, v] of Object.entries(c?.collectors?.flames || {})) if (v && v.ok === false) out.push(`CPU stacks for <code>${esc(k)}</code> not captured: ${esc(String(v.log || "no output from py-spy")).slice(-200)}`);
  for (const [k, v] of Object.entries(c?.build_problems || {})) out.push(`Section <code>${esc(k)}</code> failed to build: ${esc(v)}`);
  for (const p of problems || []) out.push(`Could not load ${esc(p)}`);
  const el = $("#capnote");
  el.hidden = !out.length;
  el.innerHTML = out.map((x) => `<div>${x}</div>`).join("");
}
boot().catch(fail);
'''
s = sub(s, '''`<tr data-f="${esc(r.file)}" class="${r.file === cur ? "cur" : ""}"><td class="rn"><b>${esc(r.label)}''',
        '''`<tr data-f="${esc(r.file)}" class="${r.file === cur ? "cur" : ""}"><td class="rn"><b>${esc(r.label)}${r.local ? `<span class="tag">${r.kept ? "local" : "local, this session only"}</span><button class="forget" data-n="${esc(r.file.slice(6))}" title="Take this file off the list (and out of the browser's storage)">forget</button>` : ""}''')
s = sub(s, '''  $$("#runs tbody tr").forEach((tr) =>''', '''  $$("#runs .forget").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); forget(b.dataset.n).catch(fail); }));
  $$("#runs tbody tr").forEach((tr) =>''')
s = sub(s, '''showRun(tr.dataset.f).catch((e) => { $("#loading").textContent = "Failed to load run: " + e.message; console.error(e); }); }));''', '''showRun(tr.dataset.f).catch(fail); }));''')
open("story.js", "w").write(s)

h = open("index.html").read()
h = sub(h, '<script src="core.js"></script>', '<script src="reader.js"></script>\n<script src="core.js"></script>')
h = sub(h, '''        <select id="runsel" aria-label="Run" hidden></select>''', '''        <select id="runsel" aria-label="Run" hidden></select>
        <label class="addbtn" title="Open .agprof bundles from your disk. They are read in the browser and not uploaded.">Add .agprof<input type="file" id="addfile" accept=".agprof" multiple hidden></label>''')
h = sub(h, '''  <div id="loading">Loading run…</div>''', '''  <div id="loading">Loading run…</div>
  <div id="capnote" hidden></div>
  <div id="dropzone" hidden><div>Drop .agprof files to open them<br><span>read in your browser, not uploaded</span></div></div>''')
h = sub(h, "/* run index */", '''.addbtn { border: 1px solid var(--line); border-radius: 9px; padding: 6px 12px; font-size: 13px; cursor: pointer; }
.addbtn:hover { border-color: var(--ink); }
#capnote { margin: 12px 0; padding: 10px 12px; border-left: 3px solid var(--c-wait); background: var(--soft); border-radius: 4px; font-size: 13px; line-height: 1.6; }
#dropzone { position: fixed; inset: 0; z-index: 50; display: grid; place-items: center; background: color-mix(in srgb, var(--soft) 85%, transparent); }
#dropzone[hidden] { display: none; }
#dropzone > div { border: 2px dashed var(--ink); border-radius: 16px; padding: 40px 60px; font-size: 20px; text-align: center; }
#dropzone span { font-size: 13px; color: var(--muted); }
#runs .forget { margin-left: 8px; font-size: 11px; padding: 1px 6px; }
/* run index */''')
h = sub(h, "py-spy (CPU stacks) and torch.profiler (GPU kernels, rank 0).</p>",
        'py-spy (CPU stacks) and torch.profiler (GPU kernels, rank 0). <a href="https://github.com/AmineDiro/trl-asyncgrpo-profiler/blob/main/docs/GUIDE.md" target="_blank" rel="noopener">How to read this page</a>.</p>')
open("index.html", "w").write(h)
print("viewer synced from", APP)
