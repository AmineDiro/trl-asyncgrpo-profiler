"""A bundle can come from anyone (`?run=<url>` on a public Space). Rewrite a bundle with sandboxes so its number and
text fields hold HTML (exit codes, pids, ids, counts, names, comms, frames, the run index's numbers), open it in the
real viewer (headless Chromium) and visit every sandbox view: no injected element may appear and no injected handler
may run.

    python sbx_xss_check.py <work dir> <bundle with sandboxes and stacks>
"""
import json, os, socket, subprocess, sys, time, zipfile, zlib
from pathlib import Path
from playwright.sync_api import sync_playwright

W, src = Path(sys.argv[1]), Path(sys.argv[2])
W.mkdir(parents=True, exist_ok=True)
PAY = '<img src=x data-xss=1 onerror="window.__xss=(window.__xss||0)+1"><script data-xss=1>window.__xss=1</script>'


def poison(k, d):
    def put(col, i=0):
        if col in d and len(d[col]) > i:
            d[col][i] = PAY
    if k == "sbcmds":
        for c in ("rc", "pid", "ppid", "name", "u", "t1_hi", "src"):
            put(c)
        put("rc", 1)
    elif k == "sbprocs":
        for c in ("pid", "comm", "rss"):
            put(c)
        if d.get("folded", {}).get("comm"):
            d["folded"]["comm"][0], d["folded"]["count"][0] = PAY, PAY
    elif k == "sbstacks":
        d["frames"] = [PAY + f for f in d["frames"]]
        put("pid")
    elif k == "sandboxes":
        for c in ("sb", "ro", "clk_n", "stk_rate", "n_cmd", "n_proc", "n_cmd_failed", "level", "backend", "why", "stk_skip"):
            put(c)
        put("stk_n", 1)
    elif k == "rollouts":
        put("g")
        if d.get("sb"):
            d["sb"][1] = [PAY]
        # per model call: tokens and HTTP status, on every rollout
        for col in ("gen_tok", "gen_st"):
            if col in d:
                d[col] = [[PAY] * len(v) for v in d[col]]
    elif k == "envsrv":  # the OpenEnv servers: every number and name, the first stall and CPU sample of each
        for s in d["servers"]:
            s.update(name=PAY, key=PAY, i=PAY if s["i"] else s["i"], host=PAY, pid=PAY, caps={"MAX_CONCURRENT_ENVS": PAY, "OPENENV_HARBOR_MAX_SANDBOX_STARTS": PAY},
                     trials=PAY, sandboxes=PAY, model_calls=PAY, span_s=PAY, lag_max_s=PAY)  # fmt: skip
            s["lag"] = [[PAY, PAY]] + s["lag"]
            s["cpu"] = [[PAY, 1, PAY]] + s["cpu"]
            if s.get("stacks"):
                s["stacks"].update(how=PAY, why=PAY, window=[PAY, PAY])
    elif k == "tools":
        for a in d["attrs"]:
            if a.get("src") == "sandbox":
                a.update(rc=PAY, in_ms=PAY, phase=PAY if a.get("phase") == "download" else a.get("phase"))
        d["names"] = [n + PAY if n.startswith("exec") else n for n in d["names"]]
    return d


out = W / "xss.agprof"
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zo:
    m = json.loads(zi.read("manifest.json"))
    paths = {p: k for k, p in (m.get("extras") or {}).items()}
    for it in zi.infolist():
        data = zi.read(it.filename)
        if it.filename in paths:
            data = json.dumps(poison(paths[it.filename], json.loads(data))).encode()
        elif it.filename.startswith("flames/envsrv_"):  # an OpenEnv server's loop-thread flame
            f = json.loads(data)
            f.update(thread=PAY, rate_hz=PAY, idle_samples=PAY, window=[PAY, PAY])
            f["stacks"] = {PAY + k: v for k, v in f["stacks"].items()}
            data = json.dumps(f).encode()
        elif it.filename == "manifest.json":
            m["summary"].update(steps=PAY, wall_s=PAY, sandboxes=PAY)
            sb = m["meta"].setdefault("summary", {}).setdefault("sandbox", {})
            sb.update(caps={"MAX_CONCURRENT_ENVS": PAY, "OPENENV_HARBOR_MAX_SANDBOX_STARTS": PAY}, caps_by={"MAX_CONCURRENT_ENVS": [PAY, 4], "OPENENV_HARBOR_MAX_SANDBOX_STARTS": [4, PAY]},
                      slow=[x + PAY for x in (sb.get("slow") or ["x"])])  # fmt: skip
            m["capture"] = dict(m.get("capture") or {}, hook_errors=PAY)
            data = json.dumps(m).encode()
        zo.writestr(it, data)

PORT = 20000 + (int(os.environ.get("SLURM_JOB_ID") or os.getpid()) * 7 + zlib.crc32(str(W).encode())) % 20000
srv = subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "view", str(out), "--port", str(PORT), "--no-browser"])
for _ in range(240):
    try:
        socket.create_connection(("127.0.0.1", PORT), timeout=1).close()
        break
    except OSError:
        time.sleep(0.5)
bad = []
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=str(next(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-1187/*/headless_shell"))))
        page = b.new_page(viewport={"width": 1500, "height": 1100})
        page.on("pageerror", lambda e: bad.append(f"page error: {e}"))
        page.goto(f"http://127.0.0.1:{PORT}/")
        page.wait_for_function("(window.AGPROF_SHOWN || 0) >= 1", timeout=60000)
        page.wait_for_timeout(600)
        seen = lambda: page.evaluate("document.querySelectorAll('[data-xss]').length + (window.__xss || 0)")  # noqa: E731
        steps = [
            ("the run, its timeline and the run index", "select(R.trainers[0] || 'rollout')"),
            ("the Tools tab", "select('rollout'); DRILL.tab = 'tools'; renderDrill()"),
            ("the drilldown's Sandboxes section", "sbxShow('all'); document.querySelectorAll('#d-pane details').forEach((d) => (d.open = true))"),
            ("the lane tip", "document.querySelector('#tip').innerHTML = sandboxLaneTip((c, t, b) => t + b, R.sbx.ros[0]?.t0 ?? 1)"),
            ("every rollout, every row's detail and tip", """(() => { for (const r of R.sbx.ros) { if (r.id == null) continue; sbxOpen(r.id);
                for (const row of SBV.allRows) { if (!row.sel) continue; SBV.sel = row; sbxWaterfall(); sbxDetail();
                  document.querySelector('#tip').innerHTML = sbRowTip(row); } } })()"""),
            ("every rollout's headline split, turn track, turn by turn, and every track item's detail and hover card", """(() => { for (const r of R.sbx.ros) { if (r.id == null) continue; sbxOpen(r.id);
                for (const tz of ['agent', 'all']) { SBV.tz = tz; sbxTrack(); }
                for (const it of SBV.track ? SBV.track.seq : []) { sbxPick(it); document.querySelector('#tip').innerHTML = sbTrackTip(it); } } })()"""),
            ("every rollout turn by turn, every turn in the side panel, with every step's hover card", """(() => { for (const r of R.sbx.ros) { if (r.id == null) continue; sbxOpen(r.id);
                sbxTurns(); for (let q = 0; q < (SBV.blocks || []).length; q++) sbxTurnSet(q);
                for (const b of SBV.blocks || []) for (const ln of b.lines) document.querySelector('#tip').innerHTML = ln.kind === 'own' ? sbOwnTip(ln) : sbTrackTip(ln.it); } })()"""),
            ("every rollout's waterfall at phone width", """(() => { for (const r of R.sbx.ros) { if (r.id == null) continue; sbxOpen(r.id);
                document.querySelector('#sbw').style.width = '380px'; sbxWaterfall(); } })()"""),
            ("the OpenEnv servers' lanes open, and their tips", """(() => { R.srvOpen = true; drawLanes(); for (const r of TL.rows.filter((r) => r.kind === 'envsrv'))
                for (const t of [r.srv.lag[0]?.[0] ?? 1, 5, 50]) document.querySelector('#tip').innerHTML = srvLaneTip((c, h, b, f) => h + b + (f || ''), r, t); })()"""),
            ("the OpenEnv servers' table", "SRVV.cur = null; select('envsrv'); DRILL.tab = 'all'; renderDrill()"),
            ("every OpenEnv server's event loop and CPU stacks", """(() => { for (const s of R.srv) { srvOpen(s.i); DRILL.tab = 'loop'; renderDrill(); DRILL.tab = 'cpu:' + s.key; renderDrill(); } })()"""),
            ("the sandboxes lane's caps, its legend, tip and chip", "drawLanes(); document.querySelector('#tip').innerHTML = sandboxLaneTip((c, t, b) => t + b, 1) + sbLaneLegend() + sbxCapNote()"),
            ("the pinned rollout's strip on the sandboxes lane and its tip", """(() => { for (const r of R.sbx.ros) { if (r.id == null) continue; TOOLS.pin = { tq: r.base, t0: r.t0, t1: r.end, ro: r.id };
                drawLanes(); for (const it of (sbTrack(r) || { seq: [] }).seq) document.querySelector('#tip').innerHTML = sandboxLaneTip((c, t, b) => t + b, (it.t0 + it.t1) / 2); } })()"""),
        ]
        for what, js in steps:
            page.evaluate(js)
            page.wait_for_timeout(300)
            n = seen()
            print(("ok  " if not n else "FAIL") + f" {what}: {n} injected element(s) or handler run(s)")
            if n:
                bad.append(what)
        n = page.evaluate("R.sbx.ros.length")
        print(f"     {n} rollouts visited")
        if not n:
            bad.append("no rollout to visit")
        poisoned = page.evaluate("R.rollouts.gen_st ? R.rollouts.gen_st.some((v) => v.length) : null")
        print(f"     model call statuses poisoned: {poisoned}")
        if poisoned is False:
            bad.append("no model call status to poison")
        b.close()
finally:
    srv.terminate()
print("xss check:", "FAIL " + "; ".join(bad) if bad else "ok")
sys.exit(1 if bad else 0)
