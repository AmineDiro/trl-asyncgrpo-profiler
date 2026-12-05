"""Open bundles in the real viewer (headless Chromium), click through every panel, fail on any console error.

    python view_check.py <shots_dir> <agprof view arguments: bundles, directories, --repo USER/NAME>

Starts `agprof view` with the arguments, loads the first run, exercises layers, drilldown tabs, findings and the
timeline, switches runs, then adds a bundle through the file picker (the code path drag and drop uses) and checks it
is listed as a local run, survives a reload and can be forgotten.

Environment: ADD_FILE = bundle for the file-picker test (default: the first bundle among the arguments, skipped if
none); EXPECT = JSON {"label", "tag", "finding", "intro"} of texts the page must show for the first run.
"""
import json, os, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
paths = sys.argv[2:]
local = [str(p) for a in paths if not a.startswith("--") and os.path.exists(a) for p in ([Path(a)] if a.endswith(".agprof") else sorted(Path(a).rglob("*.agprof")))]
first = os.environ.get("ADD_FILE") or (local[0] if local else None)
expect = json.loads(os.environ.get("EXPECT", "{}"))
PORT = 40000 + int(os.environ.get("SLURM_JOB_ID") or 0) % 20000  # jobs sharing a node do not collide
srv = subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "view", *paths, "--port", str(PORT), "--no-browser"])
import socket
for _ in range(240):
    try: socket.create_connection(("127.0.0.1", PORT), timeout=1).close(); break
    except OSError: time.sleep(0.5)
errors = []
shown = lambda n: f"(window.AGPROF_SHOWN || 0) >= {n}"
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=str(next(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-1187/*/headless_shell"))))
        for scheme in ["light", "dark"]:
            page = b.new_page(viewport={"width": 1500, "height": 1000}, color_scheme=scheme)
            page.on("console", lambda m: errors.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: errors.append(f"[pageerror] {e}"))
            page.goto(f"http://127.0.0.1:{PORT}/"); page.wait_for_function(shown(1), timeout=60000); page.wait_for_timeout(800)
            page.screenshot(path=str(out / f"{scheme}-full.png"), full_page=True)
            if scheme == "light":
                print("timing", page.evaluate("window.__timing"))
                n_runs = page.locator("#runs tbody tr").count()
                print("runs in index", n_runs, "| header:", page.locator("#lede").inner_text()[:200].replace("\n", " "))
                text = page.locator("body").inner_text()
                for what, want in expect.items():
                    ok = want in text
                    print(f"page shows {what} {want!r}: {ok}")
                    if not ok: errors.append(f"{what} {want!r} is not on the page")
                print("capture note:", page.locator("#capnote").inner_text() if page.locator("#capnote").is_visible() else "none")
                if page.evaluate("R.trainers.length > 0 && R.steps.length === 0"):   # a run with a trainer and no step still shows what it has
                    ns = page.evaluate("""(() => { select('trainer_r0'); DRILL.tab = 'steps'; renderDrill(); const row = document.querySelector('#runs tr.cur');
                      return { cell: row?.querySelector('td.nostep')?.innerText || null, filled: [...(row?.querySelectorAll('td .mv span') || [])].map((s) => s.innerText),
                        lede: document.querySelector('#lede').innerText, pane: document.querySelector('#d-pane').innerText, lanes: TL.rows.map((r) => r.id),
                        roRun: !!R.roRun || !!R.series.queue?.in_flight?.some((v) => v != null) }; })()""")
                    print("no-step run:", ns["cell"], "| row:", ns["filled"], "| lanes:", ns["lanes"])
                    for ok, what in [(ns["cell"] and ns["cell"].startswith("no steps"), "the run table has one 'no steps' cell across the step columns"),
                                     (ns["filled"][:2] != ["–", "–"], "the run table shows the trainer's state from its lanes"),
                                     ("No optimizer step" in ns["lede"], "the header says no optimizer step happened"),
                                     ("No optimizer step" in ns["pane"], "Per step says there is no step"),
                                     (ns["roRun"] and "rollout" in ns["lanes"], "the rollouts running lane has data")]:
                        if not ok: errors.append(f"no-step run: {what} ({ns})"[:400])
                page.click("#maptoggle"); page.wait_for_timeout(400)
                for l in ["blocking", "waste", "cpu", "gpu", "mem", "net"]:
                    page.click(f'#layers button[data-l="{l}"]'); page.wait_for_timeout(300)
                    page.locator("#stage").screenshot(path=str(out / f"map-{l}.png"))
                page.click('#layers button[data-l="time"]')
                for node in ["vllm_0", "rollout", "queue", "trainer_r0"]:
                    page.evaluate(f"select('{node}')"); page.wait_for_timeout(300)
                    for i in range(page.locator("#d-tabs button").count()):
                        page.locator("#d-tabs button").nth(i).click(); page.wait_for_timeout(400)
                        page.locator("#drill").screenshot(path=str(out / f"drill-{node}-{i}.png"))
                for i in range(page.locator("#d-pick button").count()):
                    page.locator("#d-pick button").nth(i).click(); page.wait_for_timeout(300)
                if page.locator('#d-pick button[data-n="__gpu"]').count():   # GPU kernels: model map, metric switch, a layer open
                    page.locator('#d-pick button[data-n="__gpu"]').click(); page.wait_for_timeout(400)
                    for m in ("forward", "recompute", "backward", "total"):
                        page.locator(f'#km-metric button[data-m="{m}"]').click(); page.wait_for_timeout(150)
                    page.locator(".kb.lay").nth(5).click(); page.wait_for_timeout(400)
                    page.locator(".kb.lay").nth(9).hover(); page.wait_for_timeout(200)
                    page.locator("#drill .klay").screenshot(path=str(out / "kernels-map.png"))
                    page.locator("#km-next").click(); page.wait_for_timeout(250); page.locator("#km-prev").click(); page.wait_for_timeout(250)
                    print("model map: layer open:", page.locator(".kdetail h4").first.inner_text(), "| submodule blocks:", page.locator(".kmods .km").count())
                    page.locator("#km-close").click(); page.wait_for_timeout(200); page.mouse.move(0, 0)
                for i in range(page.locator("#rank button").count()):
                    page.locator("#rank button").nth(i).click(); page.wait_for_timeout(700)
                    page.locator("#drill").screenshot(path=str(out / f"find-{i}-drill.png"))
                page.evaluate("document.querySelector('#tlcard').scrollIntoView({block:'start'})"); page.wait_for_timeout(300)
                bb = page.locator("#lanes").bounding_box(); cb = page.locator("#tlcard").bounding_box()
                clip = dict(x=cb["x"], y=cb["y"], width=cb["width"], height=min(cb["height"], 1000 - cb["y"]))
                y = bb["y"] + 60; page.mouse.move(bb["x"] + bb["width"] * 0.45, y); page.wait_for_timeout(300)
                page.screenshot(clip=clip, path=str(out / "tl-hover.png"))
                for _ in range(6): page.mouse.wheel(0, -200); page.wait_for_timeout(60)
                page.wait_for_timeout(400); page.screenshot(clip=clip, path=str(out / "tl-zoom.png"))
                k = 1
                # switching runs happens in place: the page must not reload (a reload loses a private Space's token)
                page.evaluate("window.__noreload = 1")
                for i in range(n_runs):
                    if "cur" in (page.locator("#runs tbody tr").nth(i).get_attribute("class") or ""): continue   # the page opens on the newest run with steps, not always the first row
                    page.locator("#runs tbody tr").nth(i).click(); k += 1
                    page.wait_for_function(shown(k), timeout=60000); page.wait_for_timeout(500)
                    print("switched to", page.evaluate("R.meta.name"), page.evaluate("window.__timing"))
                    page.screenshot(path=str(out / f"switch-{i}.png"), full_page=True)
                # the drop path: same code as drag and drop, through the file input
                if first is None: page.close(); continue
                page.set_input_files("#addfile", first); k += 1
                page.wait_for_function(shown(k), timeout=60000); page.wait_for_timeout(600)
                print("local runs after adding a file:", page.locator("#runs .forget").count(), "| url:", page.url)
                if page.locator("#runs .forget").count() != 1: errors.append("added bundle is not listed as a local run")
                if page.evaluate("window.__noreload") != 1: errors.append("the page reloaded while switching or adding runs")
                page.screenshot(path=str(out / "local-run.png"))
                page.reload(); page.wait_for_function(shown(1), timeout=60000)
                if page.locator("#runs .forget").count() != 1: errors.append("local run did not survive a reload")
                print("after reload, current run:", page.evaluate("CURRENT"))
                page.locator("#runs .forget").first.click(); page.wait_for_timeout(1500)
                if page.locator("#runs .forget").count() != 0: errors.append("forget did not take the local run off the list")
            page.close()
        b.close()
finally:
    srv.terminate()
print(f"console issues: {len(errors)}")
for e in errors[:30]: print("  ", e)
sys.exit(1 if errors else 0)
