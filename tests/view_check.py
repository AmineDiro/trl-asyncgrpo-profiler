"""Open bundles in the real viewer (headless Chromium), click through every panel, fail on any console error.

    python view_check.py <shots_dir> <bundle_or_dir> [<bundle_or_dir> ...]

Starts `agprof view` on the paths, loads the first run, exercises layers, drilldown tabs, findings and the timeline,
then adds the first bundle through the file picker (the drag-and-drop path) and checks it comes back as a local run.
"""
import os, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
paths = sys.argv[2:]
first = next(str(p) for a in paths for p in ([Path(a)] if a.endswith(".agprof") else sorted(Path(a).rglob("*.agprof"))))
PORT = 8765
srv = subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "view", *paths, "--port", str(PORT), "--no-browser"])
time.sleep(2)
errors = []
ready = "window.AGPROF_READY === true"
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=str(next(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-1187/*/headless_shell"))))
        for scheme in ["light", "dark"]:
            page = b.new_page(viewport={"width": 1500, "height": 1000}, color_scheme=scheme)
            page.on("console", lambda m: errors.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: errors.append(f"[pageerror] {e}"))
            page.goto(f"http://127.0.0.1:{PORT}/"); page.wait_for_function(ready, timeout=60000); page.wait_for_timeout(800)
            page.screenshot(path=str(out / f"{scheme}-full.png"), full_page=True)
            if scheme == "light":
                print("timing", page.evaluate("AG.timing.marks"))
                print("runs in index", page.locator("#runs tbody tr").count(), "| capture note:", page.locator("#capnote").inner_text() if page.locator("#capnote").is_visible() else "none")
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
                # the drop path: same code as drag and drop, through the file input
                page.set_input_files("#addfile", first)
                page.wait_for_url("**run=local**", timeout=60000); page.wait_for_function(ready, timeout=60000); page.wait_for_timeout(600)
                n_local = page.locator("#runs .forget").count()
                print("local runs after adding a file:", n_local, "| url:", page.url)
                if n_local != 1: errors.append("dropped bundle did not come back as a local run")
                page.screenshot(path=str(out / "local-run.png"))
                page.reload(); page.wait_for_function(ready, timeout=60000)
                if page.locator("#runs .forget").count() != 1: errors.append("local run did not survive a reload")
                page.locator("#runs .forget").first.click(); page.wait_for_function(ready, timeout=60000)
                if page.locator("#runs .forget").count() != 0: errors.append("forget did not remove the local run")
            page.close()
        b.close()
finally:
    srv.terminate()
print(f"console issues: {len(errors)}")
for e in errors[:30]: print("  ", e)
sys.exit(1 if errors else 0)
