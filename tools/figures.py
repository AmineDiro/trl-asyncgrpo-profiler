"""Regenerate figures/*.png for the README and docs/GUIDE.md from real bundles, in headless Chromium.

    python tools/figures.py <out_dir> <bundle> [<bundle> ...]      (the first bundle by date is the one shown)

Fixed viewport, dark theme, each image cropped to one element. Text is rendered at device scale 2; an image that
would be over the size limit is taken at 1.5 or 1 instead. Fails if the page logs a console error or warning, so
figures cannot be regenerated from a broken viewer.
"""
import os, shutil, socket, subprocess, sys, tempfile, time
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
BUNDLES = sys.argv[2:]
PORT, LIMIT = 8766, 900_000
VIEWPORT = {"width": 1280, "height": 900}
errors = []


def take(page, tmp):
    def el(name, sel, max_h=None):
        loc = page.locator(sel)
        loc.evaluate("e => e.scrollIntoView({block: 'start'})"); page.wait_for_timeout(250)
        if max_h is None:
            loc.screenshot(path=str(tmp / name))
        else:  # tall panes: the top of the element only
            b = loc.bounding_box()
            page.screenshot(path=str(tmp / name), clip=dict(x=b["x"], y=b["y"], width=b["width"], height=min(b["height"], max_h)))

    def drill(node, tab=None):
        page.evaluate(f"select('{node}')"); page.wait_for_timeout(250)
        if tab:
            page.locator("#d-tabs button", has_text=tab).first.click(); page.wait_for_timeout(450)
        page.mouse.move(0, 0)

    page.evaluate("window.scrollTo(0, 0)"); page.wait_for_timeout(200)
    stage = page.locator("#stage").bounding_box()
    page.screenshot(path=str(tmp / "overview.png"), full_page=True, clip=dict(x=0, y=0, width=VIEWPORT["width"], height=stage["y"] + stage["height"] + 12))
    el("runs.png", "#runscard"); el("budget.png", "#budcard"); el("findings.png", "#stage")
    el("timeline.png", "#tlcard")
    # the README's main image: the timeline zoomed to a few steps, so stages and lanes are readable
    page.evaluate("(() => { const a = R.steps.find((s) => s.step === 20), b = R.steps.find((s) => s.step === 26); zoomTo(a.t0, b.t1); })()"); page.wait_for_timeout(700); page.mouse.move(0, 0)
    el("timeline-hero.png", "#tlcard")
    page.evaluate("setView(...steadyWindow(), true)"); page.wait_for_timeout(500)
    drill("trainer_r0", "Wall-time flame"); el("drill-wall.png", "#drill")
    drill("trainer_r0", "Per step"); el("drill-steps.png", "#drill")
    page.locator('#d-pick button[data-n="__gpu"]').click(); page.wait_for_timeout(500); page.mouse.move(0, 0)
    el("kernels.png", "#drill", 760)
    page.locator(".kb.lay").nth(5).click(); page.wait_for_timeout(700); page.mouse.move(0, 0)   # open one layer of the model map
    el("kernels-map.png", "#drill .klay", 1250)
    page.locator("#km-close").click(); page.wait_for_timeout(300)
    page.locator("#drill .klay table.klt").first.evaluate("e => e.previousElementSibling.previousElementSibling.scrollIntoView({block: 'start'})"); page.wait_for_timeout(250)
    b = page.locator("#drill .klay table.klt").first.bounding_box(); k = page.locator("#drill .klay").bounding_box()
    page.screenshot(path=str(tmp / "kernels-layers.png"), clip=dict(x=k["x"], y=b["y"] - 60, width=k["width"], height=min(1300, k["y"] + k["height"] - b["y"] + 60)))
    drill("trainer_r0", "CPU stacks"); el("drill-cpu-trainer.png", "#drill", 1100)
    drill("trainer_r0", "Resources"); el("drill-resources.png", "#drill", 900)
    drill("vllm_0", "CPU: api"); el("drilldown-cpu.png", "#drill", 1000)
    drill("vllm_0", "Load"); el("drill-load.png", "#drill", 900)
    drill("rollout", "Requests"); el("drill-requests.png", "#drill")
    drill("queue"); el("drill-queue.png", "#drill")
    drill("sync", "Per step"); el("drill-sync.png", "#drill")
    drill("system"); el("drill-system.png", "#drill")
    drill("trainer_r0")
    page.set_viewport_size({"width": 1560, "height": 900}); page.wait_for_timeout(400)   # the map needs the width, or its right column is cut
    page.click("#maptoggle"); page.wait_for_timeout(500)
    for layer, name in [("time", "map.png"), ("blocking", "map-blocking.png"), ("waste", "map-waste.png"), ("gpu", "map-gpu.png")]:
        page.click(f'#layers button[data-l="{layer}"]'); page.wait_for_timeout(400); page.mouse.move(0, 0)
        el(name, "#mapcard")


srv = subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "view", *BUNDLES, "--port", str(PORT), "--no-browser"], stdout=subprocess.DEVNULL)
for _ in range(120):
    try: socket.create_connection(("127.0.0.1", PORT), timeout=1).close(); break
    except OSError: time.sleep(0.5)
work = Path(tempfile.mkdtemp())
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=str(next(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-1187/*/headless_shell"))))
        for scale in (2, 1.5, 1):
            ctx = b.new_context(viewport=VIEWPORT, device_scale_factor=scale, color_scheme="dark")
            # the viewer takes its theme from localStorage at boot; set it before any script runs so canvases draw dark too
            ctx.add_init_script("try { localStorage.setItem('theme', 'dark'); document.documentElement && document.documentElement.setAttribute('data-theme', 'dark'); } catch (e) {}")
            page = ctx.new_page()
            page.on("console", lambda m: errors.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: errors.append(f"[pageerror] {e}"))
            page.goto(f"http://127.0.0.1:{PORT}/"); page.wait_for_function("(window.AGPROF_SHOWN || 0) >= 1", timeout=60000)
            page.evaluate("document.fonts.ready"); page.wait_for_timeout(800)
            if page.evaluate("document.documentElement.getAttribute('data-theme')") != "dark": errors.append("the page is not in the dark theme")
            tmp = work / str(scale); tmp.mkdir()
            take(page, tmp)
            ctx.close()
        b.close()
finally:
    srv.terminate()
if errors:
    print(f"console issues: {len(errors)}; figures not written"); [print("  ", e) for e in errors[:20]]; sys.exit(1)
for f in sorted((work / "2").glob("*.png")):
    for scale in ("2", "1.5", "1"):
        src = work / scale / f.name
        if src.stat().st_size <= LIMIT or scale == "1":
            shutil.copy(src, OUT / f.name); print(f"{f.name}: {src.stat().st_size // 1000} KB at scale {scale}"); break
shutil.rmtree(work)
