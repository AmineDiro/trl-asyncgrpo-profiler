"""Regenerate figures/tools-*.png (tool calls lane and the Tools drilldown) from a real bundle that has tool calls.

    python tools/figures_tools.py <out_dir> <bundle>

Same rules as figures.py: fixed viewport, dark theme, fails on any console error or warning.
"""
import socket, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PORT = 8768
srv = subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "view", sys.argv[2], "--port", str(PORT), "--no-browser"])
for _ in range(240):
    try: socket.create_connection(("127.0.0.1", PORT), timeout=1).close(); break
    except OSError: time.sleep(0.5)
errors = []
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=str(next(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-1187/*/headless_shell"))))
        ctx = b.new_context(viewport={"width": 1280, "height": 900}, device_scale_factor=1.5, color_scheme="dark")
        ctx.add_init_script("try { localStorage.setItem('theme', 'dark'); document.documentElement && document.documentElement.setAttribute('data-theme', 'dark'); } catch (e) {}")
        page = ctx.new_page()
        page.on("console", lambda m: errors.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: errors.append(f"[pageerror] {e}"))
        page.goto(f"http://127.0.0.1:{PORT}/"); page.wait_for_function("(window.AGPROF_SHOWN || 0) >= 1", timeout=90000); page.wait_for_timeout(800)

        def shot(name, sel="#drill", max_h=None):
            loc = page.locator(sel)
            loc.evaluate("e => e.scrollIntoView({block: 'start'})"); page.wait_for_timeout(250)
            bb = loc.bounding_box()
            page.screenshot(path=str(OUT / name), clip=dict(x=bb["x"], y=bb["y"], width=bb["width"], height=min(bb["height"], max_h or bb["height"])))

        # the lane, with its hover card at the moment most calls wait
        page.evaluate("document.querySelector('#tlcard').scrollIntoView({block:'start'})"); page.wait_for_timeout(300)
        pos = page.evaluate("""(() => { const r = TL.rows.find(r => r.id === 'tools'), w = R.series.tools.waiting; let k = 0; for (let i = 0; i < w.length; i++) if ((w[i] || 0) > (w[k] || 0) && R.st[i] >= VIEW[0] && R.st[i] <= VIEW[1]) k = i;
            const bb = document.querySelector('#lanes').getBoundingClientRect(); return { x: bb.left + TL.x(R.st[k]), y: bb.top + r.y + r.h * 0.6 }; })()""")
        page.mouse.move(pos["x"], pos["y"]); page.wait_for_timeout(400)
        cb = page.locator("#tlcard").bounding_box()
        page.screenshot(path=str(OUT / "tools-lane.png"), clip=dict(x=cb["x"], y=cb["y"], width=cb["width"], height=min(cb["height"], 760)))
        page.mouse.move(0, 0)
        page.evaluate("select('rollout')"); page.wait_for_timeout(300)
        page.locator("#d-tabs button", has_text="Tools").first.click(); page.wait_for_timeout(500)
        sub = lambda k: (page.click(f'#tool-sub button[data-k="{k}"]'), page.wait_for_timeout(700))
        sub("overview"); shot("tools-overview.png", max_h=560)
        shot("tools-slots.png", "#tool-slots")
        page.locator("#tool-waits button[data-i]").first.click(); page.wait_for_timeout(900)
        cv = page.locator("#sv-c").bounding_box()
        page.mouse.move(cv["x"] + cv["width"] * 0.5, cv["y"] + 110 + 26 + 16 * 3 + 8); page.wait_for_timeout(300)
        bb = page.locator("#tool-slots").bounding_box()
        page.screenshot(path=str(OUT / "tools-slots-stall.png"), clip=dict(x=bb["x"], y=bb["y"], width=bb["width"], height=bb["height"] + 10))
        page.mouse.move(0, 0)
        shot("tools-waits.png", "#tool-waits")
        sub("flame")
        c = page.locator("#tool-pane canvas.flame").bounding_box()
        page.mouse.move(c["x"] + c["width"] * 0.25, c["y"] + 48); page.wait_for_timeout(300); shot("tools-flame.png")
        page.mouse.move(0, 0)
        sub("cpu"); shot("tools-cpu.png", max_h=900)
        if page.locator('#tool-pane button[data-key]').count() > 1:
            page.locator('#tool-pane button[data-key]', has_text="Python").first.click(); page.wait_for_timeout(500); shot("tools-cpu-python.png", max_h=900)
        sub("calls"); page.locator('#tool-pane th[data-k="wait"]').click(); page.wait_for_timeout(400); shot("tools-calls.png", max_h=620)
        sub("rollout"); shot("tools-rollout.png", max_h=700)
        b.close()
finally:
    srv.terminate()
print(f"console issues: {len(errors)}")
for e in errors[:20]: print("  ", e)
sys.exit(1 if errors else 0)
