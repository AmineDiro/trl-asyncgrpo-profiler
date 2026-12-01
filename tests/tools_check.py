"""Open a bundle that has tool calls, go through the tools lane and every part of the Tools drilldown tab, fail on any
console error.   python tools_check.py <shots_dir> <bundle>"""
import socket, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
PORT = 8767
# a URL instead of a bundle checks a published Space (HF_TOKEN in the environment for a private one)
import os
LIVE = sys.argv[2].startswith("http")
URL = sys.argv[2] if LIVE else f"http://127.0.0.1:{PORT}/"
AUTH = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]} if LIVE and os.environ.get("HF_TOKEN") else {}
FONTS = ("fonts.googleapis.com", "fonts.gstatic.com")
class _No:
    def terminate(self): pass
srv = _No() if LIVE else subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "view", sys.argv[2], "--port", str(PORT), "--no-browser"])
for _ in range(0 if LIVE else 240):
    try: socket.create_connection(("127.0.0.1", PORT), timeout=1).close(); break
    except OSError: time.sleep(0.5)
errors = []
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=str(next(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-1187/*/headless_shell"))))
        page = b.new_context(viewport={"width": 1500, "height": 1100}, extra_http_headers=AUTH).new_page()
        page.on("console", lambda m: errors.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") and not any(f in m.text + " " + (m.location or {}).get("url", "") for f in FONTS) else None)
        page.on("pageerror", lambda e: errors.append(f"[pageerror] {e}"))
        t_nav = time.time(); page.goto(URL); page.wait_for_function("(window.AGPROF_SHOWN || 0) >= 1", timeout=120000)
        print(f"first run drawn {time.time() - t_nav:.2f} s after navigation:", page.evaluate("R.meta.name")); page.wait_for_timeout(800)
        print("timing", page.evaluate("window.__timing"))
        print("tools:", page.evaluate("R.tl ? {calls: R.tl.n, names: R.tools.names, limit: R.tl.limit, rollouts: R.rollouts?.t0?.length} : null"))
        print("share in window:", page.evaluate("R.tl ? toolShare(STATS.w0, STATS.w1) : null"))
        print("findings:", page.evaluate("[...document.querySelectorAll('#rank h3')].map(e => e.textContent)"))
        page.screenshot(path=str(out / "full.png"), full_page=True)
        page.evaluate("document.querySelector('#tlcard').scrollIntoView({block:'start'})"); page.wait_for_timeout(300)
        cb = page.locator("#tlcard").bounding_box(); clip = dict(x=cb["x"], y=cb["y"], width=cb["width"], height=min(cb["height"], 1100 - cb["y"]))
        y = page.evaluate("(() => { const r = TL.rows.find(r => r.id === 'tools'); const bb = document.querySelector('#lanes').getBoundingClientRect(); return r ? bb.top + r.y + r.h * 0.6 : null; })()")
        if y is None: errors.append("no tools lane on the timeline")
        else:
            bb = page.locator("#lanes").bounding_box()
            page.mouse.move(bb["x"] + bb["width"] * 0.55, y); page.wait_for_timeout(400)
            page.screenshot(clip=clip, path=str(out / "tl-tools-hover.png"))
            print("lane tip:", page.locator(".tip").first.inner_text()[:300].replace("\n", " | ") if page.locator(".tip").count() else "none")
        page.evaluate("select('rollout')"); page.wait_for_timeout(300)
        tabs = page.locator("#d-tabs button")
        idx = [i for i in range(tabs.count()) if tabs.nth(i).inner_text().strip() == "Tools"]
        if not idx: errors.append("no Tools tab in the rollout drilldown")
        else:
            tabs.nth(idx[0]).click(); page.wait_for_timeout(500)
            for k in ["overview", "flame", "cpu", "calls", "rollout"]:
                page.click(f'#tool-sub button[data-k="{k}"]'); page.wait_for_timeout(700)
                page.evaluate("document.querySelector('#drill').scrollIntoView({block:'start'})"); page.wait_for_timeout(200)
                page.locator("#drill").screenshot(path=str(out / f"tools-{k}.png"))
                if k == "flame":
                    c = page.locator("#tool-pane canvas.flame").bounding_box()
                    page.mouse.move(c["x"] + c["width"] * 0.3, c["y"] + 48); page.wait_for_timeout(300)
                    page.locator("#drill").screenshot(path=str(out / "tools-flame-hover.png"))
                    page.mouse.click(c["x"] + c["width"] * 0.3, c["y"] + 29); page.wait_for_timeout(400)
                    page.locator("#drill").screenshot(path=str(out / "tools-flame-zoom.png"))
                if k == "cpu":
                    print("cpu note:", page.locator("#tool-pane .small").first.inner_text()[:260].replace("\n", " "))
                    for key in page.locator('#tool-pane button[data-key]').all():
                        key.click(); page.wait_for_timeout(500)
                        page.locator("#drill").screenshot(path=str(out / f"tools-cpu-{key.inner_text().strip().replace(' ', '_')}.png"))
                    page.click('#tool-pane button[data-all="1"]'); page.wait_for_timeout(500)
                    page.locator("#drill").screenshot(path=str(out / "tools-cpu-whole.png"))
                if k == "calls":
                    print("rows:", page.locator("#tool-pane tbody tr").count(), "| first:", page.locator("#tool-pane tbody tr").first.inner_text()[:200].replace("\n", " ").replace("\t", " | "))
                    page.locator('#tool-pane th[data-k="wait"]').click(); page.wait_for_timeout(400)
                    page.locator("#drill").screenshot(path=str(out / "tools-calls-by-wait.png"))
                    page.locator("#tool-pane tbody tr td.q").first.click(); page.wait_for_timeout(200)
                    page.locator("#tool-pane tbody tr td").first.click(); page.wait_for_timeout(600)
                    print("view after row click:", page.evaluate("VIEW"), "pin:", page.evaluate("TOOLS.pin"))
                    page.evaluate("document.querySelector('#tlcard').scrollIntoView({block:'start'})"); page.wait_for_timeout(300)
                    page.screenshot(path=str(out / "tools-row-on-timeline.png"))
                if k == "rollout":
                    page.click("#ro-next"); page.wait_for_timeout(300); page.click("#ro-prev"); page.wait_for_timeout(300)
        for i in range(page.locator("#rank button").count()):
            page.locator("#rank button").nth(i).click(); page.wait_for_timeout(600)
        b.close()
finally:
    srv.terminate()
print(f"console issues: {len(errors)}")
for e in errors[:30]: print("  ", e)
sys.exit(1 if errors else 0)
