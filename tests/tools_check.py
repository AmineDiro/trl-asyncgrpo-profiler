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
        VW = int(os.environ.get("VIEW_W", "1500")); page.set_viewport_size({"width": VW, "height": 1100}); TAG = "" if VW == 1500 else f"-w{VW}"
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
            page.screenshot(clip=clip, path=str(out / f"tl-tools-hover{TAG}.png"))
            print("lane tip:", page.locator(".tip").first.inner_text()[:400].replace("\n", " | ") if page.locator(".tip").count() else "none")
            # zoom the timeline on the first call that takes every slot and hover it
            ex = page.evaluate("(() => { const sl = slotLayout(), T = R.tools; const i = sl.excl.find(i => T.tq[i] >= STATS.w0); return i == null ? null : [T.tq[i], T.t0[i], T.t1[i]]; })()")
            if ex:
                page.evaluate(f"setView({ex[0] - 40}, {ex[2] + 40}, true)"); page.wait_for_timeout(600)
                xy = page.evaluate(f"(() => {{ const r = TL.rows.find(r => r.id === 'tools'); const bb = document.querySelector('#lanes').getBoundingClientRect(); return [bb.left + TL.x({(ex[0] + ex[1]) / 2}), bb.top + r.y + r.h * 0.5]; }})()")
                page.mouse.move(xy[0], xy[1]); page.wait_for_timeout(400)
                cb2 = page.locator("#tlcard").bounding_box()
                page.screenshot(clip=dict(x=cb2["x"], y=cb2["y"], width=cb2["width"], height=min(cb2["height"], 1100 - cb2["y"])), path=str(out / f"tl-tools-stall{TAG}.png"))
                print("lane tip on a stall:", page.locator(".tip").first.inner_text()[:500].replace("\n", " | "))
                page.mouse.move(0, 0); page.evaluate("setView(...steadyWindow(), true)"); page.wait_for_timeout(500)
        page.evaluate("select('rollout')"); page.wait_for_timeout(300)
        tabs = page.locator("#d-tabs button")
        idx = [i for i in range(tabs.count()) if tabs.nth(i).inner_text().strip() == "Tools"]
        if not idx: errors.append("no Tools tab in the rollout drilldown")
        else:
            tabs.nth(idx[0]).click(); page.wait_for_timeout(500)
            for k in ["overview", "flame", "cpu", "calls", "rollout"]:
                page.click(f'#tool-sub button[data-k="{k}"]'); page.wait_for_timeout(700)
                page.evaluate("document.querySelector('#drill').scrollIntoView({block:'start'})"); page.wait_for_timeout(200)
                page.locator("#drill").screenshot(path=str(out / f"tools-{k}{TAG}.png"))
                if k == "overview":
                    # slot view: default window, then zoomed to the longest wait through its Show button, then wheel and reset
                    page.locator("#tool-slots").screenshot(path=str(out / f"slots-default{TAG}.png"))
                    print("slot view:", page.locator("#sv-range").inner_text(), "| rows:", page.evaluate("slotLayout().rows.length"), "| exclusive calls:", page.evaluate("slotLayout().excl.length"))
                    print("longest waits:", page.locator("#tool-waits tbody tr").count(), "| first:", page.locator("#tool-waits tbody tr").first.inner_text()[:260].replace("\n", " ").replace("\t", " | "))
                    page.locator("#tool-waits button[data-i]").first.click(); page.wait_for_timeout(900)
                    print("after Show:", page.locator("#sv-range").inner_text())
                    page.locator("#tool-slots").screenshot(path=str(out / f"slots-stall{TAG}.png"))
                    cv = page.locator("#sv-c").bounding_box()
                    page.mouse.move(cv["x"] + cv["width"] * 0.5, cv["y"] + 110 + 26 + 16 * 3 + 8); page.wait_for_timeout(300)
                    page.screenshot(path=str(out / f"slots-stall-hover{TAG}.png"), clip=dict(x=cv["x"], y=max(0, cv["y"] - 40), width=cv["width"], height=cv["height"] + 140))
                    page.mouse.move(cv["x"] + cv["width"] * 0.5, cv["y"] + 50); page.wait_for_timeout(300)
                    print("area tip:", page.locator(".tip").first.inner_text()[:200].replace("\n", " | "))
                    page.mouse.move(cv["x"] + cv["width"] * 0.3, cv["y"] + 60); page.mouse.down(); page.mouse.move(cv["x"] + cv["width"] * 0.6, cv["y"] + 60, steps=5); page.mouse.up(); page.wait_for_timeout(500)
                    print("after drag zoom:", page.locator("#sv-range").inner_text())
                    page.locator("#tool-slots").screenshot(path=str(out / f"slots-zoom{TAG}.png"))
                    page.mouse.dblclick(cv["x"] + cv["width"] * 0.5, cv["y"] + 60); page.wait_for_timeout(500)
                    print("after double-click:", page.locator("#sv-range").inner_text())
                    # a click on a bar opens the call on its page of the table
                    page.locator("#tool-waits button[data-i]").first.click(); page.wait_for_timeout(800)
                    # zoom on the longest call of the first row so its bar is wide enough to click whatever the run looks like
                    page.evaluate("(() => { const sl = slotLayout(), T = R.tools; if (sl.excl.length) return; const r = sl.rows[0]; if (!r.length) return; const i = r.reduce((a, b) => (T.t1[b] - T.t0[b] > T.t1[a] - T.t0[a] ? b : a), r[0]); const d = Math.max(1, T.t1[i] - T.t0[i]); TOOLS.sv = [T.t0[i] - d, T.t1[i] + d]; paneTools(document.querySelector('#tool-pane').parentElement); })()"); page.wait_for_timeout(600)
                    hit = page.evaluate("(() => { const sl = slotLayout(), T = R.tools; const vis = sl.rows[0].filter(i => T.t1[i] >= TOOLS.sv[0] && T.t0[i] <= TOOLS.sv[1]); const i = sl.excl.find(i => T.t1[i] >= TOOLS.sv[0] && T.t0[i] <= TOOLS.sv[1]) ?? vis.reduce((a, b) => (T.t1[b] - T.t0[b] > T.t1[a] - T.t0[a] ? b : a), vis[0]); const c = document.querySelector('#sv-c').getBoundingClientRect(); const x = c.left + 62 + ((Math.max(TOOLS.sv[0], (T.t0[i] + T.t1[i]) / 2) - TOOLS.sv[0]) / (TOOLS.sv[1] - TOOLS.sv[0])) * (c.width - 68); return { i, x, y: c.top + 110 + 26 + (sl.rows.length > 40 ? 4 : 8) }; })()")
                    page.mouse.click(hit["x"], hit["y"]); page.wait_for_timeout(700)
                    print("bar click -> sub-tab:", page.evaluate("TOOLS.sub"), "| focus:", page.evaluate("TOOLS.focus"), "expected", hit["i"], "| page:", page.evaluate("TOOLS.page + 1"), "| highlighted rows:", page.locator("#tool-pane tr.cur").count(), "|", page.locator("#tc-range").inner_text() if page.locator("#tc-range").count() else "no table")
                    if page.evaluate("TOOLS.sub") != "calls" or page.locator("#tool-pane tr.cur").count() != 1: errors.append("a click on a slot bar did not open the call in the table")
                    page.locator("#drill").screenshot(path=str(out / f"calls-jump{TAG}.png"))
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
                    if page.locator('#tool-pane button[data-all="1"]').count():   # absent when py-spy did not run
                        page.click('#tool-pane button[data-all="1"]'); page.wait_for_timeout(500)
                        page.locator("#drill").screenshot(path=str(out / "tools-cpu-whole.png"))
                if k == "calls":
                    print("rows:", page.locator("#tool-pane tbody tr").count(), "| first:", page.locator("#tool-pane tbody tr").first.inner_text()[:200].replace("\n", " ").replace("\t", " | "))
                    print("paging:", page.locator("#tc-range").inner_text(), "| sort ms:", page.evaluate("window.__toolSortMs"))
                    page.locator('#tool-pane button[data-pg="next"]').click(); page.wait_for_timeout(300); page.locator('#tool-pane button[data-pg="next"]').click(); page.wait_for_timeout(300)
                    print("after next x2:", page.locator("#tc-range").inner_text(), "| rows rendered:", page.locator("#tool-pane tbody tr").count())
                    page.select_option("#tc-per", "100"); page.wait_for_timeout(300); print("100 per page:", page.locator("#tc-range").inner_text())
                    page.locator('#tool-pane button[data-pg="last"]').click(); page.wait_for_timeout(300); print("last:", page.locator("#tc-range").inner_text())
                    page.locator('#tool-pane th[data-k="wait"]').click(); page.wait_for_timeout(400)
                    print("after sort by wait:", page.locator("#tc-range").inner_text(), "| sort ms:", page.evaluate("window.__toolSortMs"))
                    if page.locator('#tool-pane th[data-k="db"]').count():  # the Database column is shown only when a call names one
                        page.locator('#tool-pane th[data-k="db"]').click(); page.wait_for_timeout(400); print("sort by database ms:", page.evaluate("window.__toolSortMs"))
                    page.select_option("#tc-out", index=1); page.wait_for_timeout(300); print("filtered:", page.locator("#tc-range").inner_text())
                    page.locator('#tool-pane button[data-pg="next"]').click(); page.wait_for_timeout(300); kept = page.locator("#tc-range").inner_text()
                    page.click('#tool-sub button[data-k="flame"]'); page.wait_for_timeout(300); page.click('#tool-sub button[data-k="calls"]'); page.wait_for_timeout(300)
                    print("place kept across sub-tabs:", page.locator("#tc-range").inner_text() == kept, "|", kept)
                    page.select_option("#tc-out", index=0); page.wait_for_timeout(300)
                    page.locator('#tool-pane th[data-k="wait"]').click(); page.wait_for_timeout(400)
                    page.locator("#drill").screenshot(path=str(out / f"tools-calls-by-wait{TAG}.png"))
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
