"""Open a bundle with sandbox rows in the real viewer (headless Chromium): the Tools tab of the rollout worker must
list the phase rows (start, exec, upload, stop with their phase) and draw One rollout; fail on any console error.

    python sbx_view_check.py <shots_dir> <bundle>
"""
import os, socket, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
PORT = 8769
srv = subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "view", sys.argv[2], "--port", str(PORT), "--no-browser"])
for _ in range(240):
    try: socket.create_connection(("127.0.0.1", PORT), timeout=1).close(); break
    except OSError: time.sleep(0.5)
errors = []
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=str(next(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-1187/*/headless_shell"))))
        page = b.new_page(viewport={"width": 1500, "height": 1100})
        page.on("console", lambda m: errors.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") and "fonts.g" not in m.text else None)
        page.on("pageerror", lambda e: errors.append(f"[pageerror] {e}"))
        page.goto(f"http://127.0.0.1:{PORT}/"); page.wait_for_function("(window.AGPROF_SHOWN || 0) >= 1", timeout=120000); page.wait_for_timeout(800)
        print("tools:", page.evaluate("R.tl ? {calls: R.tl.n, names: R.tools.names, rollouts: R.rollouts?.t0?.length} : null"))
        page.screenshot(path=str(out / "full.png"), full_page=True)
        page.evaluate("select('rollout')"); page.wait_for_timeout(300)
        tabs = page.locator("#d-tabs button")
        idx = [i for i in range(tabs.count()) if tabs.nth(i).inner_text().strip() == "Tools"]
        if not idx:
            errors.append("no Tools tab in the rollout drilldown")
        else:
            tabs.nth(idx[0]).click(); page.wait_for_timeout(500)
            for k in ["overview", "calls", "rollout"]:
                page.click(f'#tool-sub button[data-k="{k}"]'); page.wait_for_timeout(700)
                page.evaluate("document.querySelector('#drill').scrollIntoView({block:'start'})"); page.wait_for_timeout(200)
                page.locator("#drill").screenshot(path=str(out / f"tools-{k}.png"))
                if k == "calls":
                    page.select_option("#tc-per", "100"); page.wait_for_timeout(300)
                    rows = [r.replace("\t", " | ") for r in page.locator("#tool-pane tbody tr").all_inner_texts()]
                    print(f"calls table: {len(rows)} rows"); [print("  ", r[:200]) for r in rows]
                    text = " ".join(rows)
                    for want in ("start", "exec solve.sh", "upload_dir", "stop", "phase=agent", "phase=grade", "phase=teardown"):
                        if want not in text: errors.append(f"calls table lacks {want!r}")
                    page.locator("#drill").screenshot(path=str(out / "tools-calls-100.png"))
                if k == "rollout":
                    print("one rollout:", page.locator("#tool-pane").inner_text()[:600].replace("\n", " | "))
        b.close()
finally:
    srv.terminate()
print(f"console issues: {len(errors)}")
for e in errors[:30]: print("  ", e)
sys.exit(1 if errors else 0)
