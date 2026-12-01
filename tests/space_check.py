"""Open a published Space (`agprof push --space`) in headless Chromium and check the viewer works there.

    HF_TOKEN=... python space_check.py <user/name> <expected_runs> <shots_dir> [bundle_to_add]

Checks: every run opens; switching runs, adding a local file and forgetting it never navigate (a private Space's page
carries its access in the URL, so a navigation loses it); every request goes to the Space's own origin (fonts aside);
no console errors apart from the Google Fonts CORS noise caused by this harness's Authorization header.
"""
import json, os, sys, time, urllib.request
from pathlib import Path
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright

space, expected = sys.argv[1], int(sys.argv[2])
out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
add = sys.argv[4] if len(sys.argv) > 4 else None
host = space.lower().replace("/", "-").replace("_", "-").replace(".", "-") + ".static.hf.space"
URL = f"https://{host}/"
tok = os.environ.get("HF_TOKEN", "")
auth = {"Authorization": f"Bearer {tok}"} if tok else {}

# the Space takes a moment to serve a new commit: wait until its index lists the expected runs
for _ in range(60):
    try:
        rows = json.load(urllib.request.urlopen(urllib.request.Request(URL + "index.json?t=" + str(time.time()), headers=auth), timeout=20))
        if len(rows) == expected: break
    except Exception as e:  # noqa: BLE001
        rows = repr(e)
    time.sleep(5)
print("index.json:", [(r["file"], r.get("label")) for r in rows] if isinstance(rows, list) else rows)
problems = [] if isinstance(rows, list) and len(rows) == expected else [f"index lists {rows if not isinstance(rows, list) else len(rows)} runs, expected {expected}"]
FONTS = ("fonts.googleapis.com", "fonts.gstatic.com")
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=str(next(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-1187/*/headless_shell"))))
    ctx = b.new_context(viewport={"width": 1500, "height": 1000}, extra_http_headers=auth)
    page = ctx.new_page()
    navs, others, seen = [], set(), []
    page.on("load", lambda _: navs.append(page.url))   # document loads; history.replaceState is not one
    def on_response(r):
        h = urlparse(r.url).netloc
        if h != host and h not in FONTS: others.add(h)
        if h == host: seen.append((r.status, r.url.split(".space")[-1][:60], r.headers.get("content-type", "?").split(";")[0], r.headers.get("content-length", "?"), r.headers.get("content-encoding", "-"), r.headers.get("cache-control", "-")))
        if r.status >= 400 and h == host: problems.append(f"HTTP {r.status} {r.url[-70:]}")
    page.on("response", on_response)
    page.on("requestfailed", lambda r: problems.append(f"request failed {r.url[-70:]}") if urlparse(r.url).netloc not in FONTS else None)
    page.on("console", lambda m: problems.append(f"[{m.type}] {m.text[:200]}") if m.type in ("error", "warning") and not any(f in m.text + " " + (m.location or {}).get("url", "") for f in FONTS) else None)
    page.on("pageerror", lambda e: problems.append(f"[pageerror] {e}"))
    shown = lambda n: f"(window.AGPROF_SHOWN || 0) >= {n}"
    t0 = time.time(); page.goto(URL); page.wait_for_function(shown(1), timeout=120000)
    print(f"first run drawn {time.time() - t0:.2f} s after navigation:", page.evaluate("R.meta.name"), page.evaluate("window.__timing"))
    for s in seen: print("  ", *s)
    page.evaluate("window.__noreload = 1")
    n, k = page.locator("#runs tbody tr").count(), 1
    if n != expected: problems.append(f"page lists {n} runs, expected {expected}")
    for i in (list(range(1, n)) + [0] if n > 1 else []):
        page.locator("#runs tbody tr").nth(i).click(); k += 1
        page.wait_for_function(shown(k), timeout=60000); page.wait_for_timeout(400)
        print("switched to", page.evaluate("R.meta.name"), page.evaluate("window.__timing"), "| url:", page.url.split(".space")[-1])
    if page.locator('#d-pick button[data-n="__gpu"]').count():
        page.locator('#d-pick button[data-n="__gpu"]').click(); page.wait_for_timeout(400)
        page.locator(".kb.lay").nth(5).click(); page.wait_for_timeout(400)
    page.screenshot(path=str(out / "space.png"), full_page=True)
    if add:
        page.set_input_files("#addfile", add); k += 1
        page.wait_for_function(shown(k), timeout=60000); page.wait_for_timeout(400)
        print("added a local file:", page.locator("#runs .forget").count(), "local run(s) | url:", page.url.split(".space")[-1])
        page.locator("#runs .forget").first.click(); page.wait_for_timeout(1500)
        if page.locator("#runs .forget").count(): problems.append("forget left the local run listed")
    if page.evaluate("window.__noreload") != 1 or len(navs) != 1: problems.append(f"the page navigated: {navs}")
    print("document loads:", len(navs), "| origins other than the Space and Google Fonts:", sorted(others) or "none")
    if others: problems.append(f"requests to other origins: {sorted(others)}")
    b.close()
print(f"problems: {len(problems)}")
for x in problems[:20]: print("  ", x)
sys.exit(1 if problems else 0)
