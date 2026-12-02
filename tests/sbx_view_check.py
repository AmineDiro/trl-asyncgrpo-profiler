"""Open a bundle with sandboxes in the real viewer (headless Chromium) and fail on any console error. Checks the
sandboxes lane on the timeline, Rollout worker -> Tools -> Overview ("Becoming ready" and the other sandbox blocks)
and One rollout (a sandbox lane, and the command and process rows when the bundle has them); takes screenshots in
light and dark.

    python sbx_view_check.py <shots_dir> <bundle> [--ro N] [--min-cmds N] [--calls start,stop,...]

--ro: the rollout to open (default: the one with the most commands inside); --min-cmds: command rows One rollout must
draw (0 for a bundle with no inside records); --calls: names the Calls table must list.
"""
import argparse, socket, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("shots"); ap.add_argument("bundle")
ap.add_argument("--ro", type=int); ap.add_argument("--min-cmds", type=int, default=1); ap.add_argument("--calls", default="")
ap.add_argument("--cap", type=int, default=0, help="the MAX_CONCURRENT_ENVS the lane must draw (0: none, no dashed line)")
args = ap.parse_args()
out = Path(args.shots); out.mkdir(parents=True, exist_ok=True)
PORT = 8769
srv = subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "view", args.bundle, "--port", str(PORT), "--no-browser"])
for _ in range(240):
    try: socket.create_connection(("127.0.0.1", PORT), timeout=1).close(); break
    except OSError: time.sleep(0.5)
errors = []
def need(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok: errors.append(what)
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=str(next(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-1187/*/headless_shell"))))
        for scheme in ("light", "dark"):
            page = b.new_page(viewport={"width": 1500, "height": 1100}, color_scheme=scheme)
            page.on("console", lambda m: errors.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") and "fonts.g" not in m.text else None)
            page.on("pageerror", lambda e: errors.append(f"[pageerror] {e}"))
            page.goto(f"http://127.0.0.1:{PORT}/")
            try:
                page.wait_for_function("(window.AGPROF_SHOWN || 0) >= 1", timeout=60000)
            except Exception:
                need(False, f"the run did not open: {page.locator('#loading').inner_text()[:300]}")
                break
            page.wait_for_timeout(600)
            sfx = "" if scheme == "light" else "-dark"
            info = page.evaluate("""() => ({trainers: R.trainers.length, sandboxes: R.sbx ? R.sbx.S.sb.length : 0,
                cmds: R.sbx && R.sbx.C ? R.sbx.C.sb.length : 0, lane: TL.rows.some((r) => r.kind === 'sandboxes'),
                lede: document.querySelector('#lede').innerText.slice(0, 200)})""")
            print(scheme, info)
            need(info["sandboxes"] > 0 and info["lane"], "the timeline has a sandboxes lane")
            cap = page.evaluate("sbCap().envs || 0")
            need(cap == args.cap, f"the sandboxes lane draws a cap only when one was set (expected {args.cap or 'none'}, drawn {cap or 'none'})")
            page.screenshot(path=str(out / f"page{sfx}.png"), full_page=True)
            page.locator("#tlcard").screenshot(path=str(out / f"timeline{sfx}.png"))
            box = page.locator("#lanes").bounding_box()
            y = page.evaluate("TL.rows.find((r) => r.kind === 'sandboxes').y + 40")
            page.locator("#lanes").scroll_into_view_if_needed(); box = page.locator("#lanes").bounding_box()
            page.mouse.move(box["x"] + box["width"] * 0.35, box["y"] + y); page.wait_for_timeout(300)
            need("alive" in page.locator("#tip").inner_text(), "hovering the sandboxes lane says how many are alive")
            page.evaluate("select('rollout')"); page.wait_for_timeout(300)
            tabs = page.locator("#d-tabs button")
            idx = [i for i in range(tabs.count()) if tabs.nth(i).inner_text().strip() == "Tools"]
            need(bool(idx), "the rollout worker has a Tools tab")
            if not idx: break
            tabs.nth(idx[0]).click(); page.wait_for_timeout(400)
            page.click('#tool-sub button[data-k="overview"]'); page.wait_for_timeout(700)
            pane = page.locator("#tool-pane").inner_text()
            for want in ("Becoming ready", "Sandbox time", "Commands", "Left running"):
                need(want in pane, f"Overview shows {want!r}")
            need(page.locator("#sb-ready").count() == 1, "Overview draws the asked -> ready histogram")
            page.evaluate("document.querySelector('#drill').scrollIntoView({block:'start'})"); page.wait_for_timeout(200)
            page.locator("#drill").screenshot(path=str(out / f"overview{sfx}.png"))
            h = page.locator("#tool-pane h4", has_text="Becoming ready")
            if h.count():
                h.first.scroll_into_view_if_needed(); page.wait_for_timeout(100)
                bb = h.first.bounding_box()
                page.screenshot(path=str(out / f"becoming-ready{sfx}.png"), clip={"x": 0, "y": max(0, bb["y"] - 8), "width": 1500, "height": 440})
            if args.calls:
                page.click('#tool-sub button[data-k="calls"]'); page.wait_for_timeout(500)
                page.select_option("#tc-per", "100"); page.wait_for_timeout(300)
                text = " ".join(page.locator("#tool-pane tbody tr").all_inner_texts())
                for want in args.calls.split(","):
                    need(want in text, f"Calls table lists {want!r}")
            # One rollout: the one asked for, else the one with the most commands inside
            ro = args.ro if args.ro is not None else page.evaluate("""() => { const C = R.sbx && R.sbx.C; if (!C) return R.rollouts.id.find((id, k) => (R.rollouts.sb[k] || []).length) ?? R.rollouts.id[0];
                const n = new Map(); C.ro.forEach((r) => n.set(r, (n.get(r) || 0) + 1)); return [...n.entries()].sort((a, b) => b[1] - a[1])[0][0]; }""")
            page.click('#tool-sub button[data-k="rollout"]'); page.wait_for_timeout(400)
            page.fill("#ro-id", str(ro)); page.dispatch_event("#ro-id", "change"); page.wait_for_timeout(600)
            rows = page.evaluate(f"(() => {{ const k = R.rollouts.id.indexOf({ro}); const r = sbRolloutRows({ro}, R.rollouts.t0[k], R.rollouts.t1[k]); return {{lane: r.filter((x) => x.kind === 'lane').length, cmd: r.filter((x) => x.kind === 'cmd').length, proc: r.filter((x) => x.kind === 'proc').length, failed: r.filter((x) => x.kind === 'cmd' && R.sbx.C.rc[x.c]).length}}; }})()")
            print("one rollout", ro, rows)
            need(rows["lane"] >= 1 and page.locator("#ro-sbx").count() == 1, f"One rollout {ro} draws a sandbox lane")
            need(rows["cmd"] >= args.min_cmds, f"One rollout {ro} draws at least {args.min_cmds} command rows ({rows['cmd']})")
            if args.min_cmds:
                need(rows["proc"] >= 1, f"One rollout {ro} draws process rows ({rows['proc']})")
            page.evaluate("document.querySelector('#drill').scrollIntoView({block:'start'})"); page.wait_for_timeout(200)
            page.locator("#drill").screenshot(path=str(out / f"one-rollout{sfx}.png"))
            if rows["cmd"]:
                # hover the first failed command (else the first command) and keep the hover card in the shot
                bb = page.evaluate("(() => { const c = document.querySelector('#ro-sbx'); c.scrollIntoView({block: 'center'}); const r = c.getBoundingClientRect(); return {x: r.x, y: r.y}; })()")
                page.wait_for_timeout(200)
                y, x = page.evaluate(f"""(() => {{ const k = R.rollouts.id.indexOf({ro}), a = R.rollouts.t0[k], b = R.rollouts.t1[k], rows = sbRolloutRows({ro}, a, b), C = R.sbx.C;
                    let y = 0, hit = null; for (const r of rows) {{ if (r.kind === 'cmd' && !C.run[r.c] && (!hit || (C.rc[r.c] && !C.rc[hit.c]))) hit = {{...r, y}}; y += r.h; }}
                    const w = document.querySelector('#ro-sbx').clientWidth, t = (C.t0[hit.c] + (C.t1[hit.c] ?? C.t0[hit.c])) / 2;
                    return [hit.y + hit.h / 2, 170 + ((t - a) / (b - a)) * (w - 176)]; }})()""")
                page.mouse.move(bb["x"] + x, bb["y"] + y); page.wait_for_timeout(300)
                need(page.locator("#tip").is_visible(), "a command row has a hover card")
                page.screenshot(path=str(out / f"one-rollout-hover{sfx}.png"), clip={"x": 0, "y": max(0, bb["y"] + y - 200), "width": 1500, "height": 420})
            if scheme == "light":  # a rollout on a sandbox with an aligned clock, and one with durations only
                for clk in ("sb", "dur"):
                    other = page.evaluate(f"(() => {{ const S = R.sbx.S, i = S.clk.findIndex((c, i) => c === '{clk}' && S.ro[i] >= 0 && S.n_cmd[i]); return i < 0 ? null : S.ro[i]; }})()")
                    if other is None: continue
                    page.fill("#ro-id", str(other)); page.dispatch_event("#ro-id", "change"); page.wait_for_timeout(500)
                    page.evaluate("document.querySelector('#ro-sbx').scrollIntoView({block:'start'})"); page.wait_for_timeout(200)
                    page.locator("#ro-sbx").screenshot(path=str(out / f"one-rollout-clock-{clk}.png"))
                    note = page.evaluate(f"sbNote(R.sbx.S.ro.indexOf({other}))")
                    need(("aligned to" if clk == "sb" else "durations only") in note, f"the {clk} sandbox's note gives its clock: {note[-90:]}")
            page.close()
        b.close()
finally:
    srv.terminate()
print(f"problems: {len(errors)}")
for e in errors[:30]: print("  ", e)
sys.exit(1 if errors else 0)
