"""Open a bundle with sandboxes in the real viewer (headless Chromium) and fail on any console error. Checks the
sandboxes lane on the timeline (and that a click on it lists the rollouts alive there in the drilldown), the drilldown's
Sandboxes section: All rollouts (summary, the phase bar, every rollout as a row, the long/open/failed commands, the
collapsed details) and One rollout (the waterfall: phases, commands, processes, exit codes, folding, zoom; the detail
panel and its flame); every way into the section (the lane, Tools -> Slowest rollouts, Tools -> One rollout, a
long/open/failed command) and "Show on the timeline" back out; takes screenshots in light and dark.

    python sbx_view_check.py <shots_dir> <bundle> [--ro N] [--min-cmds N] [--calls start,stop,...]

--ro: the rollout to open (default: the one with the most commands inside); --min-cmds: command rows One rollout must
have (0 for a bundle with no inside records); --calls: names the Tools -> Calls table must list; --stacks: the rollout
has stacks: check its flame, the flame of its `python3` tool call (a click on that command's row) and the stacks note.
"""
import argparse, os, socket, subprocess, sys, time, zlib
from pathlib import Path
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("shots"); ap.add_argument("bundle")
ap.add_argument("--ro", type=int); ap.add_argument("--min-cmds", type=int, default=1); ap.add_argument("--calls", default="")
ap.add_argument("--stacks", action="store_true")
ap.add_argument("--cmd-frame", default="fib (solve.py", help="with --stacks: a frame every stack of the python3 tool call holds")
ap.add_argument("--stacks-off", type=int, default=1, help="with --stacks: 1 when a sandbox's stacks went off (ptrace denied)")
ap.add_argument("--cap", type=int, default=0, help="the MAX_CONCURRENT_ENVS the lane must draw (0: none, no dashed line)")
args = ap.parse_args()
out = Path(args.shots); out.mkdir(parents=True, exist_ok=True)
# a port of this job's own: jobs on one node must not share one
PORT = 20000 + (int(os.environ.get("SLURM_JOB_ID") or os.getpid()) * 7 + zlib.crc32(args.shots.encode())) % 20000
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
            info = page.evaluate("""() => ({trainers: R.trainers.length, sandboxes: R.sbx ? R.sbx.S.sb.length : 0, rollouts: R.sbx ? R.sbx.ros.length : 0,
                cmds: R.sbx && R.sbx.C ? R.sbx.C.sb.length : 0, lane: TL.rows.some((r) => r.kind === 'sandboxes'), sel: selNode, tab: DRILL.tab,
                lede: document.querySelector('#lede').innerText.slice(0, 200)})""")
            print(scheme, info)
            need(page.locator("#toptabs").count() == 0 and page.locator("#sbxcard").count() == 0, "no top-level Sandboxes tab or card: the sandboxes are a drilldown section")
            need(page.locator('#d-pick button[data-n="sandboxes"]').count() == 1, "the drilldown's component picker has Sandboxes")
            want = ("trainer_r0", None) if info["trainers"] else ("sandboxes", "all")
            need((info["sel"], info["tab"] if not info["trainers"] else None) == want, f"the drilldown opens on the trainer, or on Sandboxes without a trainer (open: {info['sel']} {info['tab']})")
            need(page.locator("#tlcard").is_visible() and page.locator("#drill").is_visible(), "the timeline and the drilldown show together")
            # ---- the timeline's sandboxes lane
            need(info["sandboxes"] > 0 and info["lane"], "the timeline has a sandboxes lane")
            cap = page.evaluate("sbCap().envs || 0")
            need(cap == args.cap, f"the sandboxes lane draws a cap only when one was set (expected {args.cap or 'none'}, drawn {cap or 'none'})")
            page.screenshot(path=str(out / f"page-run{sfx}.png"), full_page=True)
            page.locator("#tlcard").screenshot(path=str(out / f"timeline{sfx}.png"))
            page.locator("#lanes").scroll_into_view_if_needed(); box = page.locator("#lanes").bounding_box()
            y = page.evaluate("TL.rows.find((r) => r.kind === 'sandboxes').y + 40")
            # the middle of the first rollout: its sandbox is alive there
            t_mid = page.evaluate("(() => { const r = R.sbx.ros[0] || {t0: R.sbx.S.t_ask[0], t1: R.sbx.S.t_ask[0] + 1}; return (r.t0 + r.t1) / 2; })()")
            page.evaluate(f"setView({t_mid} - 60, {t_mid} + 60, true)"); page.wait_for_timeout(300)
            x = page.evaluate(f"TL.lab + (({t_mid} - VIEW[0]) / (VIEW[1] - VIEW[0])) * (TL.w - TL.lab - 8)")
            page.mouse.move(box["x"] + x, box["y"] + y); page.wait_for_timeout(300)
            need("alive" in page.locator("#tip").inner_text(), "hovering the sandboxes lane says how many are alive")
            if info["rollouts"]:
                page.mouse.click(box["x"] + x, box["y"] + y); page.wait_for_timeout(600)
                st = page.evaluate("({sel: selNode, tab: DRILL.tab, at: SBV.at, rows: document.querySelectorAll('#d-pane tr[data-ro]').length, tl: document.querySelector('#tlcard').offsetParent !== null})")
                need(st["sel"] == "sandboxes" and st["tab"] == "all" and st["at"] is not None and st["rows"] >= 1 and st["tl"], f"a click on the sandboxes lane lists the rollouts alive there in the drilldown, timeline still shown ({st})")
                need(page.evaluate("document.querySelector('#d-pick button[data-n=\"sandboxes\"]').getAttribute('aria-pressed')") == "true", "the picker marks Sandboxes as the open section")
                page.evaluate("SBV.at = null")
            # ---- Tools: a pointer to the Sandboxes section, no sandbox blocks of its own
            page.evaluate("select('rollout')"); page.wait_for_timeout(300)
            tabs = page.locator("#d-tabs button")
            idx = [i for i in range(tabs.count()) if tabs.nth(i).inner_text().strip() == "Tools"]
            need(bool(idx), "the rollout worker has a Tools tab")
            if not idx: break
            tabs.nth(idx[0]).click(); page.wait_for_timeout(400)
            page.click('#tool-sub button[data-k="overview"]'); page.wait_for_timeout(600)
            pane = page.locator("#tool-pane").inner_text()
            need("Sandboxes" in pane and "Becoming ready" not in pane, "Tools -> Overview points to the Sandboxes section instead of repeating it")
            if info["rollouts"]:
                slow = page.locator("#tool-slow .trow")
                if slow.count():
                    rid = int(slow.first.get_attribute("data-ro")); slow.first.click(); page.wait_for_timeout(500)
                    st = page.evaluate("({sel: selNode, tab: DRILL.tab, cur: SBV.cur && SBV.cur.id, svg: !!document.querySelector('#d-pane #sbw svg')})")
                    need(st == {"sel": "sandboxes", "tab": "ro", "cur": rid, "svg": True}, f"Tools -> Slowest rollouts opens the rollout in the drilldown's Sandboxes section ({st})")
                else:
                    need(False, "Tools -> Overview lists the slowest rollouts")
                page.evaluate("select('rollout'); DRILL.tab = 'tools'; renderDrill(); TOOLS.sub = 'rollout'; TOOLS.ro = R.sbx.ros[R.sbx.ros.length - 1].id; renderDrill(true)"); page.wait_for_timeout(500)
                btn = page.locator("#ro-sbx")
                need(btn.count() == 1, "Tools -> One rollout of a sandbox rollout offers to open it in Sandboxes")
                if btn.count():
                    btn.click(); page.wait_for_timeout(500)
                    st = page.evaluate("({sel: selNode, tab: DRILL.tab, cur: SBV.cur && SBV.cur.id, last: R.sbx.ros[R.sbx.ros.length - 1].id})")
                    need(st["sel"] == "sandboxes" and st["tab"] == "ro" and st["cur"] == st["last"], f"Tools -> One rollout lands in the drilldown's One rollout ({st})")
                page.evaluate("select('rollout'); DRILL.tab = 'tools'; renderDrill(); TOOLS.sub = 'overview'; renderDrill(true)"); page.wait_for_timeout(300)
            need(page.locator("#tool-pane details").count() >= 1, "Tools -> Overview folds the percentage breakdowns away on a sandbox run")
            if args.calls:
                page.click('#tool-sub button[data-k="calls"]'); page.wait_for_timeout(500)
                page.select_option("#tc-per", "100"); page.wait_for_timeout(300)
                text = " ".join(page.locator("#tool-pane tbody tr").all_inner_texts())
                for want in args.calls.split(","):
                    need(want in text, f"Calls table lists {want!r}")
            # ---- the drilldown's Sandboxes section, All rollouts
            page.click('#d-pick button[data-n="sandboxes"]'); page.wait_for_timeout(500)
            page.evaluate("SBV.lvl = null; SBV.at = null; sbxShow('all', false)"); page.wait_for_timeout(300)
            card = page.locator("#drill"); txt = card.inner_text()
            need(page.locator("#d-title").inner_text() == "Sandboxes" and [t.strip() for t in page.locator("#d-tabs button").all_inner_texts()][:1] == ["All rollouts"], "the section has the drilldown's title and tabs")
            for want in ("Sandboxes", "capture level") + (("Where sandbox time goes", "All rollouts") if info["rollouts"] else ()):
                need(want in txt, f"the Sandboxes section shows {want!r}")
            nrow = page.locator("#d-pane tr[data-ro]").count()
            need(nrow == min(200, info["rollouts"]), f"All rollouts has one row per rollout ({nrow} of {info['rollouts']})")
            if info["cmds"]:
                need("Long, open and failed commands" in txt, "the Sandboxes section lists the long, open and failed commands")
            if info["rollouts"]:
                page.click("#d-pane details.sbx-det summary"); page.wait_for_timeout(200)
                det = page.locator("#d-pane details.sbx-det").inner_text()
                for want in ("Becoming ready", "Host calls into the sandboxes") + (("Programs",) if info["cmds"] else ()):
                    need(want in det, f"the collapsed details hold {want!r}")
                page.click("#d-pane details.sbx-det summary"); page.wait_for_timeout(200)
            need(page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), "the Sandboxes section does not scroll sideways")
            card.screenshot(path=str(out / f"sandboxes{sfx}.png"))
            # a long/open/failed command's row opens its rollout with the command selected
            crow = page.locator("#d-pane .sbx-cmds tr[data-c]")
            if info["cmds"] and crow.count():
                c, r = int(crow.first.get_attribute("data-c")), int(crow.first.get_attribute("data-r")); crow.first.click(); page.wait_for_timeout(500)
                st = page.evaluate("({sel: selNode, tab: DRILL.tab, cur: SBV.cur && SBV.cur.id, c: SBV.sel && SBV.sel.sel && SBV.sel.sel.c})")
                need(st == {"sel": "sandboxes", "tab": "ro", "cur": r, "c": c}, f"a long/open/failed command opens its rollout in the drilldown with the command selected ({st})")
                page.evaluate("sbxShow('all', false)"); page.wait_for_timeout(300)
            if not info["rollouts"]: page.close(); continue
            # ---- One rollout: the one asked for, else the one with the most commands inside
            ro = args.ro if args.ro is not None else page.evaluate("""() => { const C = R.sbx.C; if (!C) return R.sbx.ros[0].id;
                const n = new Map(); C.ro.forEach((r) => n.set(r, (n.get(r) || 0) + 1)); return [...n.entries()].sort((a, b) => b[1] - a[1])[0][0]; }""")
            page.locator(f'#d-pane tr[data-ro="{ro}"]').click(); page.wait_for_timeout(600)
            need(page.locator("#sbwd").count() == 1 and page.locator("#sbwd").is_visible() and page.locator("#sbwd h3").inner_text().startswith("Processes and host calls") and page.locator("#sbw svg").count() == 1,
                 "'Processes and host calls' is a visible section with its heading and its waterfall drawn, not folded away")
            # ---- the headline split and the turn track, above everything else
            order = page.evaluate("[...document.querySelectorAll('#d-pane .sbx > *')].map((e) => e.id || e.className).join(' ')")
            need(order.find("sbx-split") < order.find("sbt") < order.find("sbd") < order.find("sbturns") < order.find("sbwd"), f"the rollout reads split, track, detail, turn by turn, then processes and host calls ({order[:160]})")
            tk = page.evaluate("""(() => { const T = SBV.track, r = SBV.cur, C = R.sbx.C; if (!T) return null;
                const part = (k) => { const e = document.querySelector(`.sbx-split [data-part="${k}"]`); return e ? +e.dataset.s : null; };
                // the model part, again from the bundle: the union of the rollout's model calls inside the agent run
                const iv = []; for (let q = 0; q + 1 < r.gen.length; q += 2) iv.push([Math.max(T.w0, r.gen[q]), Math.min(T.w1, r.gen[q + 1])]);
                const run = T.run, top = run != null ? (R.sbx.kids.get(run) || []).length : null;
                return {win: part('win'), model: part('model'), tools: part('tools'), own: part('own'), modelRaw: sbLen(sbUnion(iv)),
                  nModel: T.items.filter((i) => i.kind === 'model').length, nCmd: T.items.filter((i) => i.kind === 'cmd').length, gen: r.gen.length / 2, top,
                  segs: document.querySelectorAll('#sbt g.ts').length, seq: T.seq.length,
                  bar: [...document.querySelectorAll('.sbx-agb i')].reduce((s, i) => s + +i.dataset.s, 0)}; })()""")
            print("track", tk)
            if tk is None:
                need(not args.min_cmds, "the rollout has a turn track")
            else:
                parts = tk["model"] + (tk["tools"] or 0) + tk["own"]
                need(abs(parts - tk["win"]) < 1e-6 and abs(tk["bar"] - tk["win"]) < 1e-6, f"the headline split's parts sum to the agent run: {tk['model']:.4f} + {tk['tools']} + {tk['own']:.4f} = {parts:.4f} of {tk['win']:.4f} (bar {tk['bar']:.4f})")
                need(abs(tk["model"] - tk["modelRaw"]) < 1e-6, f"the model part is the union of the rollout's model calls ({tk['model']:.4f} vs {tk['modelRaw']:.4f})")
                need(tk["nModel"] == tk["gen"], f"the track has one segment per model call ({tk['nModel']} of {tk['gen']})")
                if tk["top"] is not None:
                    need(tk["nCmd"] == tk["top"], f"the track has one segment per top-level command ({tk['nCmd']} of {tk['top']})")
                need(tk["segs"] == tk["seq"], f"every track item is drawn ({tk['segs']} of {tk['seq']})")
                # ---- turn by turn: one block per turn in time order, the model line first, then its commands, then own time
                tl = page.evaluate("""(() => { const T = SBV.track, secs = [...document.querySelectorAll('#sbturns .tl-turn')];
                  const part = (k) => { const e = document.querySelector(`#sbturns .tl-tot [data-part="${k}"]`); return e ? +e.dataset.s : null; };
                  const d = (sel) => [...document.querySelectorAll('#sbturns ' + sel)].reduce((s, e) => s + +e.dataset.d, 0);
                  return {kinds: secs.map((e) => e.className.match(/tl-(startup|turn|wrapup)(?=\\s|$)/g).pop()), ks: secs.filter((e) => e.classList.contains('tl-turn') && !e.classList.contains('tl-startup') && !e.classList.contains('tl-wrapup')).map((e) => +e.dataset.k),
                    t0: secs.map((e) => +e.dataset.t0), span: secs.reduce((s, e) => s + +e.dataset.t1 - +e.dataset.t0, 0), w0: T.w0, w1: T.w1,
                    order: secs.map((e) => [...e.querySelectorAll('.tl-line')].map((l) => l.classList.contains('tl-model') ? 'm' : l.classList.contains('tl-cmd') ? 'c' : 'o').join('')),
                    heads: secs.map((e) => e.querySelector('.tl-th').innerText), folds: document.querySelectorAll('#sbturns .tl-fold').length,
                    nCmd: document.querySelectorAll('#sbturns .tl-cmd').length, model: d('.tl-model'), own: d('.tl-own'),
                    totModel: T.tot.model, totOwn: T.tot.own, totTools: T.tot.tools, win: T.tot.win, fW: part('win'), fM: part('model'), fT: part('tools'), fO: part('own'),
                    clean: T.items.filter((x) => x.kind === 'model').every((m, q, a) => m.t0 >= T.w0 && m.t1 <= T.w1 && (!q || a[q - 1].t1 <= m.t0))}; })()""")
                print("turns", {k: v for k, v in tl.items() if k not in ("heads", "order")}, tl["order"][:6], tl["heads"][:3])
                kinds = [k[3:] for k in tl["kinds"]]
                need(tl["folds"] == 0 and tl["ks"] == list(range(1, tk["gen"] + 1)), f"turn by turn has one block per model call, turns 1..{tk['gen']} in order ({tl['ks']})")
                need(kinds.count("startup") <= 1 and kinds.count("wrapup") <= 1 and (not kinds or kinds[0] in ("startup", "turn")) and ("wrapup" not in kinds or kinds[-1] == "wrapup"), f"start-up comes first and wrap-up last ({kinds})")
                need(all(a <= b + 1e-9 for a, b in zip(tl["t0"], tl["t0"][1:])), "the blocks are in time order")
                need(all(o.startswith("m") and "m" not in o[1:] and o.rstrip("o").count("o") == 0 for o, k in zip(tl["order"], kinds) if k == "turn"), f"each turn reads its model call, then its commands, then its own time ({tl['order'][:8]})")
                need(all(not o.count("m") for o, k in zip(tl["order"], kinds) if k != "turn"), "start-up and wrap-up have no model call line")
                need(all(h.startswith(("Turn ", "Agent start-up", "Agent wrap-up")) and "into the agent run" in h for h in tl["heads"]), f"every block says when it starts, into the agent run ({tl['heads'][:2]})")
                need(abs(tl["span"] - tl["win"]) < 1e-6, f"the blocks cut the agent run end to end: {tl['span']:.6f} of {tl['win']:.6f}")
                need(abs(tl["own"] - tl["totOwn"]) < 1e-6, f"the own-time lines add up to the agent's own time ({tl['own']:.6f} vs {tl['totOwn']:.6f})")
                if tl["clean"]:
                    need(abs(tl["model"] - tl["totModel"]) < 1e-6, f"the model lines add up to the model part ({tl['model']:.6f} vs {tl['totModel']:.6f})")
                if tk["top"] is not None:
                    need(tl["nCmd"] == tk["top"], f"every top-level command has its line ({tl['nCmd']} of {tk['top']})")
                need(all(abs(a - b) < 1e-9 for a, b in ((tl["fW"], tk["win"]), (tl["fM"], tk["model"]), (tl["fO"], tk["own"]))) and (tl["fT"] is None) == (tk["tools"] is None) and (tl["fT"] is None or abs(tl["fT"] - tk["tools"]) < 1e-9),
                     "the turn-by-turn total matches the headline split")
                # a click on a model line opens its detail, on a command line the command's
                for kind in ("model", "cmd"):
                    ln = page.locator(f"#sbturns .tl-{kind}").first
                    if not ln.count(): continue
                    i = int(ln.get_attribute("data-i")); ln.click(); page.wait_for_timeout(350)
                    h3 = page.locator("#sbd h3").inner_text()
                    need(page.evaluate(f"sbTrackSel() && sbTrackSel().i === {i}") and (h3.startswith("model call · turn") if kind == "model" else h3 == page.evaluate(f"SBV.track.seq[{i}].name")), f"a click on a {kind} line opens its detail ({h3!r})")
                    need(page.locator(f'#sbturns .tl-line.sel[data-i="{i}"]').count() == 1 and page.locator(f'#sbt g.ts.sel[data-i="{i}"]').count() == 1, f"the {kind} line and its track segment are both selected")
                    ln = page.locator(f'#sbturns .tl-line[data-i="{i}"]'); bb = ln.bounding_box(); page.mouse.move(bb["x"] + 40, bb["y"] + bb["height"] / 2); page.wait_for_timeout(200)
                    tip = page.locator("#tip").inner_text()
                    need("into the rollout" in tip and ("tokens" in tip if kind == "model" else "exit code" in tip), f"a {kind} line has the track's hover card ({tip[:80]!r})")
                # the arrow keys in turn by turn step the same sequence as the track
                page.locator("#sbturns .tl").focus(); a0 = page.evaluate("sbTrackSel().i"); page.keyboard.press("ArrowRight"); page.wait_for_timeout(300)
                a1 = page.evaluate("sbTrackSel() && sbTrackSel().i")
                need(a1 == a0 + 1 or a0 == tk["seq"] - 1, f"→ in turn by turn selects the next step ({a0} → {a1})")
                need(page.evaluate("(() => { const s = document.querySelector('#sbturns .tl-line.sel'); const it = sbTrackSel(); return !!s && (+s.dataset.i === it.i || it.kind === 'own'); })()"), "the selected step is highlighted in turn by turn")
                # past SB_FOLD_AT turns, runs of ordinary turns fold into one line, and a click opens the fold
                if tk["gen"] >= 4:
                    fo = page.evaluate("""(() => { SB_FOLD_AT = 2; sbxTurns(); const f = document.querySelectorAll('#sbturns .tl-fold').length;
                      const shown = document.querySelectorAll('#sbturns section.tl-turn:not(.tl-startup):not(.tl-wrapup)').length;
                      const inFolds = [...document.querySelectorAll('#sbturns .tl-fold b')].reduce((s, b) => { const m = b.textContent.match(/Turns (\\d+)–(\\d+)/); return s + (m ? +m[2] - +m[1] + 1 : 0); }, 0);
                      const el = document.querySelector('#sbturns .tl-fold'); if (el) el.click(); const after = document.querySelectorAll('#sbturns .tl-fold').length;
                      SB_FOLD_AT = 20; SBV.tOpen = new Set(); sbxTurns(); return {f, shown, inFolds, after}; })()""")
                    print("folds", fo)
                    need(fo["shown"] + fo["inFolds"] == tk["gen"] and (not fo["f"] or fo["after"] == fo["f"] - 1), f"folded turns plus open turns are every turn, and a click opens a fold ({fo})")
                page.locator("#sbturns").screenshot(path=str(out / f"turns{sfx}.png"))
                # hover and click: a model call, then a top-level command, each opens its detail
                for kind, want in (("model", "model call · turn"), ("cmd", None)):
                    i = page.evaluate(f"(() => {{ const it = SBV.track.items.filter((x) => x.kind === '{kind}').sort((a, b) => (b.t1 - b.t0) - (a.t1 - a.t0))[0]; return it ? [it.i, it.name || null] : null; }})()")
                    if i is None: continue
                    rect = page.locator(f'#sbt g.ts[data-i="{i[0]}"] rect').first; rect.scroll_into_view_if_needed(); bb = rect.bounding_box()
                    page.mouse.move(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2); page.wait_for_timeout(250)
                    tip = page.locator("#tip").inner_text()
                    need(("model call · turn" in tip and "tokens" in tip) if kind == "model" else ("tool command: " + i[1] in tip and "exit code" in tip), f"a {kind} segment has a hover card: {tip[:90]!r}")
                    page.mouse.click(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2); page.wait_for_timeout(400)
                    h3 = page.locator("#sbd h3").inner_text()
                    need(h3.startswith(want or i[1]) and page.evaluate(f"sbTrackSel() && sbTrackSel().i === {i[0]}"), f"a click on a {kind} segment opens its detail ({h3!r})")
                    if kind == "cmd":
                        need(page.evaluate("SBV.sel.kind === 'cmd' && SBV.sel.sel.c === SBV.track.items.find((x) => x.i === sbTrackSel().i).c"), "a command's segment selects its waterfall row")
                # the arrow keys step through the track
                page.locator("#sbt svg").focus(); a0 = page.evaluate("sbTrackSel().i"); page.keyboard.press("ArrowRight"); page.wait_for_timeout(300)
                need(page.evaluate("sbTrackSel() && sbTrackSel().i") == a0 + 1 or a0 == tk["seq"] - 1, "→ on the track selects the next segment")
                page.locator("#sbt").screenshot(path=str(out / f"track{sfx}.png"))
                page.click('.sbx-zoom button[data-tz="all"]'); page.wait_for_timeout(300)
                need(page.locator("#sbt g[data-ph]").count() >= 1, "Whole rollout draws the other phases on the track")
                page.click('.sbx-zoom button[data-tz="agent"]'); page.wait_for_timeout(300)
            rows = page.evaluate("""(() => { const a = SBV.allRows; return {id: SBV.cur && SBV.cur.id, svg: !!document.querySelector('#sbw svg'), life: a.filter((x) => x.kind === 'life').length,
                phase: a.filter((x) => x.kind === 'phase').length, cmd: a.filter((x) => x.kind === 'cmd').length, proc: a.filter((x) => x.kind === 'proc').length,
                failed: a.filter((x) => x.kind === 'cmd' && x.fail).length, model: a.filter((x) => x.kind === 'model').length,
                drawn: document.querySelectorAll('#sbw g.wr').length}; })()""")
            print("one rollout", ro, rows)
            need(rows["id"] == ro and rows["svg"] and rows["life"] == 1 and rows["phase"] >= 1, f"One rollout {ro} draws its waterfall with a sandbox row and phase rows")
            need(rows["cmd"] >= args.min_cmds, f"One rollout {ro} has at least {args.min_cmds} command rows ({rows['cmd']})")
            if args.min_cmds:
                need(rows["proc"] >= 1, f"One rollout {ro} has process rows ({rows['proc']})")
                need(tk is not None and tk["nCmd"] >= 1, "the agent run has its turn track with commands on it")
            if rows["failed"]:
                need(any(t.startswith("exit ") for t in page.evaluate("[...document.querySelectorAll('#sbw svg text')].map((t) => t.textContent)")), "a failed command shows its exit code in the status column")
            ticks = page.evaluate("[...document.querySelectorAll('#sbw svg text')].map((t) => t.textContent)")
            need(any(t.startswith("+") and t.endswith(" s") for t in ticks), "the waterfall's axis is in +N s from the rollout's start")
            need(page.evaluate("selNode === 'sandboxes' && DRILL.tab === 'ro'"), "a rollout row opens One rollout in the drilldown")
            page.evaluate("document.querySelector('#drill').scrollIntoView({block:'start'})"); page.wait_for_timeout(200)
            page.locator("#sbw").screenshot(path=str(out / f"waterfall{sfx}.png"))
            # hover a command (a failed one if any) and keep the hover card in the shot
            if rows["cmd"]:
                rid = page.evaluate("(() => { const v = SBV.geo.vis, C = R.sbx.C; const r = v.find((x) => x.kind === 'cmd' && x.fail && !C.run[x.sel.c]) || v.find((x) => x.kind === 'cmd' && !C.run[x.sel.c]) || v.find((x) => x.kind === 'cmd'); return r ? r.id : null; })()")
                if rid is not None:
                    g = page.locator(f'#sbw g.wr[data-r="{rid}"]'); g.scroll_into_view_if_needed(); bb = g.bounding_box()
                    x0 = page.evaluate("SBV.geo.X0")
                    page.mouse.move(bb["x"] + x0 + 40, bb["y"] + bb["height"] / 2); page.wait_for_timeout(300)
                    need(page.locator("#tip").is_visible(), "a command row has a hover card")
                    page.screenshot(path=str(out / f"one-rollout-hover{sfx}.png"), clip={"x": 0, "y": max(0, bb["y"] - 200), "width": 1500, "height": 420})
                    page.mouse.move(5, 5)
            # fold and unfold the sandbox row
            n0 = page.locator("#sbw g.wr").count()
            page.locator("#sbw text[data-fold]").first.click(); page.wait_for_timeout(200)
            n1 = page.locator("#sbw g.wr").count()
            page.locator("#sbw text[data-fold]").first.click(); page.wait_for_timeout(200)
            n2 = page.locator("#sbw g.wr").count()
            need(n1 == 1 and n2 == n0, f"the sandbox row folds and unfolds ({n0} -> {n1} -> {n2} rows)")
            # zoom: drag across the track, double-click to reset
            page.locator("#sbw").scroll_into_view_if_needed()
            bb = page.locator("#sbw svg").bounding_box(); x0, rw = page.evaluate("[SBV.geo.X0, SBV.geo.RW]")
            yy = bb["y"] + 60
            page.mouse.move(bb["x"] + x0 + (rw - x0) * 0.5, yy); page.mouse.down(); page.mouse.move(bb["x"] + x0 + (rw - x0) * 0.6, yy, steps=5); page.mouse.up(); page.wait_for_timeout(400)
            z = page.evaluate("SBV.range")
            need(z is not None and z[1] > z[0], f"dragging across the track zooms in ({z})")
            page.locator("#sbw").scroll_into_view_if_needed()
            bb = page.locator("#sbw svg").bounding_box()
            page.mouse.dblclick(bb["x"] + x0 + 50, bb["y"] + 60); page.wait_for_timeout(400)
            need(page.evaluate("SBV.range") is None, "double-clicking the track resets the zoom")
            # the detail panel of the default selection (the agent run, else the sandbox)
            need(page.locator("#sbd h3").count() == 1, "the detail panel shows the selected row")
            page.locator("#sbd").screenshot(path=str(out / f"detail{sfx}.png"))
            if args.stacks:
                notes = page.evaluate("R.sbx.S.sb.map((g, i) => sbStkNote(i))")
                need(any("stacks:" in n and "samples at 20 Hz" in n for n in notes), "a sampled sandbox's note gives its samples and rate")
                if args.stacks_off:
                    need(any("stacks off: ptrace denied" in n for n in notes), "a sandbox whose stacks went off says why")
                # the sandbox row: every sample of the sandbox
                page.evaluate("SBV.sel = SBV.allRows[0]; SBV.fpath = null; sbxWaterfall(); sbxDetail()"); page.wait_for_timeout(300)
                d = page.locator("#sbd")
                need(d.locator("svg.sbfl").count() == 1 and "samples at 20 Hz" in d.inner_text(), f"the sandbox row draws a flame of its stacks: {d.inner_text()[:120]!r}")
                need(d.locator("table.sbx-self tbody tr").count() >= 1, "the flame has a self-time table")
                d.screenshot(path=str(out / f"stacks-rollout{sfx}.png"))
                # click the python3 tool call's row: the flame of that command
                rid = page.evaluate("(() => { const r = SBV.allRows.find((x) => x.kind === 'cmd' && x.label === 'python3' && !R.sbx.C.run[x.sel.c]); if (!r) return null; for (const a of r.anc) a.open = true; sbxWaterfall(); return r.id; })()")
                need(rid is not None, "the rollout has a python3 tool call row")
                if rid is not None:
                    g = page.locator(f'#sbw g.wr[data-r="{rid}"]'); g.scroll_into_view_if_needed(); bb = g.bounding_box()
                    page.mouse.click(bb["x"] + 200, bb["y"] + bb["height"] / 2); page.wait_for_timeout(500)
                    txt = d.inner_text()
                    need(txt.startswith("python3") and d.locator("svg.sbfl").count() == 1, f"a click on the python3 row draws that command's flame: {txt[:100]!r}")
                    rows_ok = page.evaluate("""(() => { const K = R.sbx.K, c = SBV.sel.sel.c, set = new Set([c]); const walk = (x) => { for (const k of R.sbx.kids.get(x) || []) { set.add(k); walk(k); } }; walk(c);
                        const js = (R.sbx.stk.get(SBV.cur.g) || []).filter((j) => K.cmd[j] != null && set.has(K.cmd[j])); return js.map((j) => K.stacks[K.stack[j]].map((f) => K.frames[f]).join(';')); })()""")
                    need(rows_ok and all(args.cmd_frame in x for x in rows_ok), f"the python3 command's flame holds the tool's frames only ({len(rows_ok)} rows)")
                    d.screenshot(path=str(out / f"stacks-command{sfx}.png"))
                # a sandbox left out of 1 in N says so and how to change it (the fixture's server ran with N = 3)
                other = page.evaluate("(() => { const S = R.sbx.S, i = S.stk.findIndex((x, i) => x == null && R.sbx.byRo.has(S.ro[i])); return i < 0 ? null : S.ro[i]; })()")
                need(other is not None, "a rollout's sandbox was not sampled")
                if other is not None:
                    page.evaluate(f"sbxOpen({other}); SBV.sel = SBV.allRows[0]; sbxWaterfall(); sbxDetail()"); page.wait_for_timeout(400)
                    txt = d.inner_text()
                    need("No CPU stacks for this sandbox: this run sampled 1 sandbox in 3 (AGPROF_SANDBOX_STACKS=3). Set AGPROF_SANDBOX_STACKS=1 to sample every sandbox." in txt, f"an unsampled sandbox gives the run's N and how to sample every sandbox: {txt[-200:]!r}")
                    d.screenshot(path=str(out / f"stacks-none{sfx}.png"))
                # One rollout opened from its tab with none chosen: the first rollout in the list's order that has stacks
                st = page.evaluate("""(() => { Object.assign(SBV, {sort: 'id', desc: true, lvl: null, at: null, cur: null}); const first = sbxList()[0]; sbxShow('ro', false);
                    const S = R.sbx.S, has = (r) => !!(S.stk[r.i] && S.stk_n[r.i]); const r = { first: has(first), cur: SBV.cur && has(SBV.cur), want: sbxList().find(has).id, got: SBV.cur && SBV.cur.id };
                    SBV.sort = 'wall'; return r; })()""")
                need(not st["first"] and st["cur"] and st["got"] == st["want"], f"One rollout defaults to the first rollout with stacks, not the first in the list ({st})")
                page.evaluate(f"sbxOpen({ro})"); page.wait_for_timeout(400)
            # "Show on the timeline": back to the timeline, the rollout pinned and in view, the drilldown left as it is
            page.locator("#d-pane .sbx-tl").click(); page.wait_for_timeout(800)
            st = page.evaluate("({pin: TOOLS.pin && TOOLS.pin.t0, t0: SBV.cur.t0, inView: VIEW[0] <= SBV.cur.t0 && SBV.cur.t1 <= VIEW[1] + 1e-6, top: document.querySelector('#tlcard').getBoundingClientRect().top, sel: selNode, tab: DRILL.tab, svg: !!document.querySelector('#d-pane #sbw svg')})")
            need(st["pin"] == st["t0"] and st["inView"] and abs(st["top"]) < 5 and st["sel"] == "sandboxes" and st["tab"] == "ro" and st["svg"], f"Show on the timeline scrolls to the timeline with the rollout pinned, the drilldown kept ({st})")
            page.locator("#tlcard").screenshot(path=str(out / f"timeline-rollout{sfx}.png"))
            if scheme == "light":  # a rollout on a sandbox with an aligned clock, and one with durations only
                for clk in ("sb", "dur"):
                    other = page.evaluate(f"(() => {{ const S = R.sbx.S, i = S.clk.findIndex((c, i) => c === '{clk}' && R.sbx.byRo.has(S.ro[i]) && S.n_cmd[i]); return i < 0 ? null : S.ro[i]; }})()")
                    if other is None: continue
                    page.evaluate(f"sbxOpen({other}); SBV.sel = SBV.allRows[0]; sbxWaterfall(); sbxDetail()"); page.wait_for_timeout(500)
                    page.locator("#sbw").screenshot(path=str(out / f"one-rollout-clock-{clk}.png"))
                    note = page.locator("#sbd").inner_text()
                    need(("aligned to" if clk == "sb" else "durations only") in note, f"the {clk} sandbox's detail gives its clock: {note[:160]!r}")
            page.close()
        b.close()
finally:
    srv.terminate()
print(f"problems: {len(errors)}")
for e in errors[:30]: print("  ", e)
sys.exit(1 if errors else 0)
