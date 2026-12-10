"""Open a bundle with sandboxes in the real viewer (headless Chromium) and fail on any console error. Checks the
sandboxes lane on the timeline (and that a click on it lists the rollouts alive there in the drilldown), the drilldown's
Sandboxes section: All rollouts (summary, the phase bar, every rollout as a row, the long/open/failed commands, the
collapsed details) and One rollout (the waterfall: phases, commands, processes, exit codes, folding, zoom; the detail
panel and its flame); every way into the section (the lane, Tools -> Slowest rollouts, Tools -> One rollout, a
long/open/failed command) and "Show on the timeline" back out; takes screenshots in light and dark. On every rollout:
the phases and the time outside them add up to its wall and every view gives the same numbers, a recorded stop has its
stop call, the agent run has its waterfall row and its track, and an agent process sits in the agent run's command.
Then the pager, the keyboard, and the waterfall at phone width.

    python sbx_view_check.py <shots_dir> <bundle> [--ro N] [--min-cmds N] [--calls start,stop,...] [--quick]

--ro: the rollout to open (default: the one with the most commands inside); --min-cmds: command rows One rollout must
have (0 for a bundle with no inside records); --calls: names the Tools -> Calls table must list; --stacks: the rollout
has stacks: check its flame, the flame of its `python3` tool call (a click on that command's row) and the stacks note;
--quick: only the checks on every rollout, the pager, the keyboard and phone width (a real capture's bundle);
--envsrv N: the bundle has N OpenEnv servers with loop stalls: their lane ("OpenEnv server event loop"; several: one
summary row that opens into one row per server), the hover on a stall, a click into a server's view (its totals, the
blocked time by cause, the stalls' strip, a cause filtering it, a stall open with its stack, back to the timeline), with several the table of servers (sort, previous / next round, back to the
table), the line in Sandboxes -> All rollouts; --envsrv-stacks: the first server sampled itself (its Event loop flame tab: flame, self time, idle).
"""
import argparse, os, socket, subprocess, sys, time, zlib
from pathlib import Path
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("shots"); ap.add_argument("bundle")
ap.add_argument("--ro", type=int); ap.add_argument("--min-cmds", type=int, default=1); ap.add_argument("--calls", default="")
ap.add_argument("--stacks", action="store_true"); ap.add_argument("--quick", action="store_true")
ap.add_argument("--slow", type=int, choices=(0, 1), help="1: All rollouts must show a slow start or install finding, 0: must not")
ap.add_argument("--cmd-frame", default="fib (solve.py", help="with --stacks: a frame every stack of the python3 tool call holds")
ap.add_argument("--stacks-off", type=int, default=1, help="with --stacks: 1 when a sandbox's stacks went off (ptrace denied)")
ap.add_argument("--cap", type=int, default=0, help="the MAX_CONCURRENT_ENVS the lane must draw (0: none, no dashed line); several servers: their sum")
ap.add_argument("--cap-label", default="", help="text the sandboxes lane's cap label must hold (several servers: 'sandbox cap: 3 servers × 4 = 12')")
ap.add_argument("--envsrv", type=int, default=0, help="OpenEnv servers with loop stalls the bundle has (0: do not check)")
ap.add_argument("--envsrv-stacks", action="store_true", help="with --envsrv: the first server has its CPU stacks")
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

# every rollout, from the bundle and the views' own functions; each list names up to 5 rollouts that break a rule
EVERY = """(() => { const X = R.sbx, S = X.S, C = X.C, P = X.P, bad = {}, add = (k, id) => { if ((bad[k] ||= []).length < 5) bad[k].push(id); };
  for (const r of X.ros) {
    const ext = X.ext.get(r.g) || {}, run = C ? (X.all.get(r.g) || []).find((c) => C.run[c]) : null, T = sbTrack(r), segs = sbPhaseSegs(r, T);
    // a sandbox whose stop the sandboxes table has keeps its host calls, the stop included (none cut at the trainer's end)
    if (S.t_down1[r.i] != null && !ext.teardown) add('stop call missing', r.id);
    // the phases and the time outside them add up to the wall; the headline's cut gives the same numbers
    if (Math.abs(Object.values(r.ph).reduce((a, v) => a + v, 0) - r.wall) > 0.005) add('phases do not add up to the wall', r.id);
    const by = {}; for (const s of segs) { const k = SB_GAP[s.k] && s.k !== 'wait' ? 'out' : s.k; by[k] = (by[k] || 0) + s.v; }
    if (Object.keys(r.ph).some((k) => Math.abs((by[k] || 0) - r.ph[k]) > 1e-9)) add('headline differs from the list', r.id);
    if (segs.some((s) => s.k === 'post') && !ext.teardown) add('"after the sandbox stopped" with no stop', r.id);
    if (run != null && !T) add('agent run with no track', r.id);
    // the waterfall: the agent run has its row, a phase row's wall is the list's number
    const rows = [], walk = (xs) => { for (const x of xs) { rows.push(x); walk(x.children); } }; walk(sbRows(r));
    if (run != null && !rows.some((x) => x.kind === 'cmd' && x.sel.c === run)) add('agent run with no waterfall row', r.id);
    // with one lane per agent, a sandbox's phase rows are its agent's numbers
    const ph = (x) => (r.lanes ? r.lanes.find((l) => l.gs.includes(x.g)) : r).ph;
    if (rows.some((x) => x.kind === 'phase' && Math.abs(x.dur - ph(x)[x.ph] - (x.ph === 'start' ? ph(x).wait : 0)) > 1e-9)) add('waterfall phase differs from the list', r.id);
    // an agent process sits in the agent run's command (never the box's exec server, with no agent run)
    if (P) for (let p = 0; p < P.sb.length; p++) if (P.sb[p] === r.g && P.agent[p] && !(P.cmd[p] != null && C.run[P.cmd[p]])) add('agent process outside an agent run', r.id);
  }
  return { n: X.ros.length, bad }; })()"""

def every_rollout(page):
    res = page.evaluate(EVERY)
    for k, ids in res["bad"].items():
        need(False, f"{k}: rollouts {ids}")
    need(not res["bad"], f"every rollout ({res['n']}): phases add up to the wall in every view, stops kept, agent runs drawn, agents inside their run")

def pager_keys_phone(page, b):
    # the pager: 50 a page; next page, open a rollout, back lands on its page (a list shorter than two pages is
    # repeated in place to get one)
    pg = page.evaluate("""(() => { const X = R.sbx, base = X.ros.slice(); let nid = 1e6;
      while (X.ros.length <= SB_PAGE) for (const r of base) { const q = { ...r, id: nid++ }; X.ros.push(q); X.byRo.set(q.id, q); }
      Object.assign(SBV, { sort: 'id', desc: false, lvl: null, at: null, page: 0 }); sbxShow('all', false);
      const rows = () => [...document.querySelectorAll('#d-pane tr[data-ro]')], res = { n: X.ros.length, rows0: rows().length };
      document.querySelector('.sbx-pg[data-p="1"]').click(); const r = rows().pop(), id = +r.dataset.ro;
      res.page1 = SBV.page; r.focus(); r.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      res.opened = [SBV.cur && SBV.cur.id, id, DRILL.tab]; document.querySelector('.sbx-back').click();
      res.back = [SBV.page, rows().some((x) => +x.dataset.ro === id)];
      const sb = document.querySelector('#d-pane th .sbx-sort[data-s="wall"]'); res.sortBtn = !!sb && sb.tagName === 'BUTTON'; sb.click(); res.sorted = [SBV.sort, SBV.page];
      return res; })()""")
    print("pager", pg)
    need(pg["rows0"] == 50 and pg["page1"] == 1, f"All rollouts shows 50 a page ({pg['rows0']} rows of {pg['n']})")
    need(pg["opened"][0] == pg["opened"][1] and pg["opened"][2] == "ro", f"Enter on a focused row opens its rollout ({pg['opened']})")
    need(pg["back"] == [1, True], f"back from a rollout opened on page 2 lands on page 2, with its row ({pg['back']})")
    need(pg["sortBtn"] and pg["sorted"] == ["wall", 0], f"sort headers are buttons; sorting goes back to the first page ({pg['sorted']})")
    # the waterfall: a focused row takes Enter
    kb = page.evaluate("""(() => { sbxOpen(R.sbx.ros[0].id); const g = [...document.querySelectorAll('#sbw g.wr[tabindex]')][1]; if (!g) return null;
      g.focus(); g.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      return [SBV.sel && SBV.sel.id, +g.dataset.r, document.activeElement && document.activeElement.closest('#sbw') != null]; })()""")
    need(kb is not None and kb[0] == kb[1] and kb[2], f"a waterfall row takes the focus and Enter selects it ({kb})")
    page.reload(); page.wait_for_function("(window.AGPROF_SHOWN || 0) >= 1", timeout=60000)
    # phone width: the waterfall's bars start on screen, and filters left from the lane are cleared by "Show the sandboxes"
    ph = b.new_page(viewport={"width": 390, "height": 900}, device_scale_factor=2)
    ph.goto(page.url); ph.wait_for_function("(window.AGPROF_SHOWN || 0) >= 1", timeout=60000); ph.wait_for_timeout(400)
    w = ph.evaluate("""(() => { sbxOpen(R.sbx.ros[0].id); const s = document.querySelector('#sbw svg'), box = document.querySelector('#sbw');
      return { svg: +s.getAttribute('width'), box: box.clientWidth, x0: SBV.geo.X0, scroll: document.documentElement.scrollWidth - innerWidth }; })()""")
    need(w["svg"] <= w["box"] + 1 and w["svg"] - w["x0"] >= 120, f"at 390 px the waterfall fits its box with at least 120 px of bars ({w})")
    ph.locator("#sbw").screenshot(path=str(out / "waterfall-390.png"))
    ph.close()
    f = page.evaluate("""(() => { SBV.at = 1e9; SBV.lvl = 'x'; goTo({ sbx: true }); return [SBV.at, SBV.lvl, document.querySelectorAll('#d-pane tr[data-ro]').length > 0]; })()""")
    need(f == [None, None, True], f"a finding's 'Show the sandboxes' clears the list's filters ({f})")
def envsrv_check(page, sfx):
    """The OpenEnv servers' lane (one row; several servers: a summary row that opens into one row per server), its hover
    and click, the drilldown's one OpenEnv entry (a table of servers when there are several; previous / next and back
    to the table), each server's view, and the line in Sandboxes -> All rollouts."""
    n = args.envsrv
    rows = page.evaluate("TL.rows.filter((r) => r.kind === 'envsrv').map((r) => r.label)")
    want = ["OpenEnv server event loop"] if n == 1 else [f"▸ OpenEnv server event loop ({n} servers)"]
    need(rows == want, f"the timeline has {'one row' if n == 1 else 'one summary row, collapsed'} for the OpenEnv servers ({rows})")
    need(page.evaluate("TL.rows.some((r) => r.label === 'TRL rollout worker event loop') || !R.series.queue?.loop_lag_s") and page.evaluate("!TL.rows.some((r) => r.label === 'event loop lag')"),
         "the rollout worker's loop lane is named 'TRL rollout worker event loop'")
    t, d = page.evaluate("(() => { const s = R.srv[0], l = s.lag.slice().sort((a, b) => b[1] - a[1])[0]; return l; })()")
    page.evaluate(f"setView({t} - 20, {t + d} + 20, true)"); page.wait_for_timeout(400)

    def at(kind_or_label):
        page.locator("#lanes").scroll_into_view_if_needed(); box = page.locator("#lanes").bounding_box()
        y = page.evaluate(f"(() => {{ const r = TL.rows.find((r) => r.kind === 'envsrv' && (r.label === {kind_or_label!r} || {kind_or_label!r} === '*')); return r.y + r.h / 2; }})()")
        x = page.evaluate(f"TL.lab + (({t + d / 2} - VIEW[0]) / (VIEW[1] - VIEW[0])) * (TL.w - TL.lab - 8)")
        return box["x"] + x, box["y"] + y

    x, y = at("*")
    page.mouse.move(x, y); page.wait_for_timeout(300)
    tip = page.locator("#tip").inner_text()
    need("blocked" in tip.split("\n")[1], f"hovering the longest stall says the loop was blocked ({tip[:120]!r})")
    page.locator("#tlcard").screenshot(path=str(out / f"envsrv-lane{sfx}.png"))
    if n > 1:
        x, y = at("*"); page.mouse.click(x, y); page.wait_for_timeout(400)
        rows = page.evaluate("TL.rows.filter((r) => r.kind === 'envsrv').map((r) => r.label)")
        need(rows == [f"▾ OpenEnv server event loop ({n} servers)"] + [f"OpenEnv server {i}" for i in range(n)], f"a click on the summary row shows one row per server ({rows})")
        page.locator("#tlcard").screenshot(path=str(out / f"envsrv-lanes-open{sfx}.png"))
        x, y = at("OpenEnv server 0")
    else:
        x, y = at("*")
    page.mouse.click(x, y); page.wait_for_timeout(600)
    st = page.evaluate("({sel: selNode, cur: SRVV.cur, title: document.querySelector('#d-title').innerText, tabs: [...document.querySelectorAll('#d-tabs button')].map((b) => b.innerText), pick: [...document.querySelectorAll('#d-pick button')].filter((b) => /OpenEnv/.test(b.innerText)).map((b) => [b.innerText, b.getAttribute('aria-pressed')]), pane: document.querySelector('#d-pane').innerText, stalls: document.querySelectorAll('#d-pane .loop-strip rect').length})")
    pick = "OpenEnv server" if n == 1 else f"OpenEnv servers ({n})"
    need(st["sel"] == "envsrv" and st["pick"] == [[pick, "true"]], f"the drilldown picker has one entry for the OpenEnv servers, open ({st['pick']})")
    need(st["title"] == ("OpenEnv server" if n == 1 else "OpenEnv server 0"), f"a click on a server's row opens that server's view ({st['title']!r})")
    need(st["tabs"] == (["Event loop stalls", "Event loop flame"] if args.envsrv_stacks else ["Event loop stalls"]), f"the server view's tabs ({st['tabs']})")
    need("stalls in the window" in st["pane"] and "blocked" in st["pane"] and "longest" in st["pane"] and st["stalls"] >= 1, f"Event loop stalls: one line of totals and the stalls on the time strip ({st['stalls']} drawn)")
    page.locator("#drill").screenshot(path=str(out / f"envsrv-loop{sfx}.png"))
    page.evaluate("zoomTo(0, 1e6)"); page.wait_for_timeout(400)
    # the stall open by default is the longest; a click on another mark of the strip opens that one
    L = "R.srv[0].stalls || {stalls: R.srv[0].lag.map(([t, d]) => ({t, d}))}"
    i_long = page.evaluate(f"(() => {{ const a = ({L}).stalls.slice().sort((x, y) => x.t - y.t); return a.indexOf(a.reduce((x, y) => (y.d > x.d ? y : x))); }})()")
    need(page.evaluate("LOOPV.envsrv_0.sel") == i_long and page.locator("#d-pane .loop-open").count() == 1, f"the longest stall is open ({page.evaluate('LOOPV.envsrv_0.sel')} vs {i_long})")
    if page.evaluate("!!R.srv[0].stalls"):  # stalls with stacks: blocked time by cause, the strip, one open with its stack as a flame
        pane = page.locator("#d-pane").inner_text()
        need("Blocked time by cause" in pane and "Stalls over the window" in pane and page.locator("#d-pane .loop-fns tr[data-fn]").count() >= 1, "Event loop stalls gives the blocked time by cause and the strip")
        det = page.locator("#d-pane .loop-open").inner_text()
        need(page.locator("#d-pane .loop-open canvas.loop-flame").count() == 1 or (args.quick and "No stack recorded for this stall." in det), f"the open stall draws its stack as a flame ({det[:160]!r})")
        if not args.quick:
            need("_untar (harbor/environments/base.py)" in pane and "Task-12: Trial.run" in det and "on CPU 80%" in det and "57 samples" in det,
                 f"the open stall gives its cause, task, CPU split and samples ({det[:200]!r})")
            # the flame's frames on the left edge, root to leaf: the _untar frame holds 45 of the 57 samples
            box = page.locator("#d-pane canvas.loop-flame").bounding_box(); tips = []
            for k in range(8):
                page.mouse.move(box["x"] + 10, box["y"] + 19 * k + 9); page.wait_for_timeout(60); tips.append(page.locator("#tip").inner_text())
            need(any("_untar" in x and "45 of 57 samples" in x for x in tips), f"hovering the stall's flame gives the cause frame's samples ({[x[:60] for x in tips]})")
            page.mouse.move(0, 0)
        # the causes' blocked times add up to the blocked total (every row shown)
        if page.locator("#d-pane .loop-fns tr[data-fn]").count() < 12:
            sec = lambda x: float(x.split()[0]) / (1000 if x.split()[1] == "ms" else 1)
            rows = page.evaluate("[...document.querySelectorAll('#d-pane .loop-fns tr[data-fn] td:nth-child(3)')].map((t) => t.innerText)")
            tot = page.evaluate("document.querySelector('#d-pane p b:nth-of-type(2)').innerText")
            need(abs(sum(sec(r) for r in rows) - sec(tot)) <= 0.01 + 0.005 * len(rows) + 0.01 * sec(tot), f"the causes add up to the blocked total ({rows} vs {tot})")
        page.locator("#drill").screenshot(path=str(out / f"envsrv-stall-open{sfx}.png"))
        other = page.evaluate(f"[...document.querySelectorAll('#d-pane .loop-strip rect')].map((r) => +r.dataset.i).find((i) => i !== {i_long})")
        if other is not None:
            page.locator(f'#d-pane .loop-strip rect[data-i="{other}"]').click(); page.wait_for_timeout(300)
            need(page.evaluate("LOOPV.envsrv_0.sel") == other, f"a click on a mark of the strip opens that stall ({other})")
        # a click on a cause dims the strip's other stalls and opens one of its own; a second click shows all again
        fn, ids = page.evaluate("(() => { const tr = document.querySelector('#d-pane .loop-fns tr[data-fn]'); return [tr.dataset.fn, tr.querySelector('td:last-child').innerText]; })()")
        page.locator("#d-pane .loop-fns tr[data-fn]").nth(0).click(); page.wait_for_timeout(300)
        lit = page.locator("#d-pane .loop-strip rect:not(.off)").count(); allr = page.locator("#d-pane .loop-strip rect").count()
        need(f"Cause {fn}" in page.locator("#d-pane .loop-open").inner_text(), f"the stall opened by a click on a cause is counted under that cause ({fn!r})")
        need(lit == int(ids.split()[0]) and (lit < allr or page.locator("#d-pane .loop-fns tr[data-fn]").count() == 1) and page.evaluate("!document.querySelector(`#d-pane .loop-strip rect[data-i='${LOOPV.envsrv_0.sel}']`).classList.contains('off')"),
             f"a click on a cause leaves only its stalls lit on the strip and opens one of them ({fn!r}: {lit} of {allr} lit, {ids})")
        if not args.quick:
            need(lit == 40, f"the fixture's 40 short stalls share one cause ({lit})")
        page.locator("#drill").screenshot(path=str(out / f"envsrv-cause{sfx}.png"))
        page.locator("#d-pane .loop-fns tr[data-fn]").nth(0).click(); page.wait_for_timeout(300)
        need(page.locator("#d-pane .loop-strip rect.off").count() == 0, "a second click on the cause lights every stall again")
        if page.evaluate("!!R.loop_stalls"):
            page.evaluate("select('rollout'); zoomTo(0, 1e6)"); page.wait_for_timeout(400)
            tabs = page.evaluate("[...document.querySelectorAll('#d-tabs button')].map((b) => b.innerText)")
            fl = page.evaluate("!!R.flames?.rollout")
            need("Event loop stalls" in tabs and ("Event loop flame" in tabs) == fl, f"the rollout worker has its Event loop stalls tab, and its flame tab when it has CPU stacks ({tabs})")
            page.locator('#d-tabs button[data-k="loop"]').click(); page.wait_for_timeout(300)
            if not args.quick:
                need("score (reward.py)" in page.locator("#d-pane").inner_text(), "the rollout worker's stalls name their function")
            page.locator("#drill").screenshot(path=str(out / f"rollout-loop{sfx}.png"))
            if fl:  # the loop thread's flame: the rollout worker's flame zoomed on its loop thread
                page.locator('#d-tabs button[data-k="loopflame"]').click(); page.wait_for_timeout(400)
                cr = page.evaluate("[!!document.querySelector('#d-pane canvas.flame'), document.querySelector('#d-pane .crumbs').innerText]")
                need(cr[0] and cr[1].endswith(page.evaluate("loopThread(R.loopStalls)")), f"Event loop flame opens on the loop thread ({cr})")
                page.locator("#drill").screenshot(path=str(out / f"rollout-loopflame{sfx}.png"))
            page.evaluate("select('envsrv'); zoomTo(0, 1e6)"); page.wait_for_timeout(300)
    page.locator(f'#d-pane .loop-strip rect[data-i="{i_long}"]').click(); page.wait_for_timeout(300)
    page.locator("#d-pane .loop-at").first.click(); page.wait_for_timeout(500)
    v = page.evaluate(f"[VIEW[0] <= {t} && {t + d} <= VIEW[1], VIEW[1] - VIEW[0]]")
    need(v[0] and v[1] < 120, f"'show on the timeline' zooms onto the longest stall ({v})")
    if args.envsrv_stacks:
        page.locator('#d-tabs button[data-k="cpu:envsrv_0"]').click(); page.wait_for_timeout(600)
        c = page.evaluate("({canvas: !!document.querySelector('#d-pane canvas.flame'), rows: document.querySelectorAll('#d-pane .selftop tr').length - 1, text: document.querySelector('#d-pane').innerText.slice(0, 900)})")
        need(c["canvas"] and c["rows"] >= 1 and "event loop idle" in c["text"] and "thread only" in c["text"], f"Event loop flame: the loop thread's flame and self time, with its idle share ({c['rows']} self-time rows)")
        page.locator("#drill").screenshot(path=str(out / f"envsrv-stacks{sfx}.png"))
    if n > 1:
        page.locator('#d-pick button[data-n="envsrv"]').click(); page.wait_for_timeout(500)
        tb = page.evaluate("({tab: DRILL.tab, rows: [...document.querySelectorAll('#d-pane tr[data-srv]')].map((r) => +r.dataset.srv)})")
        need(tb["tab"] == "all" and sorted(tb["rows"]) == list(range(n)), f"the picker's entry opens the table, one row per server ({tb})")
        page.locator("#drill").screenshot(path=str(out / f"envsrv-table{sfx}.png"))
        page.locator('#d-pane .srv-sort[data-s="i"]').click(); page.wait_for_timeout(300)
        order = page.evaluate("[...document.querySelectorAll('#d-pane tr[data-srv]')].map((r) => +r.dataset.srv)")
        need(order == list(range(n)), f"a header sorts the table ({order})")
        page.locator("#d-pane tr[data-srv]").first.click(); page.wait_for_timeout(400)
        seen = [page.evaluate("SRVV.cur")]
        for _ in range(n):
            page.locator("#d-pane .srv-next").click(); page.wait_for_timeout(300); seen.append(page.evaluate("SRVV.cur"))
        need(seen == list(range(n)) + [0], f"next › goes through every server in the table's order and round ({seen})")
        page.locator("#d-pane .srv-prev").click(); page.wait_for_timeout(300)
        need(page.evaluate("SRVV.cur") == n - 1, "‹ previous goes back round to the last server")
        page.locator("#d-pane .srv-back").click(); page.wait_for_timeout(300)
        back = page.evaluate("({cur: SRVV.cur, tab: DRILL.tab, rows: document.querySelectorAll('#d-pane tr[data-srv]').length})")
        need(back == {"cur": None, "tab": "all", "rows": n}, f"← All OpenEnv servers lands on the table ({back})")
        if args.envsrv_stacks:  # previous / next from the flame: the same tab on a server that has stacks, else its event loop
            page.evaluate("srvOpen(0)"); page.wait_for_timeout(300)
            page.locator('#d-tabs button[data-k="cpu:envsrv_0"]').click(); page.wait_for_timeout(400)
            has = page.evaluate("R.srv.map((s) => !!R.flames?.[s.key])")
            page.locator("#d-pane .srv-next").click(); page.wait_for_timeout(400)
            nx = page.evaluate("[SRVV.cur, DRILL.tab]")
            need(nx == [1, "cpu:envsrv_1" if has[1] else "loop"], f"next › from Event loop flame keeps it where the server has one, else Event loop stalls ({nx}, stacks {has})")
            page.evaluate("srvOpen(0)"); page.wait_for_timeout(300)
            page.locator('#d-tabs button[data-k="cpu:envsrv_0"]').click(); page.wait_for_timeout(400)
            page.locator("#d-pane .srv-prev").click(); page.wait_for_timeout(400)
            pv = page.evaluate("[SRVV.cur, DRILL.tab, !!document.querySelector('#d-pane canvas.flame')]")
            need(pv == [n - 1, f"cpu:envsrv_{n - 1}" if has[n - 1] else "loop", has[n - 1]], f"‹ previous from Event loop flame likewise ({pv}, stacks {has})")
            page.locator("#drill").screenshot(path=str(out / f"envsrv-stacks-prev{sfx}.png"))
            page.evaluate("SRVV.cur = null; select('envsrv'); DRILL.tab = 'all'; renderDrill()"); page.wait_for_timeout(300)
            cells = page.evaluate("[...document.querySelectorAll('#d-pane tr[data-srv] td:first-child')].map((t) => t.innerText)")
            need(all("host " in c and "pid " in c for c in cells) or all("host " not in c for c in cells), f"the table names each server by host index and pid ({cells})")
            heads = page.evaluate("[...document.querySelectorAll('#d-pane .srv-tab th')].map((t) => t.innerText)")
            need(all(any(h.startswith(w) for h in heads) for w in ("loop busy", "loop thread CPU", "blocked, total", "longest stall", "stalls")), f"the table carries each loop's busy share, thread CPU and stalls ({heads})")
    if page.evaluate("!!(R.sbx && R.sbx.ros.length)"):
        page.evaluate("sbxShow('all', false)"); page.wait_for_timeout(400)
        need("event loop:" not in page.locator("#d-pane").inner_text(), "Sandboxes -> All rollouts leaves the OpenEnv servers' event loops to their own section")
        slow = page.evaluate("sbxShow('all', false), [...document.querySelectorAll('#d-pane .sbx-cov')].map((e) => e.innerText).filter((x) => x.startsWith('slow start'))")
        for s in slow:
            need(not any(w in s for w in ("apt", "pip", "Pre-bake", "usually")), f"the slow finding states measured facts only ({s[:160]!r})")
        if slow:
            page.locator("#d-pane .sbx-cov").filter(has_text="slow start").first.screenshot(path=str(out / f"envsrv-slow-chip{sfx}.png"))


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
            if scheme == "light" and page.evaluate("!!(R.sbx && R.sbx.ros.length)"):
                every_rollout(page)
                if args.slow is not None:
                    n = page.evaluate("sbxShow('all', false), [...document.querySelectorAll('#d-pane .sbx-cov')].filter((e) => e.innerText.startsWith('slow start')).length")
                    need((n > 0) == bool(args.slow), f"All rollouts {'shows' if args.slow else 'has no'} slow start or install finding ({n})")
                if args.quick:
                    pager_keys_phone(page, b)
            if args.envsrv and args.quick:
                envsrv_check(page, sfx)
            if args.quick:
                page.close(); break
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
            if args.cap_label:
                lbl = page.evaluate("(() => { const c = sbCap(); return [c.envsTxt, document.querySelector('#d-pane') ? 1 : 0, sbLaneLegend()]; })()")
                need(args.cap_label == lbl[0] and args.cap_label in lbl[2], f"the cap reads {args.cap_label!r} on the lane and in its legend ({lbl[0]!r})")
            # minutes and seconds carry: 119.7 s is 2m 0s, never 1m 60s
            fm = page.evaluate("[fmtS(59.97), fmtS(119.7), fmtS(3599.7), fmtS(59.6), fmtS(61.2)]")
            need(fm == ["1m 0s", "2m 0s", "1h 0m", "59.6 s", "1m 1s"], f"fmtS rounds seconds into minutes and hours ({fm})")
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
            q = page.evaluate(f"(() => {{ const a = R.series.queue?.in_flight; if (!a) return null; const k = idxAt({t_mid}); return [a[k], stateAt({t_mid}).rollouts]; }})()")
            if q is not None and q[0] is not None:
                need(q[0] == q[1], f"rollouts running in the hover is the worker's own count, not the requests it sent (worker {q[0]}, hover {q[1]})")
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
            need(nrow == min(50, info["rollouts"]), f"All rollouts has one row per rollout, 50 a page ({nrow} of {info['rollouts']})")
            need("outside" in page.locator("#d-pane table.sbx-ro thead").inner_text(), "All rollouts has an outside column")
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
                # ---- turn by turn: a row per turn on one time axis, in time order, every segment at its real start
                tl = page.evaluate("""(() => { const T = SBV.track, rows = [...document.querySelectorAll('#sbtl g.tlr')];
                  // the chart's axis, from its first and last rows' spans
                  const sp = (g) => g.querySelector('rect.tspan'), a = rows[0], z = rows[rows.length - 1], xa = +sp(a).getAttribute('x'), xz = +sp(z).getAttribute('x') + +sp(z).getAttribute('width');
                  const G = { x: (t) => xa + ((t - +a.dataset.t0) / (+z.dataset.t1 - +a.dataset.t0)) * (xz - xa) };
                  const part = (k) => { const e = document.querySelector(`#sbturns .tl-tot [data-part="${k}"]`); return e ? +e.dataset.s : null; };
                  const segs = [...document.querySelectorAll('#sbtl rect.seg')], off = segs.map((r) => Math.abs(+r.getAttribute('x') - G.x(T.seq[+r.dataset.i].t0)));
                  const inRow = rows.map((g) => [...g.querySelectorAll('rect.seg')].map((r) => T.seq[+r.dataset.i]));
                  return {labels: rows.map((g) => g.querySelector('text').textContent), t0: rows.map((g) => +g.dataset.t0), x0: rows.map((g) => +g.querySelector('rect.tspan').getAttribute('x')),
                    span: rows.reduce((s, g) => s + +g.dataset.t1 - +g.dataset.t0, 0), maxOff: arrMax(off, 0), nSeg: segs.length, seq: T.seq.length,
                    // a turn's segments: its model call and its commands start inside the turn
                    inside: inRow.every((its, q) => its.filter((x) => x.kind !== 'own').every((x) => x.t0 >= +rows[q].dataset.t0 - 1e-9 && x.t0 <= +rows[q].dataset.t1 + 1e-9)),
                    modelFirst: inRow.every((its) => { const m = its.find((x) => x.kind === 'model'); return !m || its.every((x) => x.kind === 'own' || x.t0 >= m.t0 - 1e-9); }),
                    own: [...document.querySelectorAll('#sbtl rect.seg[data-d]')].reduce((s, r) => s + +r.dataset.d, 0), totOwn: T.tot.own, win: T.tot.win,
                    fW: part('win'), fM: part('model'), fT: part('tools'), fO: part('own')}; })()""")
                print("turns", {k: v for k, v in tl.items() if k not in ("labels",)}, tl["labels"][:4])
                labels = tl["labels"]; turns = [l for l in labels if l.startswith("Turn ")]
                need(turns == [f"Turn {k}" for k in range(1, tk["gen"] + 1)], f"turn by turn has a row per model call, turns 1..{tk['gen']} in order ({turns[:6]})")
                need(labels.count("Agent start-up") <= 1 and labels.count("Agent wrap-up") <= 1 and (labels[0] in ("Agent start-up", "Turn 1")) and all(w not in labels or labels[-1] == w for w in ("Agent wrap-up", "No end recorded")), f"start-up is the first row and wrap-up the last ({labels[:2]}…{labels[-1:]})")
                need(all(a <= b + 1e-9 for a, b in zip(tl["t0"], tl["t0"][1:])) and all(a <= b + 0.05 for a, b in zip(tl["x0"], tl["x0"][1:])), "the rows are in time order and step down the axis")
                need(tl["nSeg"] == tl["seq"] and tl["maxOff"] < 0.25, f"every step is drawn once, each at its real start on the axis ({tl['nSeg']} of {tl['seq']}, off by at most {tl['maxOff']:.3f} px)")
                need(tl["inside"] and tl["modelFirst"], "a turn's model call and commands sit inside its row, the model call first")
                need(abs(tl["span"] - tl["win"]) < 1e-6, f"the rows cut the agent run end to end: {tl['span']:.6f} of {tl['win']:.6f}")
                need(abs(tl["own"] - tl["totOwn"]) < 1e-6, f"the own-time segments add up to the agent's own time ({tl['own']:.6f} vs {tl['totOwn']:.6f})")
                need(all(abs(a - b) < 1e-9 for a, b in ((tl["fW"], tk["win"]), (tl["fM"], tk["model"]), (tl["fO"], tk["own"]))) and (tl["fT"] is None) == (tk["tools"] is None) and (tl["fT"] is None or abs(tl["fT"] - tk["tools"]) < 1e-9),
                     "the turn-by-turn total matches the headline split")
                # a click on a turn's row opens it in the side panel; → steps to the next turn
                q2 = labels.index("Turn 2") if "Turn 2" in labels else labels.index(turns[0])
                row = page.locator(f'#sbtl g.tlr[data-q="{q2}"] text').first; row.click(); page.wait_for_timeout(300)
                ph = page.locator("#sbtp .tlp-h").inner_text()
                need(ph.startswith(labels[q2]) and "into the agent run" in ph and page.locator(f'#sbtl g.tlr.sel[data-q="{q2}"]').count() == 1, f"a click on {labels[q2]} opens it in the side panel ({ph!r})")
                pm = page.evaluate(f"(() => {{ const b = SBV.blocks[{q2}]; return {{n: b.cmds.length, m: !!b.m, rows: document.querySelectorAll('#sbtp .tlp-t tr').length, txt: document.querySelector('#sbtp').innerText}}; }})()")
                need(pm["rows"] == pm["n"] and (not pm["m"] or ("tokens" in pm["txt"] and "model call" in pm["txt"])), f"the panel lists the turn's model call and its {pm['n']} command(s)")
                page.locator("#sbtl svg").focus(); page.keyboard.press("ArrowRight"); page.wait_for_timeout(300)
                need(page.evaluate("SBV.turn") == min(q2 + 1, len(labels) - 1) and page.locator("#sbtp .tlp-h").inner_text().startswith(labels[min(q2 + 1, len(labels) - 1)]), "→ on the chart opens the next turn in the panel")
                # the panel's links open a model call or a command in the detail panel, and the track follows
                for kind in ("model", "cmd"):
                    i = page.evaluate(f"(() => {{ const b = SBV.blocks.find((b) => '{kind}' === 'model' ? b.m : b.cmds.length); if (!b) return null; SBV.turn = SBV.blocks.indexOf(b); sbxTurnPanel(); return ('{kind}' === 'model' ? b.m : b.cmds[0]).i; }})()")
                    if i is None: continue
                    page.locator(f'#sbtp a.tlp-go[data-i="{i}"]').first.click(); page.wait_for_timeout(350)
                    h3 = page.locator("#sbd h3").inner_text()
                    need(page.evaluate(f"sbTrackSel() && sbTrackSel().i === {i}") and (h3.startswith("model call · turn") if kind == "model" else h3 == page.evaluate(f"SBV.track.seq[{i}].name")) and page.locator(f'#sbt g.ts.sel[data-i="{i}"]').count() == 1, f"the panel's {kind} link opens its detail and selects it on the track ({h3!r})")
                    seg = page.locator(f'#sbtl rect.seg[data-i="{i}"]'); bb = seg.bounding_box(); page.mouse.move(bb["x"] + min(2, bb["width"] / 2), bb["y"] + bb["height"] / 2); page.wait_for_timeout(200)
                    tip = page.locator("#tip").inner_text()
                    need("into the rollout" in tip and ("tokens" in tip if kind == "model" else "exit code" in tip), f"a {kind} segment on the turn chart has the track's hover card ({tip[:80]!r})")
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
                if args.stacks_off:  # a sandbox whose stacks went off says why in its detail panel
                    off = page.evaluate("(() => { const S = R.sbx.S, i = S.stk.findIndex((x, i) => x === false && R.sbx.byRo.has(S.ro[i])); if (i < 0) return null; sbxOpen(S.ro[i]); SBV.sel = SBV.allRows[0]; sbxDetail(); return document.querySelector('#sbd').innerText; })()")
                    need(off is not None and "CPU stacks off in this sandbox: ptrace denied" in off, f"a sandbox whose stacks went off says why: {(off or '')[-160:]!r}")
                    page.evaluate(f"sbxOpen({ro})"); page.wait_for_timeout(300)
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
            if args.envsrv:
                envsrv_check(page, sfx)
            page.close()
        b.close()
finally:
    srv.terminate()
print(f"problems: {len(errors)}")
for e in errors[:30]: print("  ", e)
sys.exit(1 if errors else 0)
