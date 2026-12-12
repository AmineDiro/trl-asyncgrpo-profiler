# Viewer, CLI and Space

One static page, three ways to give it bundles. No server-side code in any of them.

## CLI

Run `agprof` for every command with one example, and `agprof COMMAND --help` for its flags.

Only `build` needs numpy and only `push`, `pull` and `view --repo` need huggingface_hub; everything else runs on the standard library, so `uvx --from git+https://github.com/AmineDiro/trl-asyncgrpo-profiler agprof view runs/` works on a machine with no ML packages. Importing `trl_asyncgrpo_profile` does not import the capture code (and with it torch) until `profile` or `Steps` is used.

Expected failures (no bundle found, a file that is not a bundle, a missing extra, no access to a repo) print one line saying what to do and exit with code 2.

**`view`** is a small stdlib HTTP server: the viewer files, an `index.json` made from the manifests it finds, and the bundles with Range support. It binds to 127.0.0.1, port 8123, and picks another port if that one is taken. A bundle in an older layout (FORMAT.md) is rewritten once to the current one in a background thread at start, cached in `~/.cache/agprof/upgraded/` (or `$XDG_CACHE_HOME/agprof/upgraded/`) by its path, size and modification time, and that copy is what the page reads; the first request for it waits for the rewrite (38 s for the largest bundle so far, 116 MB). The run index is read ahead in the same way. In an SSH session it prints the `ssh -N -L` line to run on your own machine and does not try to open a browser.

**`annotate`** adds or replaces `findings.json` in a bundle and updates the manifest (`meta.findings`, `meta.label`, `summary.label`, `summary.tag`) so the run index shows the label and tag. The file has the prototype's schema: `label`, `tag`, `intro`, and `items`, each with a heading `h`, a paragraph `p`, and optionally `go` (`steps`, `layer`, `node`, `tab`) with a button text `btn`. `--label` and `--tag` change those two fields and keep the rest. The zip is rewritten to `<bundle>.tmp` and renamed, so an interrupted annotate leaves the bundle as it was.

**`push`** creates the dataset repo if needed (private unless `--public`; an existing repo keeps its visibility), uploads the bundles under `runs/`, and rewrites `index.json` at the repo root in the same commit. The index has one row per `.agprof` in the repo: the manifest's `summary` plus `file`, the bundle's path in the repo. Bundles already in the repo are downloaded to read their manifests. Nothing is uploaded besides the bundles and the index, and bundles carry no host names, paths or user names from the training machine (see FORMAT.md). **`pull`** downloads the repo's bundles and index into a directory.

## Space

```bash
agprof push runs/*.agprof --space me/asyncgrpo-runs [--public] [--title "My runs"]
agprof push --space me/asyncgrpo-runs --remove my-run
```

`push --space` publishes runs as a static Hugging Face Space, in one commit: the viewer files, each bundle, an `index.json` rebuilt from the manifests of every bundle in the Space (those already there plus the new ones), and a `README.md` with the Space front matter (`sdk: static`). The Space is created private unless `--public`; an existing Space keeps its visibility and its title unless `--title` is given. Running it again adds runs, replaces runs with the same file name, and refreshes the viewer files. `--remove` drops a run by its name, label or file name. The command prints the Space URL.

Three things about static Spaces shaped this:

- **Bundles are published as text, in pieces.** Each bundle goes up as `runs/<name>.agprof.pieces/`: the `.agprof` cut into 1 MB pieces, each stored as base64 text (`0000.b64.txt`, ...), and `info.json` with the file's size and the piece length. A static Space serves text files from its own origin, but binary files are kept in the Hub's large-file store and served through a redirect to another origin, where Range requests, CORS and a private Space's access can't be counted on. Pieces need none of that, and the viewer still reads only what it needs: it maps each byte range the zip reader asks for (the directory at the end, then one entry at a time) to the pieces holding it, fetches each piece once and keeps it. Base64 costs a third more bytes per piece fetched. Runs pushed before the pieces (`runs/<name>.agprof.b64.txt`, one file) still open, read whole; pushing such a run again replaces it with pieces. `agprof view` serves real `.agprof` files with Range.
- **The page never navigates.** A private Space is shown in an iframe whose URL carries the access; a reload or a link that changes the page loses it and every request fails. Opening a run, adding a file and forgetting one all redraw in place, and the address bar is updated with `history.replaceState`.
- **No compression and no cache headers** come from a static Space, so what is published is what is downloaded every time: about 150 KB of scripts and, per run opened, the pieces holding its manifest, core sections and the extras of the views shown.

Other ways to give the page runs, which work on any static host:

1. **Add a file.** Drag `.agprof` files onto the page or use "Add .agprof". They are read in the browser with `File.slice`; nothing is uploaded. They are kept in the browser's private file storage (OPFS) when it allows, so they are still listed after a reload, with a "forget" button; when storage is refused the run still opens and is tagged "this session only".
2. **A URL.** `?run=<https url of a .agprof>` for a single bundle anywhere that allows CORS (Range is used when the server supports it).

Not built: `?repo=<dataset repo>` with Hub sign-in in the browser. `agprof view --repo` covers dataset repos from the command line, downloading them to `~/.cache/agprof` (or `$AGPROF_CACHE`).

## Loading

What "fast" means here, as targets to test against. The reader records its own timings (`AG.timing.marks` in the page: directory, manifest, entries read, run object, first paint), and the viewer check prints them.

| Step | Reads | Target |
|---|---|---|
| Run index | one `index.json` (or one manifest per dropped file) | list visible in under 300 ms |
| Open a run | manifest (< 50 KB) + `overview.bin` (< 500 KB) + `steps.json` | timeline and ranked bottlenecks drawn in under 1 s, independent of run length |
| Zoom in | the span, request and series chunks that overlap the window | under 300 ms per chunk, cached |
| Open a drilldown | that flame or `kernels.json` | on demand only |

How:

- **Never read the whole file.** The zip directory is read from the last 64 KB. Each entry is then one slice (local) or one Range request (remote); entries asked for together go out as one request when less than 64 KB lies between them. If a server ignores Range, the reader falls back to the whole file.
- **Only what is on screen, never ahead.** A teams run paints its All teams overview from the manifest and the lean teams index (a few hundred KB), then reads the span, request and series chunks, steps, kernels and flames for the rest of the page. The map, the timeline and the ranked bottlenecks draw from the page overview (`extra/page_overview.json`), the Sandboxes list from `extra/sandbox_overview.json`. The Tools view opens on its Overview as the bundle computed it for the opening window (`extra/tools_overview.json`), with the page; the calls themselves (a million in dp3) are read only for another window, the slot rows or the other Tools tabs. Every other extra (tool calls and rollouts, sandboxes, loop stalls and their dumps, the teams' CPU and stacks, a team's detail chunk with its rounds and agents, the full series and requests) is read when a view first needs it, with a loading line until it lands. Nothing is prefetched: over a forwarded port at 1 MB/s, a background read of every view's data would queue ahead of the view the user just opened.
- **Text gzipped.** `agprof view` gzips the viewer files and `index.json`, and rescans its directories for new bundles at most every 5 s.
- **No parsing for tables.** Column entries become typed arrays over the inflated buffer, and so do the tool table's number columns (a million calls in dp3).
- **No CRC in the browser.** A corrupt entry fails to inflate or to parse; `agprof check` verifies the CRCs.

The page opens on `extra/page_overview.json`: the series in about 2,048 buckets (each its highest sample), and the map's, the ranked bottlenecks' and the header's numbers for the window the page opens on and for the whole run, computed by the builder as the viewer would. Zooming, picking another window, or opening a view of samples or requests (Resources, Load, Requests, the queue) reads the full series and the requests once (`need("detail")`); until then hover readouts show each bucket's highest sample. The Sandboxes list and the sandboxes lane open the same way on `extra/sandbox_overview.json`; one rollout reads the tables. `overview.bin` is still not drawn from ([ROADMAP.md](ROADMAP.md), item 24).

## Robustness

- **Version check.** A bundle with a newer `format` gets a message naming the version needed, not a broken page.
- **Every section is optional.** Each panel asks the reader for its section and draws "not captured" with the reason from `capture.collectors` or `capture.hooks` when it is absent.
- **One bad entry fails one panel.** A chunk that does not inflate or parse is reported in that panel; the rest of the run stays usable.
- **Interrupted runs open.** `capture.complete: false` adds a note under the header; the timeline simply ends where the data ends.
- **Missing samples stay missing.** `NaN` breaks the line; hover says "no sample".
- **Tested on real bundles.** `tests/view.sbatch` opens real bundles in headless Chromium, clicks through every panel and fails on any console error. There are no committed fixture bundles yet ([ROADMAP.md](ROADMAP.md)).
