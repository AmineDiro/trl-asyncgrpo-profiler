# Viewer, CLI and Space

One static page, three ways to give it bundles. No server-side code in any of them.

## CLI

```bash
agprof                                   # the command list, one example each
agprof view [PATH...]                    # local viewer on every bundle under the paths (default: current directory)
agprof view --repo me/profiles           # the same for a Hub dataset repo: pulled to ~/.cache/agprof, then served
agprof ls [PATH...]                      # aligned table: run, tag, date, steps, step time, computing, starved, stale, tok/s, samples/min
agprof check PATH...                     # validate: format, entries, sizes, row order, missing samples per signal, hook status, findings
agprof annotate BUNDLE [FINDINGS.json] [--label L] [--tag T] [--show]
agprof push BUNDLE... --repo me/profiles [--public] [--path-in-repo runs/]
agprof pull --repo me/profiles [DEST]
agprof exec -- vllm serve ...            # start vLLM so py-spy can attach to it (see HOOKS.md)
agprof build CAPTURE_DIR                 # capture dir -> .agprof (automatic at the end of profile())
```

Only `build` needs numpy and only `push`, `pull` and `view --repo` need huggingface_hub; everything else runs on the standard library, so `uvx --from git+https://github.com/AmineDiro/trl-asyncgrpo-profiler agprof view runs/` works on a machine with no ML packages. Importing `trl_asyncgrpo_profile` does not import the capture code (and with it torch) until `profile` or `Steps` is used.

Expected failures (no bundle found, a file that is not a bundle, a missing extra, no access to a repo) print one line saying what to do and exit with code 2.

**`view`** is a small stdlib HTTP server: the viewer files, an `index.json` made from the manifests it finds, and the bundles with Range support. It binds to 127.0.0.1, port 8123, and picks another port if that one is taken. In an SSH session it prints the `ssh -N -L` line to run on your own machine and does not try to open a browser.

**`annotate`** adds or replaces `findings.json` in a bundle and updates the manifest (`meta.findings`, `meta.label`, `summary.label`, `summary.tag`) so the run index shows the label and tag. The file has the prototype's schema: `label`, `tag`, `intro`, and `items`, each with a heading `h`, a paragraph `p`, and optionally `go` (`steps`, `layer`, `node`, `tab`) with a button text `btn`. `--label` and `--tag` change those two fields and keep the rest. The zip is rewritten to `<bundle>.tmp` and renamed, so an interrupted annotate leaves the bundle as it was.

**`push`** creates the dataset repo if needed (private unless `--public`; an existing repo keeps its visibility), uploads the bundles under `runs/`, and rewrites `index.json` at the repo root in the same commit. The index has one row per `.agprof` in the repo: the manifest's `summary` plus `file`, the bundle's path in the repo. Bundles already in the repo are downloaded to read their manifests. Nothing is uploaded besides the bundles and the index, and bundles carry no host names, paths or user names from the training machine (see FORMAT.md). **`pull`** downloads the repo's bundles and index into a directory.

## Space

```bash
agprof push runs/*.agprof --space me/asyncgrpo-runs [--public] [--title "My runs"]
agprof push --space me/asyncgrpo-runs --remove my-run
```

`push --space` publishes runs as a static Hugging Face Space, in one commit: the viewer files, each bundle, an `index.json` rebuilt from the manifests of every bundle in the Space (those already there plus the new ones), and a `README.md` with the Space front matter (`sdk: static`). The Space is created private unless `--public`; an existing Space keeps its visibility and its title unless `--title` is given. Running it again adds runs, replaces runs with the same file name, and refreshes the viewer files. `--remove` drops a run by its name, label or file name. The command prints the Space URL.

Three things about static Spaces shaped this:

- **Bundles are published as text.** Each bundle goes up as `runs/<name>.agprof.b64.txt`, the base64 of the `.agprof`. A static Space serves text files from its own origin, but binary files are kept in the Hub's large-file store and served through a redirect to another origin. Reading a zip there would need Range requests and CORS to work across that redirect, with the access a private Space gives the page. The text form needs none of that: one plain request to the page's origin, read whole. It costs a third more bytes (931 KB for a 699 KB bundle) and gives up partial reads, which is acceptable while bundles are under a megabyte. The reader picks by the file name: `.b64.txt` is read whole, anything else with Range requests. `agprof view` keeps serving real `.agprof` files with Range.
- **The page never navigates.** A private Space is shown in an iframe whose URL carries the access; a reload or a link that changes the page loses it and every request fails. Opening a run, adding a file and forgetting one all redraw in place, and the address bar is updated with `history.replaceState`.
- **No compression and no cache headers** come from a static Space, so what is published is what is downloaded every time: about 150 KB of scripts and one bundle per run opened.

Other ways to give the page runs, which work on any static host:

1. **Add a file.** Drag `.agprof` files onto the page or use "Add .agprof". They are read in the browser with `File.slice`; nothing is uploaded. They are kept in the browser's private file storage (OPFS) when it allows, so they are still listed after a reload, with a "forget" button; when storage is refused the run still opens and is tagged "this session only".
2. **A URL.** `?run=<https url of a .agprof>` for a single bundle anywhere that allows CORS (Range is used when the server supports it).

Not built: `?repo=<dataset repo>` with Hub sign-in in the browser. `agprof view --repo` covers dataset repos from the command line.

## Loading

What "fast" means here, as targets to test against. The reader records its own timings (`AG.timing.marks` in the page: directory, manifest, entries read, run object, first paint), and the viewer check prints them.

| Step | Reads | Target |
|---|---|---|
| Run index | one `index.json` (or one manifest per dropped file) | list visible in under 300 ms |
| Open a run | manifest (< 50 KB) + `overview.bin` (< 500 KB) + `steps.json` | timeline and ranked bottlenecks drawn in under 1 s, independent of run length |
| Zoom in | the span, request and series chunks that overlap the window | under 300 ms per chunk, cached |
| Open a drilldown | that flame or `kernels.json` | on demand only |

How (the first item is built; the rest is the plan for long runs):

- **Never read the whole file.** The zip directory is read from the last 64 KB. Each entry is then one slice (local) or one Range request (remote). If a server ignores Range, the reader falls back to the whole file. Today the page still asks for every entry of the run it opens, and turns the columns back into the objects the drawing code was written for.
- **Overview first.** At full zoom-out every pixel of the timeline covers more time than a bucket, so the overview is all that is needed. Detail chunks are fetched when the window is narrow enough that a bucket is wider than about two pixels, and only for the visible window.
- **No parsing for tables.** Column entries become typed arrays over the inflated buffer. Spans are sorted by start time, so the visible range is a binary search.
- **Inflate and index off the main thread.** A worker owns the bundle reader and posts typed arrays back as transferables. The page stays responsive while a chunk loads.
- **Cache.** Chunks are kept in an LRU (about 200 MB). Remote bundles are immutable once pushed, so their entries are also cached by the browser.

## Robustness

- **Version check.** A bundle with a newer `format` gets a message naming the version needed, not a broken page.
- **Every section is optional.** Each panel asks the reader for its section and draws "not captured" with the reason from `capture.collectors` or `capture.hooks` when it is absent.
- **One bad entry fails one panel.** A chunk that fails its CRC or does not inflate is reported in that panel; the rest of the run stays usable.
- **Interrupted runs open.** `capture.complete: false` shows a banner; the timeline simply ends where the data ends.
- **Missing samples stay missing.** `NaN` breaks the line; hover says "no sample".
- **Tested on real bundles.** The repo keeps three small fixture bundles (complete, interrupted, minimal with only spans). A Playwright job opens each in the viewer, clicks through every panel and fails on any console error. The prototype already has this check for its page.

## What moves from the prototype

| Prototype | Library |
|---|---|
| `app/*.js` reading `R = await fetch(run.json)` | same drawing code reading from a `Run` object backed by the bundle reader; the timeline gains an overview path |
| `runs.json` built by `build.sh` | `index.json` from manifests |
| `findings.json` merged at build time | optional entry in the bundle; auto-findings (`story.js`) still computed in the page from `summary` and the overview |
| run list fixed at deploy time | drop, `?repo=`, `?run=` |
