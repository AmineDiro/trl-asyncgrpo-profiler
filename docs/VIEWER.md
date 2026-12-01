# Viewer, CLI and Space

One static page, three ways to give it bundles. No server-side code in any of them.

## CLI

```bash
agprof exec -- vllm serve ...            # start vLLM so py-spy can attach to it (see HOOKS.md)
agprof build profiles/qwen-4gpu          # capture dir -> profiles/qwen-4gpu.agprof (automatic at the end of profile())
agprof check profiles/qwen-4gpu.agprof   # validate: format, entries, sizes, row order, missing samples per signal, hook status
agprof ls profiles/                      # one line per bundle: name, steps, step time, computing, starved, stale, tok/s, samples/min
agprof view profiles/                    # local viewer on every bundle under the path; opens the browser
```

Without the package installed, `python -m trl_asyncgrpo_profile.cli <command>` is the same thing.

Not built yet: `agprof push` (upload to a Hub dataset repo and maintain its `index.json`) and `agprof annotate` (attach findings to an existing bundle; today a `findings.json` in the capture directory is picked up by `agprof build`).

`agprof view` is a small stdlib HTTP server: it serves the viewer files, an `index.json` made from the manifests it finds, and the bundles with Range support. It binds to localhost and picks a free port. On a cluster, `agprof view --port 8123` plus an SSH tunnel does the job; nothing leaves the machine.

## Space

Status: the page already runs from any static host (it only needs `index.html`, the `.js` files, and optionally an `index.json` plus bundles next to them). Drag and drop and `?run=<url>` work. The Space itself is not deployed, and `?repo=` with Hub sign-in is not built.

A static Space serving the same viewer files. Three sources of runs:

1. **Drop a file.** Drag one or more `.agprof` files onto the page (or use the file picker). They are read in the browser with `File.slice`; nothing is uploaded. Dropped bundles are kept in the browser's private file storage (OPFS) so they are still listed after a reload, with a "forget" button per run and a notice when storage is refused or full (the run still opens, it is just not kept).
2. **A Hub dataset repo.** `?repo=me/asyncgrpo-profiles` lists the repo's runs from its `index.json` and reads each bundle with Range requests against the repo's `resolve` URL. A private repo needs a token: the Space uses Hugging Face sign-in (`hf_oauth: true` works on static Spaces) and sends the token only to `huggingface.co`.
3. **A URL.** `?run=<https url of a .agprof>` for a single bundle anywhere that allows Range requests and CORS.

The page URL keeps the selected run, window and layer, so a view can be shared as a link when the run is on the Hub.

`index.json` in a repo is a list of `{file, manifest.meta, manifest.summary, capture.complete}`. `agprof push` rewrites it on every upload. If it is missing or stale the viewer falls back to listing the repo's `.agprof` files and reading each manifest, which is slower but always right.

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
