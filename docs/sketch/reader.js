// PSEUDOCODE. viewer/reader.js: reads a .agprof without loading it whole. Runs in a worker.

// A source gives byte ranges. Two kinds, same interface.
const fileSource = (file) => ({ size: file.size, read: (a, b) => file.slice(a, b).arrayBuffer() });
const urlSource = async (url, headers = {}) => {
  const head = await fetch(url, { method: "HEAD", headers });
  return {
    size: +head.headers.get("content-length"),
    read: async (a, b) => (await fetch(url, { headers: { ...headers, Range: `bytes=${a}-${b - 1}` } })).arrayBuffer(),
  };
};

class Bundle {
  static async open(source) {
    // The zip directory sits at the end: one read of the last 64 KB finds every entry's offset and size.
    const tail = await source.read(Math.max(0, source.size - 65536), source.size);
    const entries = parseCentralDirectory(tail, source);        // name -> {offset, compressedSize, size, method, crc}
    const b = new Bundle(source, entries);
    b.manifest = JSON.parse(text(await b.entry("manifest.json")));
    if (b.manifest.format > SUPPORTED_FORMAT) throw new UserError(`This bundle needs viewer format ${b.manifest.format}.`);
    return b;
  }

  async entry(name) {
    const e = this.entries.get(name);
    if (!e) return null;                                         // absent section = not captured
    const raw = await this.source.read(e.dataOffset, e.dataOffset + e.compressedSize);
    const buf = e.method === 0 ? raw : await inflateRaw(raw);    // new DecompressionStream("deflate-raw")
    if (crc32(buf) !== e.crc) throw new SectionError(name, "corrupt entry");
    return buf;
  }

  // Columns laid end to end; the manifest gives name and dtype, so offsets follow from the row count.
  table(buf, cols, rows) {
    const out = {}; let off = 0;
    for (const c of cols) { const T = TYPES[c.dtype]; out[c.name] = new T(buf, off, rows); off += align8(rows * T.BYTES_PER_ELEMENT); }
    return out;
  }

  async overview() {
    const s = this.manifest.sections.overview;
    return this.table(await this.entry(s.entry), s.cols, s.buckets);
  }

  // Detail for a time window: only the chunks that overlap it, each fetched once (LRU cache).
  async window(section, t0, t1) {
    const s = this.manifest.sections[section];
    if (!s) return { missing: reasonFor(this.manifest.capture, section) };
    const from = t0 - (s.max_span_s || 0);                       // spans live in the chunk where they start
    const chunks = s.chunks.filter((c) => c.t1 >= from && c.t0 <= t1);
    const parts = await Promise.all(chunks.map((c) => cache.get(c.entry, async () => this.table(await this.entry(c.entry), s.cols, c.rows))));
    return { parts };                                            // typed arrays, posted to the page as transferables
  }
}

// Page side: what the timeline asks for on every redraw.
async function dataFor(run, t0, t1, widthPx) {
  const bucketS = run.manifest.meta.duration_s / run.manifest.sections.overview.buckets;
  const pxS = (t1 - t0) / widthPx;
  if (pxS >= bucketS / 2) return { level: "overview", data: run.overview };       // already in memory: draw now
  return { level: "detail", data: await run.window("spans", t0, t1) };            // draw overview first, swap when this resolves
}

// Run index: local drops, a Hub repo, or one URL. Each gives {manifest, source}; nothing else is read until a run is opened.
async function listRuns({ dropped, repo, runUrl, token }) {
  const runs = [];
  for (const f of [...dropped, ...(await storedFiles())]) runs.push(await Bundle.open(fileSource(f)));   // OPFS keeps drops across reloads
  if (repo) {
    const auth = token ? { Authorization: `Bearer ${token}` } : {};
    const index = await fetchJson(hubResolve(repo, "index.json"), auth).catch(() => null);
    const files = index ? index.map((r) => r.file) : await hubListFiles(repo, ".agprof", auth);          // fallback: list and read manifests
    for (const f of files) runs.push(index ? lazyRun(index, f, repo, auth) : await Bundle.open(await urlSource(hubResolve(repo, f), auth)));
  }
  if (runUrl) runs.push(await Bundle.open(await urlSource(runUrl)));
  return runs;
}
