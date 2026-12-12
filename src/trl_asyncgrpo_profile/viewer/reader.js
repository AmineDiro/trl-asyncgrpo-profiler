// Reads .agprof bundles (docs/FORMAT.md) without loading them whole: the zip directory from the tail of the file, then
// one slice (local file) or one Range request (URL) per entry. Entries are inflated by the browser itself.
const AG = (() => {
  const SUPPORTED_FORMAT = 1;
  const TYPES = { f64: Float64Array, f32: Float32Array, i32: Int32Array, u32: Uint32Array, u8: Uint8Array };
  const INT_NONE = -2147483648;
  const TAIL = 65536;
  const GAP = 64 << 10;
  const T = { marks: [] };   // timing marks: [what, ms]
  const mark = (what, t0) => T.marks.push([what, Math.round((performance.now() - t0) * 10) / 10]);

  // ---------------------------------------------------------------- sources: byte ranges of a bundle
  const bufferSource = (buf) => ({ size: buf.byteLength, read: async (a, b) => buf.slice(a, b) });
  const fileSource = (file) => ({ size: file.size, name: file.name, read: (a, b) => file.slice(a, b).arrayBuffer() });
  async function urlSource(url, headers = {}) {
    // A bundle published as text (`agprof push --space`): plain requests to the page's own origin. A static Space serves
    // text itself but sends binary files through a redirect to another origin, where neither Range nor the private
    // Space's access can be relied on. In pieces (hub.bundle_pieces): info.json, then only the pieces a read covers.
    if (/\.agprof\.pieces\/$/.test(url)) {
      const get = async (u) => { const r = await fetch(url + u, { headers }); if (!r.ok) throw new Error(`${url + u}: HTTP ${r.status}`); return r; };
      const { size, piece } = await (await get("info.json")).json(), got = new Map();
      const pieceAt = (j) => {
        if (!got.has(j)) got.set(j, get(String(j).padStart(4, "0") + ".b64.txt").then(async (r) => {
          const bin = atob((await r.text()).trim()), u8 = new Uint8Array(bin.length);
          for (let k = 0; k < bin.length; k++) u8[k] = bin.charCodeAt(k);
          return u8;
        }));
        return got.get(j);
      };
      return {
        size,
        read: async (a, b) => {
          const out = new Uint8Array(b - a), j0 = Math.floor(a / piece), j1 = Math.floor((b - 1) / piece);
          const ps = await Promise.all(Array.from({ length: j1 - j0 + 1 }, (_, i) => pieceAt(j0 + i)));
          ps.forEach((u8, i) => { const at = (j0 + i) * piece, x = Math.max(a, at), y = Math.min(b, at + u8.length); out.set(u8.subarray(x - at, y - at), x - a); });
          return out.buffer;
        },
      };
    }
    // one base64 file, read whole (a Space pushed before the pieces)
    if (/\.b64\.txt(\?|$)/.test(url)) {
      const r = await fetch(url, { headers });
      if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
      const bin = atob((await r.text()).trim()), u8 = new Uint8Array(bin.length);
      for (let k = 0; k < bin.length; k++) u8[k] = bin.charCodeAt(k);
      return bufferSource(u8.buffer);
    }
    // Ask for the tail first: it holds the zip directory, and the reply tells us the total size.
    const r = await fetch(url, { headers: { ...headers, Range: `bytes=-${TAIL}` } });
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const buf = await r.arrayBuffer();
    const cr = /\/(\d+)\s*$/.exec(r.headers.get("Content-Range") || "");
    if (r.status !== 206 || !cr) return bufferSource(buf);          // server ignored Range: we hold the whole file
    const size = +cr[1], tail0 = size - buf.byteLength;
    // Reads asked in the same tick go out as few requests: sorted, and joined when less than GAP lies between two.
    // Each request costs a round trip, and a browser sends at most six at a time to one host (over a forwarded port,
    // a first view's dozen entries otherwise wait in line).
    let queue = [];
    const flush = () => {
      const q = queue.sort((x, y) => x.a - y.a);
      queue = [];
      for (let i = 0; i < q.length; ) {
        let j = i + 1, end = q[i].b;
        while (j < q.length && q[j].a <= end + GAP) end = Math.max(end, q[j++].b);
        const group = q.slice(i, j), start = q[i].a;
        i = j;
        fetch(url, { headers: { ...headers, Range: `bytes=${start}-${end - 1}` } }).then(async (p) => {
          if (!p.ok) throw new Error(`${url}: HTTP ${p.status}`);
          const got = await p.arrayBuffer(), off = p.status === 206 ? start : 0;   // 200: Range ignored, the whole file
          for (const g of group) g.ok(got.slice(g.a - off, g.b - off));
        }).catch((e) => group.forEach((g) => g.no(e)));
      }
    };
    return {
      size, tail: buf,
      read: (a, b) => {
        if (a >= tail0) return Promise.resolve(buf.slice(a - tail0, b - tail0));
        return new Promise((ok, no) => { if (!queue.length) setTimeout(flush, 0); queue.push({ a, b, ok, no }); });
      },
    };
  }

  // ---------------------------------------------------------------- zip
  async function inflateRaw(buf) {
    if (typeof DecompressionStream === "undefined") throw new Error("This browser cannot inflate zip entries (no DecompressionStream).");
    return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).arrayBuffer();
  }
  async function directory(src) {
    const t0 = Math.max(0, src.size - TAIL);
    const tail = new DataView(src.tail && src.tail.byteLength === src.size - t0 ? src.tail : await src.read(t0, src.size));
    let e = -1;
    for (let i = tail.byteLength - 22; i >= 0; i--) if (tail.getUint32(i, true) === 0x06054b50) { e = i; break; }
    if (e < 0) throw new Error("Not a .agprof file (no zip directory found).");
    const count = tail.getUint16(e + 10, true), cdSize = tail.getUint32(e + 12, true), cdOff = tail.getUint32(e + 16, true);
    if (cdOff === 0xffffffff) throw new Error("zip64 bundles are not supported.");
    const cd = cdOff >= t0 ? new DataView(tail.buffer, tail.byteOffset + cdOff - t0, cdSize) : new DataView(await src.read(cdOff, cdOff + cdSize));
    const entries = new Map(), dec = new TextDecoder();
    for (let p = 0, k = 0; k < count; k++) {
      if (cd.getUint32(p, true) !== 0x02014b50) throw new Error("Corrupt zip directory.");
      const n = cd.getUint16(p + 28, true), x = cd.getUint16(p + 30, true), c = cd.getUint16(p + 32, true);
      const name = dec.decode(new Uint8Array(cd.buffer, cd.byteOffset + p + 46, n));
      entries.set(name, { name, method: cd.getUint16(p + 10, true), csize: cd.getUint32(p + 20, true), size: cd.getUint32(p + 24, true), local: cd.getUint32(p + 42, true), nameLen: n });
      p += 46 + n + x + c;
    }
    return entries;
  }

  class SectionError extends Error { constructor(entry, why) { super(`${entry}: ${why}`); this.entry = entry; } }

  class Bundle {
    constructor(src, entries) { this.src = src; this.entries = entries; }
    static async open(src) {
      const t = performance.now();
      const b = new Bundle(src, await directory(src));
      mark("directory", t);
      const m = await b.json("manifest.json");
      if (!m) throw new Error("Not a .agprof file (no manifest).");
      if (m.format > SUPPORTED_FORMAT) throw new Error(`This bundle is format ${m.format}; this viewer reads up to format ${SUPPORTED_FORMAT}. Update the viewer.`);
      b.manifest = m;
      mark("manifest", t);
      return b;
    }
    has(name) { return this.entries.has(name); }
    // One read per entry: the local header (30 bytes + name + extra field) and the data behind it.
    async entry(name) {
      const e = this.entries.get(name);
      if (!e) return null;
      const end = Math.min(this.src.size, e.local + 30 + e.nameLen + 512 + e.csize);
      const raw = await this.src.read(e.local, end), dv = new DataView(raw);
      if (dv.getUint32(0, true) !== 0x04034b50) throw new SectionError(name, "corrupt entry header");
      const off = 30 + dv.getUint16(26, true) + dv.getUint16(28, true);
      if (off + e.csize > raw.byteLength) throw new SectionError(name, "entry is cut short");
      const data = raw.slice(off, off + e.csize);
      // no CRC check here: a corrupt entry fails to inflate or to parse, and `agprof check` verifies every CRC
      return e.method === 0 ? data : inflateRaw(data).catch(() => { throw new SectionError(name, "does not inflate"); });
    }
    async json(name) { const b = await this.entry(name); return b ? JSON.parse(new TextDecoder().decode(b)) : null; }
    // Columns sit end to end, each padded to 8 bytes; the manifest gives name and dtype, the chunk its row count.
    table(buf, cols, rows) {
      const out = {}; let off = 0;
      for (const c of cols) { const A = TYPES[c.dtype]; out[c.name] = new A(buf, off, rows); off += rows * A.BYTES_PER_ELEMENT; off += (8 - (off % 8)) % 8; }
      return out;
    }
    async chunks(section) {
      const s = this.manifest.sections[section];
      if (!s) return null;
      return Promise.all(s.chunks.map(async (c) => this.table(await this.entry(c.entry), s.cols, c.rows)));
    }
  }

  // ---------------------------------------------------------------- bundle -> the run object the page draws
  const num = (v) => (Number.isNaN(v) ? null : v);
  const int = (v) => (v === INT_NONE ? null : v);
  const r3 = (v) => (Number.isNaN(v) ? null : Math.round(v * 1000) / 1000);
  function setPath(root, path, val) { let o = root; for (let i = 0; i < path.length - 1; i++) o = o[path[i]] ||= {}; o[path[path.length - 1]] = val; }
  function mergeInto(dst, src) { for (const k in src) { if (src[k] && typeof src[k] === "object" && !Array.isArray(src[k])) mergeInto((dst[k] ||= {}), src[k]); else dst[k] = src[k]; } return dst; }

  async function materialize(b) {
    const t = performance.now();
    const M = b.manifest, S = M.sections, problems = [];
    const safe = (what, p, fallback) => p.catch((e) => { problems.push(`${what}: ${e.message}`); console.warn("section failed", what, e); return fallback; });
    const failed = {};
    // an extra is one member; or parts whose lists join end to end (bundlefile.split_parts); or a table whose number
    // columns are in .bin chunks, read as typed arrays, and the rest in JSON (bundlefile.write_extra)
    const members = (ex) => (typeof ex === "string" ? [ex] : ex.cols ? [...members(ex.json), ...ex.chunks.map((c) => c.entry)] : ex.parts);
    const memberBytes = (ex) => members(ex).reduce((a, n) => a + (b.entries.get(n)?.size || 0), 0);
    async function extra(ex) {
      if (typeof ex === "string") return b.json(ex);
      if (ex.cols) {
        const [out, tabs] = await Promise.all([extra(ex.json), Promise.all(ex.chunks.map(async (c) => b.table(await b.entry(c.entry), ex.cols, c.rows)))]);
        for (const c of ex.cols) {
          if (tabs.length === 1) { out[c.name] = tabs[0][c.name]; continue; }
          const a = (out[c.name] = new TYPES[c.dtype](tabs.reduce((n, t) => n + t[c.name].length, 0)));
          tabs.reduce((at, t) => (a.set(t[c.name], at), at + t[c.name].length), 0);
        }
        return out;
      }
      const out = {};
      for (const p of await Promise.all(ex.parts.map((n) => b.json(n)))) for (const [c, v] of Object.entries(p)) out[c] = Array.isArray(v) && Array.isArray(out[c]) ? out[c].concat(v) : v;
      return out;
    }
    const flameNames = Object.keys(S.flames || {}), PO = M.extras?.page_overview;
    // a bundle with the page's overview (build/page_overview.py) opens on it: the full series and the requests are read
    // for another window or a zoom (run.detail)
    const reqFull = () => safe("requests", b.chunks("requests"), null), serFull = () => safe("series", b.chunks("series"), null);
    const full = () => Promise.all([reqFull(), serFull()]);
    const [spanParts, spanAttrs, [reqParts, serParts], serExtra, steps, kernels, flames, po] = await Promise.all([
      safe("spans", b.chunks("spans"), null), safe("span attrs", S.spans?.attrs ? b.json(S.spans.attrs) : Promise.resolve(null), null),
      PO ? [null, null] : full(),
      safe("series", S.series?.extra ? b.json(S.series.extra) : Promise.resolve(null), null),
      safe("steps", b.json("steps.json"), []), safe("kernels", S.kernels ? b.json(S.kernels.entry) : Promise.resolve(null), null),
      Promise.all(flameNames.map((p) => safe("flame " + p, b.json(S.flames[p].entry), null))),
      PO ? safe("page overview", extra(PO), null) : null,
    ]);
    mark("entries read", t);
    const run = { meta: M.meta, steps: steps || [], kernels, flames: {}, spans: [], requests: [], series: { t: [] } };
    flameNames.forEach((p, i) => { if (flames[i]) run.flames[p] = flames[i]; });
    const lanes = M.dict.lanes, names = M.dict.names;
    for (const c of spanParts || []) {
      for (let i = 0; i < c.t0.length; i++) {
        const s = { lane: lanes[c.lane[i]], name: names[c.name[i]], t0: c.t0[i], t1: c.t1[i], step: int(c.step[i]) };
        if (c.attr[i] && spanAttrs) s.attrs = spanAttrs[c.attr[i] - 1];
        run.spans.push(s);
      }
    }
    run.spans.sort((x, y) => (x.lane < y.lane ? -1 : x.lane > y.lane ? 1 : x.t0 - y.t0));
    const requestsOf = (parts) => { const out = []; for (const c of parts || []) for (let i = 0; i < c.t0.length; i++) out.push([c.t0[i], num(c.t_first[i]), num(c.t_done[i]), int(c.server[i]), int(c.prompt_tokens[i]), int(c.completion_tokens[i]), int(c.version[i]), int(c.fate[i])]); return out; };
    const seriesOf = (parts) => {
      const out = { t: [] };
      if (!parts?.length) return out;
      for (const col of S.series.cols) {
        const arr = [];
        for (const c of parts) { const a = c[col.name]; for (let i = 0; i < a.length; i++) arr.push(col.name === "t" ? a[i] : r3(a[i])); }
        setPath(out, col.name.split("/"), arr);
      }
      if (serExtra) mergeInto(out, serExtra);
      return out;
    };
    if (po) {
      for (const [k, a] of Object.entries(po.samples)) setPath(run.series, k.split("/"), a);
      if (serExtra) mergeInto(run.series, serExtra);
      run.coarse = po;
      run.fullSeries = async () => seriesOf(await serFull());
      run.fullRequests = async () => requestsOf(await reqFull());
    } else {
      const [rp, sp] = PO ? await full() : [reqParts, serParts];   // the overview failed: the whole series
      run.requests = requestsOf(rp);
      if (S.series && sp?.length) run.series = seriesOf(sp);
    }
    run.meta.capture_status = M.capture;
    run.meta.load_problems = problems;
    run.meta.failed_extras = failed;
    run.has = (k) => !!M.extras?.[k];
    run.member = (name) => b.json(name);   // members a view loads when it needs them (the teams' detail chunks)
    // extras are read when a view asks for one (core.js: need), once; null when the bundle has none or it failed
    const got = new Map();
    run.extra = (k) => {
      if (!run.has(k)) return Promise.resolve(null);
      if (!got.has(k)) got.set(k, (b.early?.[k] || extra(M.extras[k])).catch((e) => {   // early: read before the run (story.js: quickTeams)
        // a member over ~512 MB decodes to a string longer than the browser allows: say so, the view stays visible
        const mb = Math.round(memberBytes(M.extras[k]) / 1e6);
        failed[k] = k === "teams" && (mb > 400 || e instanceof RangeError) ? `Teams data too large for the browser (${mb} MB): open it with agprof view, which serves it in pieces` : `${mb} MB, ${e.message}`;
        problems.push(`${k}: ${failed[k]}`); console.warn("extra failed", k, e); return null;
      }));
      return got.get(k);
    };
    run.health_probes = await run.extra("health_probes");   // small, and the timeline draws it
    mark("run object", t);
    return run;
  }

  // ---------------------------------------------------------------- dropped files, kept in the browser (OPFS)
  async function dir() { return (await navigator.storage.getDirectory()).getDirectoryHandle("agprof", { create: true }); }
  async function saveLocal(file) {
    const h = await (await dir()).getFileHandle(file.name, { create: true });
    const w = await h.createWritable();
    await w.write(file); await w.close();
  }
  async function listLocal() {
    const out = [];
    try { for await (const [name, h] of (await dir()).entries()) if (name.endsWith(".agprof")) out.push(await h.getFile()); } catch (e) {}
    return out.sort((a, b) => b.lastModified - a.lastModified);
  }
  async function forgetLocal(name) { try { await (await dir()).removeEntry(name); } catch (e) {} }

  return { Bundle, open: (src) => Bundle.open(src), fileSource, urlSource, bufferSource, materialize, saveLocal, listLocal, forgetLocal, timing: T };
})();
