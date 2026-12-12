// Reads .agprof bundles (docs/FORMAT.md) without loading them whole: the zip directory from the tail of the file, then
// one slice (local file) or one Range request (URL) per entry. Entries are inflated by the browser itself.
const AG = (() => {
  const SUPPORTED_FORMAT = 1;
  const TYPES = { f64: Float64Array, f32: Float32Array, i32: Int32Array, u32: Uint32Array, u8: Uint8Array };
  const INT_NONE = -2147483648;
  const TAIL = 65536;
  const T = { marks: [] };   // timing marks: [what, ms]
  const mark = (what, t0) => T.marks.push([what, Math.round((performance.now() - t0) * 10) / 10]);

  // ---------------------------------------------------------------- sources: byte ranges of a bundle
  const bufferSource = (buf) => ({ size: buf.byteLength, read: async (a, b) => buf.slice(a, b) });
  const fileSource = (file) => ({ size: file.size, name: file.name, read: (a, b) => file.slice(a, b).arrayBuffer() });
  async function urlSource(url, headers = {}) {
    // A bundle published as text (base64 of the .agprof, `agprof push --space`): one plain request to the page's own
    // origin, read whole. A static Space serves text itself but sends binary files through a redirect to another
    // origin, where neither Range nor the private Space's access can be relied on.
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
    return {
      size, tail: buf,
      read: async (a, b) => {
        if (a >= tail0) return buf.slice(a - tail0, b - tail0);
        const p = await fetch(url, { headers: { ...headers, Range: `bytes=${a}-${b - 1}` } });
        if (p.status === 206) return p.arrayBuffer();
        if (!p.ok) throw new Error(`${url}: HTTP ${p.status}`);
        return (await p.arrayBuffer()).slice(a, b);                  // Range ignored on this request
      },
    };
  }

  // ---------------------------------------------------------------- zip
  // slice-by-4: four bytes per step (a large bundle checks hundreds of MB here)
  let CRC = null;
  function crc32(u8) {
    if (!CRC) {
      CRC = [0, 1, 2, 3].map(() => new Uint32Array(256));
      for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; CRC[0][n] = c >>> 0; }
      for (let n = 0; n < 256; n++) for (let t = 1; t < 4; t++) CRC[t][n] = (CRC[t - 1][n] >>> 8) ^ CRC[0][CRC[t - 1][n] & 0xff];
    }
    const [T0, T1, T2, T3] = CRC, n4 = u8.length & ~3;
    let c = 0xffffffff, i = 0;
    for (; i < n4; i += 4) {
      c ^= u8[i] | (u8[i + 1] << 8) | (u8[i + 2] << 16) | (u8[i + 3] << 24);
      c = T3[c & 0xff] ^ T2[(c >>> 8) & 0xff] ^ T1[(c >>> 16) & 0xff] ^ T0[c >>> 24];
    }
    for (; i < u8.length; i++) c = T0[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }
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
      entries.set(name, { name, method: cd.getUint16(p + 10, true), crc: cd.getUint32(p + 16, true), csize: cd.getUint32(p + 20, true), size: cd.getUint32(p + 24, true), local: cd.getUint32(p + 42, true), nameLen: n });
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
      const buf = e.method === 0 ? data : await inflateRaw(data).catch(() => { throw new SectionError(name, "does not inflate"); });
      if (crc32(new Uint8Array(buf)) !== e.crc) throw new SectionError(name, "checksum mismatch");
      return buf;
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
    // an extra is one member, or parts whose lists join end to end (bundlefile.split_parts)
    const memberBytes = (ex) => (typeof ex === "string" ? [ex] : ex.parts).reduce((a, n) => a + (b.entries.get(n)?.size || 0), 0);
    async function extra(k) {
      const ex = M.extras[k];
      if (typeof ex === "string") return b.json(ex);
      const out = {};
      for (const p of await Promise.all(ex.parts.map((n) => b.json(n)))) for (const [c, v] of Object.entries(p)) out[c] = Array.isArray(v) && Array.isArray(out[c]) ? out[c].concat(v) : v;
      return out;
    }
    const flameNames = Object.keys(S.flames || {});
    const extraNames = Object.keys(M.extras || {});
    const [spanParts, spanAttrs, reqParts, serParts, serExtra, steps, kernels, flames, extras] = await Promise.all([
      safe("spans", b.chunks("spans"), null), safe("span attrs", S.spans?.attrs ? b.json(S.spans.attrs) : Promise.resolve(null), null),
      safe("requests", b.chunks("requests"), null), safe("series", b.chunks("series"), null),
      safe("series", S.series?.extra ? b.json(S.series.extra) : Promise.resolve(null), null),
      safe("steps", b.json("steps.json"), []), safe("kernels", S.kernels ? b.json(S.kernels.entry) : Promise.resolve(null), null),
      Promise.all(flameNames.map((p) => safe("flame " + p, b.json(S.flames[p].entry), null))),
      Promise.all(extraNames.map((k) => extra(k).catch((e) => {
        // a member over ~512 MB decodes to a string longer than the browser allows: say so, the view stays visible
        const mb = Math.round(memberBytes(M.extras[k]) / 1e6);
        failed[k] = k === "teams" && (mb > 400 || e instanceof RangeError) ? `Teams data too large for the browser (${mb} MB): rebuild with this agprof` : `${mb} MB, ${e.message}`;
        problems.push(`${k}: ${failed[k]}`); console.warn("extra failed", k, e); return null;
      }))),
    ]);
    mark("entries read", t);
    const run = { meta: M.meta, steps: steps || [], kernels, flames: {}, spans: [], requests: [], series: { t: [] } };
    flameNames.forEach((p, i) => { if (flames[i]) run.flames[p] = flames[i]; });
    extraNames.forEach((k, i) => { if (extras[i] != null) run[k] = extras[i]; });
    const lanes = M.dict.lanes, names = M.dict.names;
    for (const c of spanParts || []) {
      for (let i = 0; i < c.t0.length; i++) {
        const s = { lane: lanes[c.lane[i]], name: names[c.name[i]], t0: c.t0[i], t1: c.t1[i], step: int(c.step[i]) };
        if (c.attr[i] && spanAttrs) s.attrs = spanAttrs[c.attr[i] - 1];
        run.spans.push(s);
      }
    }
    run.spans.sort((x, y) => (x.lane < y.lane ? -1 : x.lane > y.lane ? 1 : x.t0 - y.t0));
    for (const c of reqParts || []) {
      for (let i = 0; i < c.t0.length; i++) run.requests.push([c.t0[i], num(c.t_first[i]), num(c.t_done[i]), int(c.server[i]), int(c.prompt_tokens[i]), int(c.completion_tokens[i]), int(c.version[i]), int(c.fate[i])]);
    }
    if (serParts?.length) {
      const cols = S.series.cols;
      for (const col of cols) {
        const arr = [];
        for (const c of serParts) { const a = c[col.name]; for (let i = 0; i < a.length; i++) arr.push(col.name === "t" ? a[i] : r3(a[i])); }
        setPath(run.series, col.name.split("/"), arr);
      }
      if (serExtra) mergeInto(run.series, serExtra);
    }
    run.meta.capture_status = M.capture;
    run.meta.load_problems = problems;
    run.meta.failed_extras = failed;
    run.member = (name) => b.json(name);   // members a view loads when it needs them (the teams' detail chunks)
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
