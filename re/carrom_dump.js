'use strict';
// carrom_dump.js - READ-ONLY memory dump of Carrom Pool table/physics values.
// No hooks (Houdini makes ARM hooks impossible) - only memory scanning.
//
// Run it DURING A MATCH, on your turn, with nothing moving:
//   frida -U -F -l re/carrom_dump.js -q -o re/dump.txt
// (-F = frontmost app. If that fails use:  -n "<process name>"  from `frida-ps -U`)
// Then paste re/dump.txt.

const GHIDRA_POCKET_STR = 0x012c7f11;   // "pocketPositions" string address in Ghidra
const GHIDRA_REGISTRY = 0x02f52f00;     // DAT_02f52f00
const GHIDRA_BASES = [0x100000, 0x0, 0x10000, 0x400000];
const LIB_SPAN = 0x3800000;             // generous size of the .so image
const SKIP_BIG = 1024 * 1024 * 1024;
const MAXOUT = 400000;
const SHOW_TEXT = false;  // section 3 already seen
const SHOW_KEYS = false;  // section 3b already seen

function log(s) { console.log(s); }
function section(t) { log('\n===== ' + t + ' ====='); }
function f(v, d) { if (d === undefined) d = 4; return (typeof v === 'number' && isFinite(v)) ? v.toFixed(d) : String(v); }
function hex2(b) { return ('0' + b.toString(16)).slice(-2); }
function asciiPattern(s) { return Array.from(s).map(c => hex2(c.charCodeAt(0))).join(' '); }
function dblPattern(v) {
  const m = Memory.alloc(8); m.writeDouble(v);
  return Array.from(new Uint8Array(m.readByteArray(8))).map(hex2).join(' ');
}
function safeD(p) { try { return p.readDouble(); } catch (e) { return NaN; } }
function safeP(p) { try { return p.readPointer(); } catch (e) { return null; } }
function within(a, base, size) { return a.compare(base) >= 0 && a.compare(base.add(size)) < 0; }
function ptrLike(p) { return p !== null && p.compare(ptr('0x10000')) > 0 && p.compare(ptr('0x1000000000000')) < 0 && p.and(7).isNull(); }
function pad(p) { return p.toString().slice(2).padStart(16, '0'); }
function badFile(r) {
  if (!r.file || !r.file.path) return false;
  const p = r.file.path;
  if (p.indexOf('dalvik') >= 0 || p.indexOf('jit-cache') >= 0) return true;
  return p.startsWith('/dev/') && p.indexOf('ashmem') < 0;
}
function printable(buf) {
  const u = new Uint8Array(buf); let s = '';
  for (let i = 0; i < u.length; i++) {
    const c = u[i];
    s += (c >= 32 && c < 127) || c === 10 ? String.fromCharCode(c) : (c === 0 ? '|' : '.');
  }
  return s.replace(/[.|]{8,}/g, ' ~ ');
}
function readLibcxxString(a) {
  try {
    const b0 = a.readU8();
    if ((b0 & 1) === 0) { const n = b0 >> 1; return n <= 22 ? a.add(1).readUtf8String(n) : '?'; }
    const n = a.add(8).readU64().toNumber();
    return n < 200 ? a.add(16).readPointer().readUtf8String(n) : '?';
  } catch (e) { return '?'; }
}

const readRanges = Process.enumerateRanges({ protection: 'r--', coalesce: false }).filter(r => r.size <= SKIP_BIG && !badFile(r));
const rwRanges = Process.enumerateRanges({ protection: 'rw-', coalesce: false }).filter(r => r.size <= SKIP_BIG && !badFile(r));

// ---------------------------------------------------------------- 1
section('1. process');
log('arch=' + Process.arch + ' pid=' + Process.id + ' frida=' + Frida.version);
log('readable ranges=' + readRanges.length + ' rw ranges=' + rwRanges.length);
const libMaps = Process.enumerateRanges('r--').filter(r => r.file && /libgame|carrom/i.test(r.file.path));
log('libgame file mappings: ' + libMaps.length);
libMaps.slice(0, 12).forEach(r => log('  ' + r.base + ' size=0x' + r.size.toString(16) + ' ' + r.protection +
  ' off=0x' + r.file.offset.toString(16) + ' ' + r.file.path));

// ---------------------------------------------------------------- 2
section('2. locate .so base via "pocketPositions"');
const strHits = [];
readRanges.forEach(r => {
  try { Memory.scanSync(r.base, r.size, asciiPattern('pocketPositions')).forEach(h => strHits.push({ addr: h.address, range: r })); } catch (e) { }
});
log('"pocketPositions" occurrences: ' + strHits.length);
let libBase = null, ghidraBase = null;
outer: for (const h of strHits) {
  for (const gb of GHIDRA_BASES) {
    const cand = h.addr.sub(GHIDRA_POCKET_STR - gb);
    try { if (cand.readU32() === 0x464c457f) { libBase = cand; ghidraBase = gb; break outer; } } catch (e) { }
  }
}
function inLib(a) { return libBase !== null && within(a, libBase, LIB_SPAN); }
if (libBase) {
  log('libBase=' + libBase + ' ghidraBase=0x' + ghidraBase.toString(16) + ' e_machine=0x' + libBase.add(0x12).readU16().toString(16) + ' (0xb7=arm64)');
  const g = libBase.add(GHIDRA_REGISTRY - ghidraBase);
  try { log('DAT_02f52f00 qwords: ' + [0, 8, 16, 24, 32, 40].map(o => g.add(o).readPointer()).join(' ')); } catch (e) { log('DAT_02f52f00 unreadable'); }
} else {
  log('libBase NOT found (hits: ' + strHits.slice(0, 5).map(h => h.addr).join(' ') + ')');
}

// ---------------------------------------------------------------- 3
section('3. decrypted config text in memory?');
const heapHits = strHits.filter(h => !inLib(h.addr));
log('copies outside the .so: ' + heapHits.length);
if (SHOW_TEXT) heapHits.slice(0, 3).forEach(h => {
  const rEnd = h.range.base.add(h.range.size);
  let start = h.addr.sub(1500); if (start.compare(h.range.base) < 0) start = h.range.base;
  let end = h.addr.add(3000); if (end.compare(rEnd) > 0) end = rEnd;
  try { log('--- at ' + h.addr + ' ---\n' + printable(start.readByteArray(end.sub(start).toUInt32()))); } catch (e) { log('unreadable'); }
});

section('3b. config key names inside the .so');
const keySubs = ['riction', 'estitution', 'ushion', 'ocket', 'peedFactor', 'apture', 'aseline'];
const keyNames = new Set();
const libReadRanges = libBase ? readRanges.filter(r => inLib(r.base)) : libMaps;
if (SHOW_KEYS) libReadRanges.forEach(r => {
  keySubs.forEach(sub => {
    let hits = []; try { hits = Memory.scanSync(r.base, r.size, asciiPattern(sub)); } catch (e) { }
    hits.slice(0, 200).forEach(h => {
      try {
        let s = h.address, n = 0;
        while (n < 64 && s.compare(r.base) > 0) { const c = s.sub(1).readU8(); if (c < 32 || c > 126) break; s = s.sub(1); n++; }
        const str = s.readCString(); if (str && str.length < 80) keyNames.add(str);
      } catch (e) { }
    });
  });
});
log(Array.from(keyNames).sort().slice(0, 120).join('\n'));

// ---------------------------------------------------------------- 4
section('4. live discs (radius @+0x20, mass @+0x78)');
const discs = [];
const dseen = new Set();
[[1.91, 'puck'], [2.55, 'striker']].forEach(([rad, kind]) => {
  const pat = dblPattern(rad);
  rwRanges.forEach(r => {
    let hits = []; try { hits = Memory.scanSync(r.base, r.size, pat); } catch (e) { return; }
    hits.forEach(h => {
      if (!h.address.and(7).isNull()) return;
      const b = h.address.sub(0x20);
      const m = safeD(b.add(0x78));
      if (!(Math.abs(m - 5.0) < 1e-6 || Math.abs(m - 8.2) < 1e-6)) return;
      if (dseen.has(b.toString())) return; dseen.add(b.toString());
      discs.push({ b, kind, x: safeD(b.add(0x10)), y: safeD(b.add(0x18)), vx: safeD(b.add(0x50)), vy: safeD(b.add(0x58)),
        m, fr: safeD(b.add(0x80)), e: safeD(b.add(0x90)) });
    });
  });
});
log('discs found: ' + discs.length);
discs.slice(0, 40).forEach(d => log('  ' + d.b + ' ' + d.kind + ' pos=(' + f(d.x, 3) + ',' + f(d.y, 3) + ') vel=(' + f(d.vx, 2) + ',' + f(d.vy, 2) +
  ') m=' + f(d.m, 2) + ' fr=' + f(d.fr, 3) + ' e=' + f(d.e, 3)));
['puck', 'striker'].forEach(kind => {
  const d = discs.find(x => x.kind === kind); if (!d) return;
  log('struct dump of first ' + kind + ' @' + d.b + ' (offset: qword | double):');
  for (let o = 0; o < 0xc0; o += 8) {
    const q = safeP(d.b.add(o));
    log('  +0x' + o.toString(16).padStart(2, '0') + ': ' + q + ' | ' + f(safeD(d.b.add(o)), 4));
    if (ptrLike(q) && !within(q, d.b, 0x100)) {
      const a = safeD(q.add(0x130)), c = safeD(q.add(0x1b0));
      if (a > 0.01 && a < 20 && c > 0.05 && c < 3) log('      -> ptr target has +0x130=' + f(a) + ' +0x1b0=' + f(c) + '   <== TableLogic?');
    }
  }
});

// ---------------------------------------------------------------- C scanners
const cm = new CModule(`
#include <glib.h>
typedef union { guint64 u; double d; } U;
static int ptr_like(guint64 v) { return v > 0x10000 && v < 0x0001000000000000ULL && (v & 7) == 0; }
static int in_sorted(const guint64 *t, int nt, guint64 v) {
  int lo = 0, hi = nt - 1;
  while (lo <= hi) { int m = (lo + hi) >> 1; if (t[m] == v) return 1; if (t[m] < v) lo = m + 1; else hi = m - 1; }
  return 0;
}
/* std::vector<pair<double,double>> with exactly 4 elements: begin,end,cap */
int scan_vec(const guint64 *p, guint64 n, guint64 *out, int max_out) {
  int c = 0; guint64 i;
  if (n < 3) return 0;
  for (i = 0; i + 2 < n; i++) {
    guint64 b = p[i], e = p[i + 1], cap = p[i + 2];
    if (e - b != 64) continue;
    if (!ptr_like(b)) continue;
    if (cap < e || cap - b > 512) continue;
    if (c < max_out) out[c] = (guint64)(gsize)(p + i);
    c++;
  }
  return c;
}
int scan_refs(const guint64 *p, guint64 n, const guint64 *t, int nt, guint64 *out, int max_out) {
  int c = 0; guint64 i;
  for (i = 0; i < n; i++) {
    guint64 v = p[i];
    if (v < t[0] || v > t[nt - 1]) continue;
    if (in_sorted(t, nt, v)) { if (c < max_out) out[c] = (guint64)(gsize)(p + i); c++; }
  }
  return c;
}
/* objects with plausible doubles at +0x130 and +0x1b0 that hold a pointer to a target within 0x600 bytes */
int scan_tl(const guint64 *p, guint64 n, const guint64 *t, int nt, guint64 *out, int max_out) {
  int c = 0; guint64 i, k; U a, b;
  for (i = 0; i + 0x1b0 / 8 < n; i++) {
    a.u = p[i + 0x130 / 8]; b.u = p[i + 0x1b0 / 8];
    if (!(a.d > 0.01 && a.d < 20.0)) continue;
    if (!(b.d > 0.05 && b.d < 3.0)) continue;
    guint64 lim = n - i; if (lim > 0x600 / 8) lim = 0x600 / 8;
    for (k = 0; k < lim; k++) {
      guint64 v = p[i + k];
      if (v >= t[0] && v <= t[nt - 1] && in_sorted(t, nt, v)) { if (c < max_out) out[c] = (guint64)(gsize)(p + i); c++; break; }
    }
  }
  return c;
}
`);
const scanVec = new NativeFunction(cm.scan_vec, 'int', ['pointer', 'uint64', 'pointer', 'int']);
const scanRefs = new NativeFunction(cm.scan_refs, 'int', ['pointer', 'uint64', 'pointer', 'int', 'pointer', 'int']);
const scanTL = new NativeFunction(cm.scan_tl, 'int', ['pointer', 'uint64', 'pointer', 'int', 'pointer', 'int']);
const outBuf = Memory.alloc(8 * MAXOUT);
let tgtBuf = null, tgtSize = 0;

function ours(a) { return within(a, outBuf, 8 * MAXOUT) || (tgtBuf !== null && within(a, tgtBuf, tgtSize)); }
function runScan(fn, extra) {
  const res = [];
  let faults = 0;
  // re-read the memory map each time: the game frees/maps memory while we scan
  const fresh = Process.enumerateRanges({ protection: 'rw-', coalesce: false }).filter(r => r.size <= SKIP_BIG && !badFile(r));
  fresh.forEach(r => {
    if (res.length >= MAXOUT) return;
    const n = Math.floor(r.size / 8);
    let c = 0;
    try { c = fn.apply(null, [r.base, uint64(n)].concat(extra).concat([outBuf, MAXOUT])); }
    catch (e) { faults++; return; }
    const k = Math.min(c, MAXOUT);
    for (let i = 0; i < k && res.length < MAXOUT; i++) {
      const a = outBuf.add(i * 8).readPointer();
      if (!ours(a)) res.push(a);
    }
  });
  if (faults) log('  (skipped ' + faults + ' ranges that faulted during scan)');
  return res;
}
function setTargets(ptrs) {
  const keys = Array.from(new Set(ptrs.map(pad))).sort();
  tgtSize = Math.max(8, keys.length * 8);
  tgtBuf = Memory.alloc(tgtSize);
  keys.forEach((s, i) => tgtBuf.add(i * 8).writeU64(uint64('0x' + s)));
  return keys.length;
}

// ---------------------------------------------------------------- 5
section('5. table struct (pocketPositions @+0x48, shape @+0x60)');
const vecHits = runScan(scanVec, []);
log('4-element vector candidates: ' + vecHits.length);
const groups = new Map();
vecHits.forEach(h => {
  const b = safeP(h); if (!ptrLike(b)) return;
  let a; try { a = new Float64Array(b.readByteArray(64)); } catch (e) { return; }
  for (let i = 0; i < 8; i++) if (!isFinite(a[i]) || Math.abs(a[i]) > 500) return;
  const xs = new Set([a[0], a[2], a[4], a[6]].map(v => v.toFixed(2)));
  const ys = new Set([a[1], a[3], a[5], a[7]].map(v => v.toFixed(2)));
  if (xs.size !== 2 || ys.size !== 2) return;
  const t = h.sub(0x48);
  let shape = null;
  const b2 = safeP(h.add(0x18)), e2 = safeP(h.add(0x20)), c2 = safeP(h.add(0x28));
  if (ptrLike(b2) && e2 && c2 && e2.compare(b2) > 0 && c2.compare(e2) >= 0) {
    const len = e2.sub(b2).toUInt32();
    if (len % 16 === 0 && len <= 16 * 256) { try { shape = Array.from(new Float64Array(b2.readByteArray(len))); } catch (e) { } }
  }
  const pockets = Array.from(a);
  const sig = pockets.map(v => v.toFixed(3)).join(',') + '|' + (shape ? shape.map(v => f(v, 3)).join(',') : '-');
  if (!groups.has(sig)) groups.set(sig, { pockets, shape, addrs: [] });
  groups.get(sig).addrs.push(t);
});
const tableBases = [];
const glist = Array.from(groups.values()).sort((p, q) => (q.shape ? 1 : 0) - (p.shape ? 1 : 0) || q.addrs.length - p.addrs.length);
log('distinct rectangle-like 4-point sets: ' + glist.length);
glist.slice(0, 8).forEach((g, gi) => {
  const t = g.addrs[0];
  log('\n[' + gi + '] ' + (g.shape ? 'TABLE-LIKE' : 'no shape vector') + ' x' + g.addrs.length + ' first@' + t);
  log('  pockets: ' + [0, 2, 4, 6].map(i => '(' + f(g.pockets[i], 3) + ',' + f(g.pockets[i + 1], 3) + ')').join(' '));
  if (!g.shape) return;
  g.addrs.forEach(a => tableBases.push(a));
  log('  id="' + readLibcxxString(t) + '" name="' + readLibcxxString(t.add(0x18)) + '"');
  log('  baselineWidth=' + f(safeD(t.add(0x30))) + ' baselineHeight=' + f(safeD(t.add(0x38))) + ' baselineOffset=' + f(safeD(t.add(0x40))));
  const pts = []; for (let i = 0; i + 1 < g.shape.length; i += 2) pts.push('(' + f(g.shape[i], 3) + ',' + f(g.shape[i + 1], 3) + ')');
  log('  shape[' + pts.length + ']: ' + pts.join(' '));
  const extra = []; for (let o = 0x78; o < 0x100; o += 8) extra.push('+0x' + o.toString(16) + '=' + f(safeD(t.add(o)), 4));
  log('  after shape: ' + extra.join(' '));
});

// ---------------------------------------------------------------- 6
section('6. TableLogic (+0x130 tableFriction, +0x1b0 cushionRestitution)');
const D = discs.map(d => d.b);
const Dset = new Set(D.map(p => p.toString()));
const arrays = new Map();
if (D.length > 0) {
  const ndt = setTargets(D);
  const L = runScan(scanRefs, [tgtBuf, ndt])
    .filter(a => !D.some(b => within(a, b, 0x100)));
  log('locations pointing at a disc: ' + L.length);
  L.slice(0, 20000).forEach(l => {
    let s = l;
    for (let i = 0; i < 64; i++) {
      const p1 = safeP(s.sub(8)), p2 = safeP(s.sub(16));
      if (p1 && Dset.has(p1.toString())) s = s.sub(8);
      else if (p2 && Dset.has(p2.toString())) s = s.sub(16);
      else break;
    }
    arrays.set(s.toString(), (arrays.get(s.toString()) || 0) + 1);
  });
  const big = Array.from(arrays.entries()).filter(e => e[1] >= 3).sort((a, b) => b[1] - a[1]);
  log('disc arrays (>=3 entries): ' + big.slice(0, 10).map(e => e[0] + ' x' + e[1]).join('  '));
}
const tgts = D.concat(Array.from(arrays.keys()).map(s => ptr(s))).concat(tableBases);
if (tgts.length === 0) {
  log('no targets (no discs / tables found) - skipping');
} else {
  const nt = setTargets(tgts);
  const tgtKind = new Map();
  D.forEach(p => tgtKind.set(p.toString(), 'disc'));
  arrays.forEach((n, k) => { if (!tgtKind.has(k)) tgtKind.set(k, 'discArray(x' + n + ')'); });
  tableBases.forEach(p => tgtKind.set(p.toString(), 'tableCfg'));
  const cands = runScan(scanTL, [tgtBuf, nt]);
  log('candidates: ' + cands.length);
  const tg = new Map();
  cands.forEach(B => {
    const a = safeD(B.add(0x130)), c = safeD(B.add(0x1b0));
    let ref = '';
    for (let o = 0; o < 0x600; o += 8) { const q = safeP(B.add(o)); if (q && tgtKind.has(q.toString())) { ref = '+0x' + o.toString(16) + '->' + tgtKind.get(q.toString()); break; } }
    const k = f(a, 5) + '/' + f(c, 5);
    if (!tg.has(k)) tg.set(k, { a, c, n: 0, ex: B, ref });
    tg.get(k).n++;
  });
  Array.from(tg.values()).sort((p, q) => q.n - p.n).slice(0, 15).forEach(g => {
    const nb = [0x120, 0x128, 0x138, 0x140, 0x1a0, 0x1a8, 0x1b8, 0x1c0].map(o => '+0x' + o.toString(16) + '=' + f(safeD(g.ex.add(o)), 3)).join(' ');
    log('  x' + g.n + ' +0x130=' + f(g.a, 5) + ' +0x1b0=' + f(g.c, 5) + ' ex@' + g.ex + ' ' + g.ref + '\n     ' + nb);
  });
}

section('DONE');
