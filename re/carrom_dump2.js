'use strict';
// carrom_dump2.js - READ-ONLY. Second pass: find pocket positions / walls by value pattern,
// raw-dump the config tree, and look for TableLogic around objects that point at discs.
// Run during a match, your turn, nothing moving:
//   frida -U -F -l carrom_dump2.js -q -o dump2.txt

const GHIDRA_POCKET_STR = 0x012c7f11;
const GHIDRA_BASE = 0x100000;
const LIB_SPAN = 0x3800000;
const SKIP_BIG = 1024 * 1024 * 1024;
const MAXOUT = 200000;

function log(s) { console.log(s); }
function section(t) { log('\n===== ' + t + ' ====='); }
function f(v, d) { if (d === undefined) d = 4; return (typeof v === 'number' && isFinite(v)) ? v.toFixed(d) : String(v); }
function hex2(b) { return ('0' + b.toString(16)).slice(-2); }
function asciiPattern(s) { return Array.from(s).map(c => hex2(c.charCodeAt(0))).join(' '); }
function dblPattern(v) { const m = Memory.alloc(8); m.writeDouble(v); return Array.from(new Uint8Array(m.readByteArray(8))).map(hex2).join(' '); }
function safeD(p) { try { return p.readDouble(); } catch (e) { return NaN; } }
function safeF(p) { try { return p.readFloat(); } catch (e) { return NaN; } }
function safeP(p) { try { return p.readPointer(); } catch (e) { return null; } }
function within(a, base, size) { return a.compare(base) >= 0 && a.compare(base.add(size)) < 0; }
function badFile(r) {
  if (!r.file || !r.file.path) return false;
  const p = r.file.path;
  if (p.indexOf('dalvik') >= 0 || p.indexOf('jit-cache') >= 0) return true;
  return p.startsWith('/dev/') && p.indexOf('ashmem') < 0;
}
function rw() { return Process.enumerateRanges({ protection: 'rw-', coalesce: false }).filter(r => r.size <= SKIP_BIG && !badFile(r)); }
function nice(v) { return isFinite(v) && Math.abs(v) > 1e-4 && Math.abs(v) < 1e5; }
function dval(p) { const d = safeD(p); return nice(d) ? f(d, 4) : ''; }

// ---- lib base
let libBase = null;
Process.enumerateRanges('r--').forEach(r => {
  if (libBase || !r.file || r.file.path.indexOf('libgame-CARROM') < 0 || r.file.offset !== 0) return;
  libBase = r.base;
});
function inLib(a) { return libBase !== null && a !== null && within(a, libBase, LIB_SPAN); }
function gh(a) { return '0x' + a.sub(libBase).add(GHIDRA_BASE).toString(16).replace('0x', ''); }
section('0. lib');
log('libBase=' + libBase + ' (Ghidra = runtime - libBase + 0x100000)');

// ---- C scanners
const cm = new CModule(`
#include <glib.h>
typedef union { guint64 u; double d; } U;
typedef union { guint32 u; float f; } UF;
static double ab(double v) { return v < 0 ? -v : v; }
static int okv(double v) { v = ab(v); return v >= 20.0 && v <= 40.0; }
/* 4 (x,y) double pairs, stride s qwords, same |x| and |y|, one in each quadrant */
int scan_pockets_d(const guint64 *p, guint64 n, guint64 *out, int max_out) {
  int c = 0, s, k; guint64 i;
  if (n < 40) return 0;
  for (i = 0; i + 34 < n; i++) {
    U a; a.u = p[i]; if (!okv(a.d)) continue;
    for (s = 2; s <= 8; s++) {
      double X[4], Y[4]; int ok = 1, q = 0;
      for (k = 0; k < 4; k++) { U ux, uy; ux.u = p[i + k * s]; uy.u = p[i + k * s + 1]; X[k] = ux.d; Y[k] = uy.d; }
      for (k = 0; k < 4 && ok; k++) {
        if (!okv(X[k]) || !okv(Y[k])) ok = 0;
        else if (ab(ab(X[k]) - ab(X[0])) > 1e-6 || ab(ab(Y[k]) - ab(Y[0])) > 1e-6) ok = 0;
        else q |= 1 << ((X[k] > 0 ? 2 : 0) + (Y[k] > 0 ? 1 : 0));
      }
      if (!ok || q != 15) continue;
      if (c < max_out) { out[2 * c] = (guint64)(gsize)(p + i); out[2 * c + 1] = s; }
      c++;
    }
  }
  return c;
}
/* same with 32-bit floats, stride s floats */
int scan_pockets_f(const guint32 *p, guint64 n, guint64 *out, int max_out) {
  int c = 0, s, k; guint64 i;
  if (n < 40) return 0;
  for (i = 0; i + 34 < n; i++) {
    UF a; a.u = p[i]; if (!okv(a.f)) continue;
    for (s = 2; s <= 8; s++) {
      double X[4], Y[4]; int ok = 1, q = 0;
      for (k = 0; k < 4; k++) { UF ux, uy; ux.u = p[i + k * s]; uy.u = p[i + k * s + 1]; X[k] = ux.f; Y[k] = uy.f; }
      for (k = 0; k < 4 && ok; k++) {
        if (!okv(X[k]) || !okv(Y[k])) ok = 0;
        else if (ab(ab(X[k]) - ab(X[0])) > 1e-4 || ab(ab(Y[k]) - ab(Y[0])) > 1e-4) ok = 0;
        else q |= 1 << ((X[k] > 0 ? 2 : 0) + (Y[k] > 0 ? 1 : 0));
      }
      if (!ok || q != 15) continue;
      if (c < max_out) { out[2 * c] = (guint64)(gsize)(p + i); out[2 * c + 1] = s; }
      c++;
    }
  }
  return c;
}
`);
const outBuf = Memory.alloc(16 * MAXOUT);
const scanD = new NativeFunction(cm.scan_pockets_d, 'int', ['pointer', 'uint64', 'pointer', 'int']);
const scanF = new NativeFunction(cm.scan_pockets_f, 'int', ['pointer', 'uint64', 'pointer', 'int']);
function runPairs(fn, unit) {
  const res = []; let faults = 0;
  rw().forEach(r => {
    let c = 0;
    try { c = fn(r.base, uint64(Math.floor(r.size / unit)), outBuf, MAXOUT); } catch (e) { faults++; return; }
    for (let i = 0; i < Math.min(c, MAXOUT); i++) {
      const a = outBuf.add(16 * i).readPointer();
      if (!within(a, outBuf, 16 * MAXOUT)) res.push({ a, s: outBuf.add(16 * i + 8).readU32() });
    }
  });
  if (faults) log('  (skipped ' + faults + ' faulting ranges)');
  return res;
}

// ---------------------------------------------------------------- 1
section('1. pocket-like 4-corner sets (|x|,|y| in 20..40)');
[['double', scanD, 8], ['float', scanF, 4]].forEach(([kind, fn, unit]) => {
  const hits = runPairs(fn, unit);
  const groups = new Map();
  hits.forEach(h => {
    const pts = [];
    for (let k = 0; k < 4; k++) {
      const pa = h.a.add(k * h.s * unit);
      const x = unit === 8 ? safeD(pa) : safeF(pa), y = unit === 8 ? safeD(pa.add(8)) : safeF(pa.add(4));
      pts.push('(' + f(x, 3) + ',' + f(y, 3) + ')');
    }
    const key = pts.join(' ') + ' stride=' + h.s;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(h);
  });
  log(kind + ': ' + hits.length + ' hits, ' + groups.size + ' distinct');
  Array.from(groups.entries()).sort((p, q) => q[1].length - p[1].length).slice(0, 12).forEach(([key, hs]) => {
    const h = hs[0];
    log('  x' + hs.length + ' ' + key + ' @' + h.a);
    // context: 0x60 before .. 0x140 after, as doubles (or floats)
    const start = h.a.sub(0x60);
    for (let row = 0; row < 0x1a0; row += 0x40) {
      const cells = [];
      for (let o = 0; o < 0x40; o += unit) {
        const p = start.add(row + o);
        const v = unit === 8 ? safeD(p) : safeF(p);
        cells.push(nice(v) ? f(v, 3) : (v === 0 ? '0' : '.'));
      }
      log('     ' + (row - 0x60 >= 0 ? '+' : '-') + '0x' + Math.abs(row - 0x60).toString(16) + ': ' + cells.join(' '));
    }
  });
});

// ---------------------------------------------------------------- 2
section('2. raw dump of config tree around heap "pocketPositions"');
const strHits = [];
rw().forEach(r => { try { Memory.scanSync(r.base, r.size, asciiPattern('pocketPositions')).forEach(h => strHits.push(h.address)); } catch (e) { } });
log('heap hits: ' + strHits.length);
strHits.slice(0, 1).forEach(a => {
  const start = a.sub(0x80).and(ptr('0xfffffffffffffff8'));
  log('--- around ' + a + ' (qword | double | ascii | lib?) ---');
  for (let o = 0; o < 0x300; o += 8) {
    const p = start.add(o);
    let q = safeP(p); let asc = '';
    try { asc = Array.from(new Uint8Array(p.readByteArray(8))).map(b => (b >= 32 && b < 127) ? String.fromCharCode(b) : '.').join(''); } catch (e) { }
    log('  ' + p + ' ' + q + ' ' + dval(p).padStart(12) + ' ' + asc + (inLib(q) ? ' LIB:' + gh(q) : ''));
  }
});

// ---------------------------------------------------------------- 3
section('3. objects pointing at live discs (vtables + TableLogic offsets)');
const discs = [];
[[1.91, 'puck'], [2.55, 'striker']].forEach(([rad, kind]) => {
  rw().forEach(r => {
    let hits = []; try { hits = Memory.scanSync(r.base, r.size, dblPattern(rad)); } catch (e) { return; }
    hits.forEach(h => {
      if (!h.address.and(7).isNull()) return;
      const b = h.address.sub(0x20); const m = safeD(b.add(0x78));
      const x = safeD(b.add(0x10));
      if ((Math.abs(m - 5) < 1e-6 || Math.abs(m - 8.2) < 1e-6) && Math.abs(x) < 1e6) discs.push({ b, kind });
    });
  });
});
const Dset = new Set(discs.map(d => d.b.toString()));
log('discs: ' + discs.length);
discs.slice(0, 2).forEach(d => { const v = safeP(d.b); log('  ' + d.kind + ' vtable ' + v + (inLib(v) ? ' = Ghidra ' + gh(v) : '')); });
const refs = [];
discs.forEach(d => {
  const pat = Array.from(new Uint8Array((() => { const m = Memory.alloc(8); m.writePointer(d.b); return m.readByteArray(8); })())).map(hex2).join(' ');
  rw().forEach(r => {
    let hits = []; try { hits = Memory.scanSync(r.base, r.size, pat); } catch (e) { return; }
    hits.forEach(h => { if (h.address.and(7).isNull() && !within(h.address, d.b, 0x100)) refs.push({ at: h.address, d }); });
  });
});
log('references to discs: ' + refs.length);
refs.slice(0, 40).forEach(rf => {
  // walk back to the nearest qword that is a vtable (pointer into the .so) = likely object start
  let objStart = null, vt = null;
  for (let k = 0; k <= 0x800; k += 8) {
    const q = safeP(rf.at.sub(k));
    if (inLib(q)) { objStart = rf.at.sub(k); vt = q; break; }
  }
  let line = '  ref@' + rf.at + ' -> ' + rf.d.kind;
  if (objStart) {
    line += ' | obj@' + objStart + ' +0x' + rf.at.sub(objStart).toString(16).replace('0x', '') + ' vtable Ghidra ' + gh(vt);
    const d130 = safeD(objStart.add(0x130)), d1b0 = safeD(objStart.add(0x1b0));
    const f130 = safeF(objStart.add(0x130)), f1b0 = safeF(objStart.add(0x1b0));
    line += ' | dbl +0x130=' + f(d130) + ' +0x1b0=' + f(d1b0) + ' | flt +0x130=' + f(f130) + ' +0x1b0=' + f(f1b0);
  } else line += ' | no vtable within 0x800 before';
  log(line);
});

section('DONE');
