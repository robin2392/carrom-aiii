'use strict';
// carrom_dump6.js - READ-ONLY. Find TableLogic by climbing the std::set nodes that hold the discs
// (TableLogic+0x168 / +0x180 are std::set; the root node's parent is the set's end-node inside TableLogic).
// Prints +0x130 (tableFriction) and +0x1b0 (cushion restitution) and the fields around them.
//   frida -U -F -l carrom_dump6.js -q -o dump6.txt

const GHIDRA_BASE = 0x100000;
const LIB_SPAN = 0x3800000;
const SKIP_BIG = 1024 * 1024 * 1024;
function log(s) { console.log(s); }
function hex2(b) { return ('0' + b.toString(16)).slice(-2); }
function dblPattern(v) { const m = Memory.alloc(8); m.writeDouble(v); return Array.from(new Uint8Array(m.readByteArray(8))).map(hex2).join(' '); }
function ptrPattern(p) { const m = Memory.alloc(8); m.writePointer(p); return Array.from(new Uint8Array(m.readByteArray(8))).map(hex2).join(' '); }
function safeD(p) { try { return p.readDouble(); } catch (e) { return NaN; } }
function safeP(p) { try { return p.readPointer(); } catch (e) { return null; } }
function within(a, base, size) { return a.compare(base) >= 0 && a.compare(base.add(size)) < 0; }
function badFile(r) {
  if (!r.file || !r.file.path) return false;
  const p = r.file.path;
  if (p.indexOf('dalvik') >= 0 || p.indexOf('jit-cache') >= 0) return true;
  return p.startsWith('/dev/') && p.indexOf('ashmem') < 0;
}
const RW = Process.enumerateRanges({ protection: 'rw-', coalesce: false }).filter(r => r.size <= SKIP_BIG && !badFile(r));
function scanAll(pat, limit) {
  const res = [];
  for (const r of RW) { if (res.length >= limit) break; try { Memory.scanSync(r.base, r.size, pat).forEach(h => res.push(h.address)); } catch (e) { } }
  return res;
}
let libBase = null;
Process.enumerateRanges('r--').forEach(r => { if (!libBase && r.file && r.file.path.indexOf('libgame-CARROM') >= 0 && r.file.offset === 0) libBase = r.base; });
function inLib(a) { return libBase !== null && a !== null && within(a, libBase, LIB_SPAN); }
function gh(a) { return '0x' + a.sub(libBase).add(GHIDRA_BASE).toString(16).replace('0x', ''); }
function nice(v) { return isFinite(v) && Math.abs(v) > 1e-6 && Math.abs(v) < 1e6; }
function cell(p) { const q = safeP(p); if (q === null) return '??'; if (q.isNull()) return '0'; const d = safeD(p); return nice(d) ? (Math.round(d * 10000) / 10000).toString() : (inLib(q) ? 'LIB' + gh(q) : 'p' + q.toString().slice(-6)); }

// 1. live discs
const discs = [];
[[1.91, 'puck'], [2.55, 'striker']].forEach(([rad, kind]) => {
  scanAll(dblPattern(rad), 5000).forEach(a => {
    if (!a.and(7).isNull()) return;
    const b = a.sub(0x20), m = safeD(b.add(0x78)), x = safeD(b.add(0x10)), y = safeD(b.add(0x18));
    if ((Math.abs(m - 5) < 1e-6 || Math.abs(m - 8.2) < 1e-6) && Math.abs(x) < 36 && Math.abs(y) < 36) discs.push({ b, kind });
  });
});
log('live discs on board: ' + discs.length);

// 2. climb from set nodes to the end-node
const found = new Map();
function climb(node, via, how) {
  for (let i = 0; i < 64; i++) {
    const par = safeP(node.add(0x10));
    if (par === null || par.isNull() || !par.and(7).isNull()) return;
    const pl = safeP(par), pr = safeP(par.add(8));
    const isChild = (pl && pl.equals(node)) || (pr && pr.equals(node));
    if (!isChild) return;
    const gp = safeP(par.add(0x10));
    const gpl = gp ? safeP(gp) : null, gpr = gp ? safeP(gp.add(8)) : null;
    const parIsChild = gp && !gp.isNull() && ((gpl && gpl.equals(par)) || (gpr && gpr.equals(par)));
    if (!parIsChild) {
      if (i === 0 && !(pl && pl.equals(node))) return;   // end-node only has a left child
      [0x170, 0x188].forEach(off => {
        const tl = par.sub(off);
        if (!found.has(tl.toString())) found.set(tl.toString(), { tl, off, via, valOff: how });
      });
      return;
    }
    node = par;
  }
}
const live = discs.slice(0, 3);
// (a) disc stored inline in the tree node
live.forEach(d => { for (let k = 0x20; k <= 0x60; k += 8) climb(d.b.sub(k), d.kind + ' inline', 'disc-0x' + k.toString(16)); });
// (b) node holds a pointer to the disc
const allRefs = [];
live.forEach(d => {
  const refs = scanAll(ptrPattern(d.b), 40).filter(a => a.and(7).isNull() && !within(a, d.b, 0x100));
  refs.forEach(L => { allRefs.push(L); for (let v = 0; v <= 0x40; v += 8) climb(L.sub(v), d.kind + ' ptr', 'ref-0x' + v.toString(16)); });
});
log('refs to first 3 discs: ' + allRefs.length);
allRefs.slice(0, 3).forEach(L => {
  const cells = []; for (let i = -8; i < 6; i++) cells.push((i === 0 ? '[' : '') + cell(L.add(8 * i)) + (i === 0 ? ']' : ''));
  log('  around ref ' + L + ': ' + cells.join(' '));
});
// (c) wrapper objects: find pointers INTO the block of refs, then climb from those
if (found.size === 0 && allRefs.length) {
  allRefs.sort((a, b) => a.compare(b));
  const lo = allRefs[0].sub(0x100), hi = allRefs[allRefs.length - 1].add(0x100);
  if (hi.sub(lo).compare(ptr('0x100000')) < 0) {
    const cm = new CModule(`
#include <glib.h>
int scan_range(const guint64 *p, guint64 n, guint64 lo, guint64 hi, guint64 *out, int max_out) {
  int c = 0; guint64 i;
  for (i = 0; i < n; i++) { guint64 v = p[i]; if (v >= lo && v < hi) { if (c < max_out) out[c] = (guint64)(gsize)(p + i); c++; } }
  return c;
}`);
    const scanR = new NativeFunction(cm.scan_range, 'int', ['pointer', 'uint64', 'uint64', 'uint64', 'pointer', 'int']);
    const out = Memory.alloc(8 * 4096);
    const into = [];
    RW.forEach(r => {
      let c = 0;
      try { c = scanR(r.base, uint64(Math.floor(r.size / 8)), uint64(lo.toString()), uint64(hi.toString()), out, 4096); } catch (e) { return; }
      for (let i = 0; i < Math.min(c, 4096); i++) {
        const a = out.add(8 * i).readPointer();
        if (!within(a, lo, hi.sub(lo).toUInt32()) && !within(a, out, 8 * 4096)) into.push(a);
      }
    });
    log('pointers into the ref block from outside: ' + into.length);
    into.slice(0, 200).forEach(L => { for (let v = 0; v <= 0x40; v += 8) climb(L.sub(v), 'wrapper', 'into-0x' + v.toString(16)); });
    into.slice(0, 3).forEach(L => {
      const cells = []; for (let i = -8; i < 6; i++) cells.push((i === 0 ? '[' : '') + cell(L.add(8 * i)) + (i === 0 ? ']' : ''));
      log('  around ' + L + ' -> ' + safeP(L) + ': ' + cells.join(' '));
    });
  } else log('ref block too spread out, skipping (c)');
}
log('TableLogic candidates: ' + found.size);
found.forEach(c => {
  const tl = c.tl;
  const vt = safeP(tl);
  const begin168 = safeP(tl.add(0x168)), begin180 = safeP(tl.add(0x180));
  log('\n== TL? @' + tl + ' (end-node at +0x' + c.off.toString(16) + ', via ' + c.via + ', value@+0x' + c.valOff.toString(16) + ')' +
    ' vtable=' + (inLib(vt) ? 'Ghidra ' + gh(vt) : vt));
  log('   +0x130 = ' + safeD(tl.add(0x130)) + '   +0x1b0 = ' + safeD(tl.add(0x1b0)) + '   set begins: ' + begin168 + ' ' + begin180);
  for (let o = 0; o < 0x260; o += 0x40) {
    const cells = []; for (let i = 0; i < 8; i++) cells.push(cell(tl.add(o + 8 * i)));
    log('   +0x' + o.toString(16).padStart(3, '0') + ': ' + cells.join(' '));
  }
});

// 3. dump every std::vector inside the real TableLogic
found.forEach(c => {
  const tl = c.tl;
  const f = safeD(tl.add(0x130)), e = safeD(tl.add(0x1b0));
  if (!(f > 0 && f < 5 && e > 0 && e < 3)) return;
  log('\n===== vectors inside TableLogic @' + tl + ' =====');
  for (let o = 0x0; o < 0x260; o += 8) {
    const b = safeP(tl.add(o)), en = safeP(tl.add(o + 8));
    if (!b || !en || b.isNull() || !b.and(7).isNull() || en.compare(b) <= 0) continue;
    if (en.sub(b).compare(ptr('0x2000')) > 0) continue;
    const n = en.sub(b).toUInt32();
    if (n < 16) continue;
    log('\n-- vector at +0x' + o.toString(16) + ': ' + n + ' bytes');
    const show = Math.min(n, 0x600);
    for (let r = 0; r < show; r += 0x40) {
      const cells = []; for (let i = 0; i < 8 && r + 8 * i < show; i++) cells.push(cell(b.add(r + 8 * i)));
      log('   +0x' + r.toString(16).padStart(3, '0') + ': ' + cells.join(' '));
    }
  }
});
log('\nDONE');
