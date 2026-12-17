'use strict';
// carrom_dump3.js - READ-ONLY. Decode the config tree (tables), find physics keys,
// and trace who owns the disc-pointer block.
// Run during a match, your turn, nothing moving:
//   frida -U -F -l carrom_dump3.js -q -o dump3.txt

const GHIDRA_BASE = 0x100000;
const LIB_SPAN = 0x3800000;
const SKIP_BIG = 1024 * 1024 * 1024;

function log(s) { console.log(s); }
function section(t) { log('\n===== ' + t + ' ====='); }
function f(v, d) { if (d === undefined) d = 4; return (typeof v === 'number' && isFinite(v)) ? v.toFixed(d) : String(v); }
function hex2(b) { return ('0' + b.toString(16)).slice(-2); }
function asciiPattern(s) { return Array.from(s).map(c => hex2(c.charCodeAt(0))).join(' '); }
function dblPattern(v) { const m = Memory.alloc(8); m.writeDouble(v); return Array.from(new Uint8Array(m.readByteArray(8))).map(hex2).join(' '); }
function ptrPattern(p) { const m = Memory.alloc(8); m.writePointer(p); return Array.from(new Uint8Array(m.readByteArray(8))).map(hex2).join(' '); }
function safeD(p) { try { return p.readDouble(); } catch (e) { return NaN; } }
function safeF(p) { try { return p.readFloat(); } catch (e) { return NaN; } }
function safeP(p) { try { return p.readPointer(); } catch (e) { return null; } }
function safeU8(p) { try { return p.readU8(); } catch (e) { return -1; } }
function within(a, base, size) { return a.compare(base) >= 0 && a.compare(base.add(size)) < 0; }
function badFile(r) {
  if (!r.file || !r.file.path) return false;
  const p = r.file.path;
  if (p.indexOf('dalvik') >= 0 || p.indexOf('jit-cache') >= 0) return true;
  return p.startsWith('/dev/') && p.indexOf('ashmem') < 0;
}
function rw() { return Process.enumerateRanges({ protection: 'rw-', coalesce: false }).filter(r => r.size <= SKIP_BIG && !badFile(r)); }
function nice(v) { return isFinite(v) && Math.abs(v) > 1e-4 && Math.abs(v) < 1e5; }
function cell(p) { const q = safeP(p); if (q === null) return '??'; if (q.isNull()) return '0'; const d = safeD(p); return nice(d) ? f(d, 3) : ('p' + q.toString().slice(-6)); }
function rowDump(p, n) { const c = []; for (let i = 0; i < n; i++) c.push(cell(p.add(8 * i))); return c.join(' '); }
function heapPtr(q) { return q !== null && !q.isNull() && q.compare(ptr('0x10000')) > 0 && q.compare(ptr('0x1000000000000')) < 0 && q.and(7).isNull(); }

let libBase = null;
Process.enumerateRanges('r--').forEach(r => {
  if (!libBase && r.file && r.file.path.indexOf('libgame-CARROM') >= 0 && r.file.offset === 0) libBase = r.base;
});
function inLib(a) { return libBase !== null && a !== null && within(a, libBase, LIB_SPAN); }
function gh(a) { return '0x' + a.sub(libBase).add(GHIDRA_BASE).toString(16).replace('0x', ''); }

// ---------------------------------------------------------------- 1
section('1. config tree around tables');
// key node: +0x00 next, +0x08 hash, +0x10 len*2 byte, +0x11 chars, +0x20 value object
// value object: +0x00 (+0x20 of node) type ptr, +0x08 payload (double/int/ptr), +0x10 low byte = tag
function readKey(node) {
  const lb = safeU8(node.add(0x10));
  if (lb < 2 || (lb & 1)) return null;
  const L = lb >> 1; if (L > 15) return null;
  let s = '';
  for (let i = 0; i < L; i++) {
    const c = safeU8(node.add(0x11 + i));
    if (!((c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95)) return null;
    s += String.fromCharCode(c);
  }
  if (L < 15 && safeU8(node.add(0x11 + L)) !== 0) return null;
  const v = safeP(node.add(0x20)); if (v === null || v.isNull()) return null;
  return s;
}
function describeValue(vnode) {
  // vnode = the "_value" node; payload at +0x28, tag at +0x30
  const tag = safeU8(vnode.add(0x30));
  const payload = vnode.add(0x28);
  if (tag === 2) return 'double ' + f(safeD(payload), 5);
  if (tag === 1) { try { return 'int ' + payload.readS64(); } catch (e) { return 'int ?'; } }
  if (tag === 5) return 'array @' + safeP(payload);
  let s = 'tag' + tag + ' raw[' + rowDump(vnode.add(0x20), 3) + ']';
  const q = safeP(payload);
  if (heapPtr(q)) { try { const t = q.readCString(); if (t && /^[\x20-\x7e]{1,60}$/.test(t)) s += ' str="' + t + '"'; } catch (e) { } }
  // short inline string at +0x28?
  const lb = safeU8(payload); if (lb > 0 && !(lb & 1) && (lb >> 1) < 23) { try { const t = payload.add(1).readUtf8String(lb >> 1); if (/^[\x20-\x7e]+$/.test(t)) s += ' sso="' + t + '"'; } catch (e) { } }
  return s;
}
const hits = [];
rw().forEach(r => { try { Memory.scanSync(r.base, r.size, '1e ' + asciiPattern('pocketPositions')).forEach(h => hits.push(h.address.sub(0x10))); } catch (e) { } });
log('pocketPositions key nodes: ' + hits.length);
const arraysToDump = [];
const doneRegions = [];
hits.forEach(node => {
  if (doneRegions.some(r => within(node, r.s, r.n))) return;
  const s = node.sub(0x600), n = 0xc00;
  doneRegions.push({ s, n });
  log('\n-- region ' + s + ' --');
  for (let o = 0; o < n; o += 16) {
    const nd = s.add(o);
    const key = readKey(nd);
    if (key === null || key === '_value') continue;
    const vn = nd.sub(0x40);
    const vk = readKey(vn);
    let desc = vk === '_value' ? describeValue(vn) : ('(no _value node at -0x40) obj[' + rowDump(nd.add(0x20), 4) + ']');
    log('  ' + nd + ' ' + key + ' = ' + desc);
    if (desc.startsWith('array @')) arraysToDump.push({ key, p: safeP(vn.add(0x28)), vn });
  }
});

section('1b. arrays (pocketPositions / shape)');
const seenArr = new Set();
arraysToDump.forEach(a => {
  if (!a.p || seenArr.has(a.p.toString())) return; seenArr.add(a.p.toString());
  log('\n' + a.key + ' @' + a.p + '   _value node raw: ' + rowDump(a.vn.add(0x20), 4));
  for (let r = 0; r < 0x180; r += 0x40) log('   +0x' + r.toString(16) + ': ' + rowDump(a.p.add(r), 8));
  // second level: follow the first 8 heap pointers
  let followed = 0;
  for (let o = 0; o < 0x180 && followed < 8; o += 8) {
    const q = safeP(a.p.add(o));
    if (!heapPtr(q) || inLib(q)) continue;
    followed++;
    log('     *(+0x' + o.toString(16) + ') ' + q + ': ' + rowDump(q, 8));
  }
});

// ---------------------------------------------------------------- 2
section('2. physics-looking key names in heap');
const subs = ['riction', 'estitution', 'ushion', 'peedFactor', 'adius', 'apture', 'ollision'];
const names = new Map();
rw().forEach(r => {
  subs.forEach(sub => {
    let hs = []; try { hs = Memory.scanSync(r.base, r.size, asciiPattern(sub)); } catch (e) { return; }
    hs.slice(0, 300).forEach(h => {
      try {
        let s = h.address, n = 0;
        while (n < 48) { const c = s.sub(1).readU8(); if (c < 32 || c > 126) break; s = s.sub(1); n++; }
        const str = s.readCString(); if (!str || str.length > 60) return;
        if (!names.has(str)) names.set(str, []);
        names.get(str).push(s);
      } catch (e) { }
    });
  });
});
Array.from(names.keys()).sort().slice(0, 120).forEach(k => log('  ' + k + '  x' + names.get(k).length));

section('2b. raw context of interesting keys');
['ballInPocketSpeedFactor', 'friction', 'tableFriction', 'cushionRestitution', 'restitution', 'pocketRadius'].forEach(k => {
  const at = names.get(k) || [];
  at.slice(0, 3).forEach(a => {
    log('-- "' + k + '" @' + a);
    const st = a.sub(0x30).and(ptr('0xfffffffffffffff8'));
    for (let r = 0; r < 0xa0; r += 0x40) log('   ' + rowDump(st.add(r), 8));
  });
});

// ---------------------------------------------------------------- 3
section('3. who owns the disc-pointer block');
const discs = [];
[[1.91, 'puck'], [2.55, 'striker']].forEach(([rad, kind]) => {
  rw().forEach(r => {
    let hs = []; try { hs = Memory.scanSync(r.base, r.size, dblPattern(rad)); } catch (e) { return; }
    hs.forEach(h => {
      if (!h.address.and(7).isNull()) return;
      const b = h.address.sub(0x20), m = safeD(b.add(0x78)), x = safeD(b.add(0x10));
      if ((Math.abs(m - 5) < 1e-6 || Math.abs(m - 8.2) < 1e-6) && Math.abs(x) < 1e6) discs.push(b);
    });
  });
});
const refs = [];
discs.forEach(d => rw().forEach(r => {
  let hs = []; try { hs = Memory.scanSync(r.base, r.size, ptrPattern(d)); } catch (e) { return; }
  hs.forEach(h => { if (h.address.and(7).isNull() && !within(h.address, d, 0x100)) refs.push(h.address); });
}));
refs.sort((a, b) => a.compare(b));
log('discs=' + discs.length + ' refs=' + refs.length + (refs.length ? ' span ' + refs[0] + '..' + refs[refs.length - 1] : ''));
if (refs.length) {
  const lo = refs[0].sub(0x200), hi = refs[refs.length - 1].add(0x100);
  log('block dump (8 qwords per row):');
  for (let p = lo; p.compare(hi) < 0; p = p.add(0x40)) log('  ' + p + ': ' + rowDump(p, 8));
  // find pointers into [lo, hi)
  const cm = new CModule(`
#include <glib.h>
int scan_range(const guint64 *p, guint64 n, guint64 lo, guint64 hi, guint64 *out, int max_out) {
  int c = 0; guint64 i;
  for (i = 0; i < n; i++) { guint64 v = p[i]; if (v >= lo && v < hi) { if (c < max_out) out[c] = (guint64)(gsize)(p + i); c++; } }
  return c;
}`);
  const scanR = new NativeFunction(cm.scan_range, 'int', ['pointer', 'uint64', 'uint64', 'uint64', 'pointer', 'int']);
  const out = Memory.alloc(8 * 4096);
  const owners = [];
  rw().forEach(r => {
    let c = 0;
    try { c = scanR(r.base, uint64(Math.floor(r.size / 8)), uint64(lo.toString()), uint64(hi.toString()), out, 4096); } catch (e) { return; }
    for (let i = 0; i < Math.min(c, 4096); i++) {
      const a = out.add(8 * i).readPointer();
      if (!within(a, lo, hi.sub(lo).toUInt32()) && !within(a, out, 8 * 4096)) owners.push({ at: a, to: safeP(a) });
    }
  });
  log('pointers into the block from outside: ' + owners.length);
  owners.slice(0, 30).forEach(o => {
    let objStart = null, vt = null;
    for (let k = 0; k <= 0x2000; k += 8) { const q = safeP(o.at.sub(k)); if (inLib(q)) { objStart = o.at.sub(k); vt = q; break; } }
    let line = '  @' + o.at + ' -> ' + o.to;
    if (objStart) {
      line += ' | obj@' + objStart + ' field +0x' + o.at.sub(objStart).toString(16).replace('0x', '') + ' vtable Ghidra ' + gh(vt) +
        ' | +0x130 d=' + f(safeD(objStart.add(0x130))) + ' f=' + f(safeF(objStart.add(0x130))) +
        ' | +0x1b0 d=' + f(safeD(objStart.add(0x1b0))) + ' f=' + f(safeF(objStart.add(0x1b0)));
    } else line += ' | no vtable within 0x2000';
    log(line);
  });
  // also dump the first owner object region so we can eyeball the fields
  const o0 = owners.find(o => true);
  if (o0) {
    log('context around first owner pointer (from -0x200):');
    const st = o0.at.sub(0x200);
    for (let r = 0; r < 0x400; r += 0x40) log('  ' + (r < 0x200 ? '-' : '+') + '0x' + Math.abs(r - 0x200).toString(16) + ': ' + rowDump(st.add(r), 8));
  }
}

section('DONE');
