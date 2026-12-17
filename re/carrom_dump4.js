'use strict';
// carrom_dump4.js - READ-ONLY. Decode table configs (names, pockets, shape) and the
// physics config around pocketRadius / friction / restitution / ballInPocketSpeedFactor.
//   frida -U -F -l carrom_dump4.js -q -o dump4.txt
//
// Config tree format (worked out from dump3):
//   key node:  +0x00 next, +0x08 hash, +0x10 key string (byte0 = len*2, chars follow),
//              +0x20 type ptr, +0x28 payload, +0x30 tag (low byte)
//   a key whose tag is 6 (object) usually keeps its real value in a "_value" node 0x40 before it
//   tags: 1 int (s32), 2 double, 4 string (payload -> string), 5 array (payload -> [begin,end,cap],
//         elements are 16-byte {payload, tag}), 6 object

const SKIP_BIG = 1024 * 1024 * 1024;
function log(s) { console.log(s); }
function section(t) { log('\n===== ' + t + ' ====='); }
function hex2(b) { return ('0' + b.toString(16)).slice(-2); }
function asciiPattern(s) { return Array.from(s).map(c => hex2(c.charCodeAt(0))).join(' '); }
function ptrPattern(p) { const m = Memory.alloc(8); m.writePointer(p); return Array.from(new Uint8Array(m.readByteArray(8))).map(hex2).join(' '); }
function safeD(p) { try { return p.readDouble(); } catch (e) { return NaN; } }
function safeP(p) { try { return p.readPointer(); } catch (e) { return null; } }
function safeU8(p) { try { return p.readU8(); } catch (e) { return -1; } }
function safeS32(p) { try { return p.readS32(); } catch (e) { return NaN; } }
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
  for (const r of RW) {
    if (res.length >= limit) break;
    try { Memory.scanSync(r.base, r.size, pat).forEach(h => res.push(h.address)); } catch (e) { }
  }
  return res.slice(0, limit);
}
function n3(v) { return Number.isInteger(v) ? String(v) : (isFinite(v) ? (Math.round(v * 10000) / 10000).toString() : String(v)); }
function printable(s) { return typeof s === 'string' && /^[\x20-\x7e]*$/.test(s); }

function readStr(p) {
  const b = safeU8(p); if (b < 0) return null;
  try {
    if (!(b & 1)) { const n = b >> 1; return n <= 22 ? p.add(1).readUtf8String(n) : null; }
    // long form guesses: [cap|1][size][ptr]  or  [cap|1][ptr]
    const size = p.add(8).readU64().toNumber();
    if (size > 0 && size < 200) { const s = p.add(16).readPointer().readUtf8String(size); if (printable(s)) return s; }
    const s2 = p.add(8).readPointer().readCString(); if (printable(s2) && s2.length < 200) return s2;
  } catch (e) { }
  return null;
}
function decodeVal(payloadAddr, tag, depth) {
  if (tag === 1) return n3(safeS32(payloadAddr));
  if (tag === 2) return n3(safeD(payloadAddr));
  if (tag === 3) return 'bool:' + safeU8(payloadAddr);
  if (tag === 4) { const q = safeP(payloadAddr); const s = q ? readStr(q) : null; return s !== null ? JSON.stringify(s) : 'str?'; }
  if (tag === 5) {
    if (depth > 3) return '[..]';
    const h = safeP(payloadAddr); if (!h) return '[?]';
    const b = safeP(h), e = safeP(h.add(8)); if (!b || !e) return '[?]';
    const n = e.sub(b).toInt32() / 16; if (!(n >= 0 && n <= 200)) return '[bad n]';
    const out = [];
    for (let i = 0; i < n; i++) { const el = b.add(16 * i); out.push(decodeVal(el, safeU8(el.add(8)), depth + 1)); }
    return '[' + out.join(',') + ']';
  }
  if (tag === 6) return '{obj}';
  return 'tag' + tag;
}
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
  const tag = safeU8(node.add(0x30));
  if (tag < 1 || tag > 6) return null;
  return s;
}
function nodeValue(node) {
  const tag = safeU8(node.add(0x30));
  if (tag === 6 && readKey(node.sub(0x40)) === '_value') { const v = node.sub(0x40); return decodeVal(v.add(0x28), safeU8(v.add(0x30)), 0); }
  return decodeVal(node.add(0x28), tag, 0);
}
// walk a region and print key = value for every key node in it
function walk(start, len, seen) {
  const rows = [];
  for (let o = 0; o < len; o += 16) {
    const nd = start.add(o);
    if (seen.has(nd.toString())) continue;
    const k = readKey(nd);
    if (k === null || k === '_value') continue;
    seen.add(nd.toString());
    rows.push({ nd, k, v: nodeValue(nd) });
  }
  return rows;
}

// ---------------------------------------------------------------- 1
section('1. tables');
const pk = scanAll('1e ' + asciiPattern('pocketPositions'), 50).map(a => a.sub(0x10));
const sh = scanAll('0a ' + asciiPattern('shape') + ' 00', 200).map(a => a.sub(0x10));
const anchors = pk.concat(sh).sort((a, b) => a.compare(b));
log('anchors: ' + anchors.length);
const seen1 = new Set();
let rows = [];
anchors.forEach(a => { rows = rows.concat(walk(a.sub(0x300), 0x600, seen1)); });
rows.sort((a, b) => a.nd.compare(b.nd));
// group: start a new table when a key repeats
let cur = {}; const tables = [];
rows.forEach(r => {
  if (['baselineHeight', 'baselineOffset', 'baselineWidth', 'id', 'name', 'pocketPositions', 'shape'].indexOf(r.k) < 0) {
    log('  (other key) ' + r.nd + ' ' + r.k + ' = ' + r.v); return;
  }
  if (cur[r.k] !== undefined) { tables.push(cur); cur = {}; }
  cur[r.k] = r.v; if (!cur._at) cur._at = r.nd;
});
if (Object.keys(cur).length) tables.push(cur);
tables.forEach((t, i) => {
  log('\n[' + i + '] @' + t._at + ' id=' + t.id + ' name=' + t.name);
  log('   baseline offset=' + t.baselineOffset + ' width=' + t.baselineWidth + ' height=' + t.baselineHeight);
  log('   pockets=' + t.pocketPositions);
  log('   shape=' + t.shape);
});

// ---------------------------------------------------------------- 2
section('2. physics config around known keys');
const anchorKeys = ['pocketRadius', 'friction', 'restitution', 'mass', 'radius'];
const seen2 = new Set();
anchorKeys.forEach(k => {
  const hits = scanAll(hex2(k.length * 2) + ' ' + asciiPattern(k) + ' 00', 40).map(a => a.sub(0x10)).filter(n => readKey(n) === k);
  log('\n-- anchor "' + k + '": ' + hits.length + ' key nodes');
  hits.slice(0, 6).forEach(h => {
    const rs = walk(h.sub(0x800), 0x1000, seen2);
    if (!rs.length) return;
    log(' region ' + h.sub(0x800) + ':');
    rs.forEach(r => log('   ' + r.k + ' = ' + r.v));
  });
});

// ---------------------------------------------------------------- 3
section('3. long key ballInPocketSpeedFactor');
const bs = scanAll(asciiPattern('ballInPocketSpeedFactor'), 6);
log('text hits: ' + bs.length);
bs.slice(0, 3).forEach(s => {
  const refs = scanAll(ptrPattern(s), 5);
  log('-- string @' + s + ' referenced from: ' + refs.join(' '));
  refs.slice(0, 2).forEach(f => {
    // assume f is inside a key node; try node starts f-0x10, f-0x18, f-0x20
    [0x18, 0x20, 0x10].forEach(back => {
      const nd = f.sub(back);
      const tag = safeU8(nd.add(0x30));
      if (tag >= 1 && tag <= 6) log('   node?@' + nd + ' (ref at +0x' + back.toString(16) + ') tag=' + tag + ' value=' + nodeValue(nd));
    });
    const st = f.sub(0x50);
    const cells = []; for (let i = 0; i < 20; i++) { const p = st.add(8 * i); const d = safeD(p); const q = safeP(p); cells.push(isFinite(d) && Math.abs(d) > 1e-4 && Math.abs(d) < 1e5 ? n3(d) : (q ? q.toString() : '?')); }
    log('   raw from ref-0x50: ' + cells.join(' '));
  });
});

section('DONE');
