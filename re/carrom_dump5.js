'use strict';
// carrom_dump5.js - READ-ONLY. Print every arena ("tier") config that has a pocketRadius,
// decoded properly (all keys + values).
//   frida -U -F -l carrom_dump5.js -q -o dump5.txt
//
// Config tree format (confirmed):
//   node: +0x00 next, +0x08 hash, +0x10 key (libc++ string, 24 bytes), +0x28 payload, +0x30 tag
//   tags: 1 int, 2 double, 3 bool?, 4 string (payload -> libc++ string), 5 array (payload -> [begin,end,cap]
//         of 16-byte {payload,tag}), 6 object (payload -> hash map; first node at map+0x10)

const SKIP_BIG = 1024 * 1024 * 1024;
const SPAN_MARGIN = 0x600000;
function log(s) { console.log(s); }
function section(t) { log('\n===== ' + t + ' ====='); }
function hex2(b) { return ('0' + b.toString(16)).slice(-2); }
function asciiPattern(s) { return Array.from(s).map(c => hex2(c.charCodeAt(0))).join(' '); }
function safeD(p) { try { return p.readDouble(); } catch (e) { return NaN; } }
function safeP(p) { try { return p.readPointer(); } catch (e) { return null; } }
function safeU8(p) { try { return p.readU8(); } catch (e) { return -1; } }
function safeS32(p) { try { return p.readS32(); } catch (e) { return NaN; } }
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
function n4(v) { return Number.isInteger(v) ? String(v) : (isFinite(v) ? (Math.round(v * 10000) / 10000).toString() : String(v)); }
function printable(s) { return typeof s === 'string' && /^[\x20-\x7e -￿]*$/.test(s); }

function readStd(p) {          // libc++ std::string
  const b = safeU8(p); if (b < 0) return null;
  try {
    if (!(b & 1)) { const n = b >> 1; if (n > 22) return null; const s = n ? p.add(1).readUtf8String(n) : ''; return printable(s) ? s : null; }
    const size = p.add(8).readU64().toNumber();
    if (size > 300) return null;
    const s = p.add(16).readPointer().readUtf8String(size);
    return printable(s) ? s : null;
  } catch (e) { return null; }
}
function isNode(nd) {
  if (nd === null || nd.isNull()) return false;
  const tag = safeU8(nd.add(0x30));
  if (tag < 1 || tag > 6) return false;
  const k = readStd(nd.add(0x10));
  return k !== null && k.length > 0 && /^[A-Za-z_][A-Za-z0-9_]*$/.test(k);
}
function decode(payload, tag, depth) {
  if (tag === 1) return n4(safeS32(payload));
  if (tag === 2) return n4(safeD(payload));
  if (tag === 3) return 'bool:' + safeU8(payload);
  if (tag === 4) { const q = safeP(payload); const s = q ? readStd(q) : null; return s !== null ? JSON.stringify(s) : 'str?'; }
  if (tag === 5) {
    if (depth > 3) return '[..]';
    const h = safeP(payload); if (!h) return '[?]';
    const b = safeP(h), e = safeP(h.add(8)); if (!b || !e) return '[?]';
    const n = e.sub(b).toInt32() / 16; if (!(n >= 0 && n <= 64)) return '[n=' + n + ']';
    const out = [];
    for (let i = 0; i < n; i++) { const el = b.add(16 * i); out.push(decode(el, safeU8(el.add(8)), depth + 1)); }
    return '[' + out.join(',') + ']';
  }
  if (tag === 6) {
    if (depth > 3) return '{..}';
    const m = safeP(payload); if (!m) return '{?}';
    const first = safeP(m.add(0x10));
    if (!isNode(first)) return '{obj?}';
    const kv = objEntries(first, depth + 1, 80);
    if (kv.length === 1 && kv[0][0] === '_value') return kv[0][1];
    return '{' + kv.map(e => e[0] + ':' + e[1]).join(', ') + '}';
  }
  return 'tag' + tag;
}
function objEntries(first, depth, max) {
  const out = []; let nd = first; const seen = new Set();
  while (isNode(nd) && out.length < max && !seen.has(nd.toString())) {
    seen.add(nd.toString());
    out.push([readStd(nd.add(0x10)), decode(nd.add(0x28), safeU8(nd.add(0x30)), depth)]);
    nd = safeP(nd);
  }
  return out;
}

// ---- find pocketRadius nodes
section('1. pocketRadius nodes');
const prNodes = scanAll('18 ' + asciiPattern('pocketRadius') + ' 00', 200).map(a => a.sub(0x10)).filter(isNode);
log('pocketRadius nodes: ' + prNodes.length);
if (prNodes.length === 0) { log('nothing to do'); }
else {
  // ---- reverse "next" map inside the span holding these nodes (one C pass)
  // keep only nodes within 64 MB of the median one so the span stays small
  const sorted = prNodes.slice().sort((a, b) => a.compare(b));
  const med = sorted[Math.floor(sorted.length / 2)];
  const near = sorted.filter(p => p.compare(med.sub(0x4000000)) > 0 && p.compare(med.add(0x4000000)) < 0);
  log('nodes near median: ' + near.length);
  prNodes.length = 0; near.forEach(p => prNodes.push(p));
  let lo = prNodes[0], hi = prNodes[0];
  prNodes.forEach(p => { if (p.compare(lo) < 0) lo = p; if (p.compare(hi) > 0) hi = p; });
  lo = lo.sub(SPAN_MARGIN); hi = hi.add(SPAN_MARGIN);
  log('span ' + lo + '..' + hi);
  const cm = new CModule(`
#include <glib.h>
int scan_span(const guint64 *p, guint64 n, guint64 lo, guint64 hi, guint64 *out, int max_pairs) {
  int c = 0; guint64 i;
  for (i = 0; i < n; i += 2) {           /* 16-byte aligned slots only (node starts) */
    guint64 v = p[i];
    if (v < lo || v >= hi || (v & 15)) continue;
    if (c < max_pairs) { out[2 * c] = (guint64)(gsize)(p + i); out[2 * c + 1] = v; }
    c++;
  }
  return c;
}`);
  const scanSpan = new NativeFunction(cm.scan_span, 'int', ['pointer', 'uint64', 'uint64', 'uint64', 'pointer', 'int']);
  const MAXP = 600000;
  const out = Memory.alloc(16 * MAXP);
  const rev = new Map();
  let total = 0;
  RW.forEach(r => {
    const rEnd = r.base.add(r.size);
    let s = r.base.compare(lo) > 0 ? r.base : lo;
    let e = rEnd.compare(hi) < 0 ? rEnd : hi;
    if (s.compare(e) >= 0) return;
    s = s.add(15).and(ptr('0xfffffffffffffff0'));
    if (s.compare(e) >= 0) return;
    let c = 0;
    try { c = scanSpan(s, uint64(Math.floor(e.sub(s).toUInt32() / 8)), uint64(lo.toString()), uint64(hi.toString()), out, MAXP); } catch (err) { return; }
    total += c;
    for (let i = 0; i < Math.min(c, MAXP); i++) {
      const at = out.add(16 * i).readPointer(), v = out.add(16 * i + 8).readPointer().toString();
      if (!rev.has(v)) rev.set(v, []);
      rev.get(v).push(at);
    }
  });
  log('pointer pairs in span: ' + total);

  function headOf(nd) {
    let cur = nd;
    for (let step = 0; step < 300; step++) {
      const prevs = (rev.get(cur.toString()) || []).filter(isNode);
      if (prevs.length !== 1) return cur;
      cur = prevs[0];
    }
    return cur;
  }

  section('2. arena configs (one line each)');
  const heads = new Map();
  prNodes.forEach(p => { const h = headOf(p); if (!heads.has(h.toString())) heads.set(h.toString(), h); });
  const objs = [];
  heads.forEach(h => {
    const kv = objEntries(h, 1, 120);
    const o = {}; kv.forEach(([k, v]) => { if (o[k] === undefined) o[k] = v; });
    objs.push({ h, o, kv });
  });
  const fields = ['id', 'name', 'tableId', 'pocketRadius', 'pocketLogicalRadiusFactor', 'restitution', 'friction', 'ballInPocketSpeedFactor', 'puckInPocketSpeedFactor'];
  objs.forEach(x => log('  ' + fields.filter(f => x.o[f] !== undefined).map(f => f + '=' + x.o[f]).join(' | ')));

  section('3. full key list of Delhi Lounge');
  objs.filter(x => /Delhi Lounge"$/.test(String(x.o.name))).slice(0, 3).forEach(x => {
    log('\n-- @' + x.h + ' (' + x.kv.length + ' keys)');
    x.kv.forEach(([k, v]) => log('   ' + k + ' = ' + (v.length > 300 ? v.slice(0, 300) + '...' : v)));
  });
}
section('DONE');
