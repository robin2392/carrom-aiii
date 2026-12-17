'use strict';
// Frida agent loaded into the game by carrom_rl/memory_bridge.py. READ-ONLY: it never writes game memory.
//
// Layout (found 2026-12-15, see PROJECT_GUIDE.md):
//   TableLogic +0x130 tableFriction, +0x1b0 cushion restitution, +0x1b8 / +0x1c0 pocket speed gates
//              +0x168 std::set of strikers (end node at +0x170, size at +0x178)
//              +0x180 std::set of pucks    (end node at +0x188, size at +0x190)
//   set node:  +0x00 left, +0x08 right, +0x10 parent, disc object stored inline at node +0x30
//   disc:      +0x10/+0x18 pos, +0x20 radius, +0x50/+0x58 vel, +0x60/+0x68 rolling spin, +0x70 z-spin,
//              +0x78 mass, +0x80 friction, +0x90 restitution, +0x98 in-pocket speed factor

const SKIP_BIG = 1024 * 1024 * 1024;
let TL = null;

function hex2(b) { return ('0' + b.toString(16)).slice(-2); }
function dblPattern(v) { const m = Memory.alloc(8); m.writeDouble(v); return Array.from(new Uint8Array(m.readByteArray(8))).map(hex2).join(' '); }
function rd(p) { try { return p.readDouble(); } catch (e) { return NaN; } }
function rp(p) { try { return p.readPointer(); } catch (e) { return null; } }
function badFile(r) {
  if (!r.file || !r.file.path) return false;
  const p = r.file.path;
  if (p.indexOf('dalvik') >= 0 || p.indexOf('jit-cache') >= 0) return true;
  return p.startsWith('/dev/') && p.indexOf('ashmem') < 0;
}

function plausibleTL(tl) {
  const f = rd(tl.add(0x130)), e = rd(tl.add(0x1b0));
  if (!(f > 0 && f < 5 && e > 0 && e < 3)) return false;
  const ns = rp(tl.add(0x178)), np = rp(tl.add(0x190));
  if (ns === null || np === null) return false;
  const s = ns.toInt32(), n = np.toInt32();
  return s >= 1 && s <= 4 && n >= 0 && n <= 40;
}

// climb a set node to the end-node (the end-node's left child is the root; it has no real parent)
function endNodeOf(node) {
  for (let i = 0; i < 64; i++) {
    const par = rp(node.add(0x10));
    if (par === null || par.isNull()) return null;
    const pl = rp(par), pr = rp(par.add(8));
    const isChild = (pl && pl.equals(node)) || (pr && pr.equals(node));
    if (!isChild) return null;
    const gp = rp(par.add(0x10));
    const gpl = gp ? rp(gp) : null, gpr = gp ? rp(gp.add(8)) : null;
    const parIsChild = gp && !gp.isNull() && ((gpl && gpl.equals(par)) || (gpr && gpr.equals(par)));
    if (!parIsChild) return (pl && pl.equals(node)) ? par : null;
    node = par;
  }
  return null;
}

function findTL() {
  const ranges = Process.enumerateRanges({ protection: 'rw-', coalesce: false }).filter(r => r.size <= SKIP_BIG && !badFile(r));
  const pat = dblPattern(2.55);   // striker radius
  const cands = [];
  for (const r of ranges) {
    let hits = [];
    try { hits = Memory.scanSync(r.base, r.size, pat); } catch (e) { continue; }
    for (const h of hits) {
      const disc = h.address.sub(0x20);
      if (!disc.and(7).isNull()) continue;
      if (Math.abs(rd(disc.add(0x78)) - 8.2) > 1e-6) continue;
      const end = endNodeOf(disc.sub(0x30));
      if (end === null) continue;
      for (const off of [0x170, 0x188]) {
        const tl = end.sub(off);
        if (plausibleTL(tl) && !cands.some(c => c.equals(tl))) cands.push(tl);
      }
    }
  }
  return cands;
}

function setNodes(tl, beginOff) {
  const out = [];
  const end = tl.add(beginOff + 8);
  let node = rp(tl.add(beginOff));
  for (let i = 0; node !== null && !node.equals(end) && i < 64; i++) {
    out.push(node);
    const right = rp(node.add(8));
    if (right !== null && !right.isNull()) {
      node = right;
      for (let k = 0; k < 64; k++) { const l = rp(node); if (l === null || l.isNull()) break; node = l; }
    } else {
      let x = node;
      for (let k = 0; k < 64; k++) {
        const par = rp(x.add(0x10));
        if (par === null) { node = null; break; }
        const pl = rp(par);
        if (pl && pl.equals(x)) { node = par; break; }
        x = par;
      }
    }
  }
  return out;
}

function readDisc(d) {
  return {
    id: d.toString(),
    x: rd(d.add(0x10)), y: rd(d.add(0x18)), r: rd(d.add(0x20)),
    vx: rd(d.add(0x50)), vy: rd(d.add(0x58)),
    wx: rd(d.add(0x60)), wy: rd(d.add(0x68)), wz: rd(d.add(0x70)),
    m: rd(d.add(0x78)), pocketSpeed: rd(d.add(0x98)),
  };
}

// The game keeps finished matches' TableLogic alive, so several candidates can exist.
// Prefer the live one: a striker resting on a baseline (a turn is waiting) or anything moving.
function liveScore(tl) {
  let sc = 0;
  try {
    const discs = setNodes(tl, 0x168).map(n => readDisc(n.add(0x30)))
      .concat(setNodes(tl, 0x180).map(n => readDisc(n.add(0x30))));
    for (const d of discs) {
      if (Math.abs(d.vx) + Math.abs(d.vy) > 1e-6) sc = Math.max(sc, 1);
    }
    for (const d of setNodes(tl, 0x168).map(n => readDisc(n.add(0x30)))) {
      if (Math.abs(Math.abs(d.y) - 25.35) < 0.05) sc = Math.max(sc, 2);
    }
  } catch (e) { return -1; }
  return sc;
}

function bestTL(c) {
  let best = null, bs = -2;
  for (const tl of c) { const s = liveScore(tl); if (s > bs) { bs = s; best = tl; } }
  return best;
}

function ensureTL() {
  if (TL !== null && plausibleTL(TL)) return TL;
  TL = null;
  const c = findTL();
  if (c.length) TL = bestTL(c);
  return TL;
}

function readTL(tl) {
  const strikers = setNodes(tl, 0x168).map(n => readDisc(n.add(0x30)));
  const pucks = setNodes(tl, 0x180).map(n => readDisc(n.add(0x30)));
  return {
    ok: true, tl: tl.toString(), t: Date.now(),
    tableFriction: rd(tl.add(0x130)), cushion: rd(tl.add(0x1b0)),
    puckGate: rd(tl.add(0x1b8)), strikerGate: rd(tl.add(0x1c0)),
    strikers, pucks,
  };
}

function state() {
  const tl = ensureTL();
  if (tl === null) return { ok: false, error: 'TableLogic not found (is a match running?)' };
  return readTL(tl);
}

function candidates() {
  return findTL().map(tl => {
    const st = readTL(tl);
    st.score = liveScore(tl);
    return st;
  });
}

function useTL(addr) {
  const p = ptr(addr);
  if (!plausibleTL(p)) return false;
  TL = p;
  return true;
}

// ---------------------------------------------------------------- high-rate capture of one shot
let cap = null;
function moving(s) {
  return s.strikers.concat(s.pucks).some(d => d.vx !== 0 || d.vy !== 0);
}
function startCapture(maxMs) {
  stopCapture();
  const t0 = Date.now();
  cap = { t0, frames: [], launch: null, started: false, lastMove: 0, done: false, timer: null, lastKey: '' };
  cap.timer = setInterval(() => {
    try {
      const s = state();
      const now = Date.now();
      if (!s.ok) return;
      const mv = moving(s);
      if (mv) { cap.started = true; cap.lastMove = now; }
      if (cap.started && cap.launch === null) {
        const st = s.strikers.find(d => d.vx !== 0 || d.vy !== 0);
        if (st) cap.launch = { t: now - t0, x: st.x, y: st.y, vx: st.vx, vy: st.vy, wx: st.wx, wy: st.wy };
      }
      const key = s.strikers.concat(s.pucks).map(d => d.x.toFixed(4) + ',' + d.y.toFixed(4)).join(';');
      if (cap.started && key !== cap.lastKey) {
        cap.lastKey = key;
        cap.frames.push({ t: now - t0, s: s.strikers.map(d => [d.id, d.x, d.y, d.vx, d.vy]),
                          p: s.pucks.map(d => [d.id, d.x, d.y, d.vx, d.vy]) });
      }
      if ((cap.started && !mv && now - cap.lastMove > 400) || now - t0 > maxMs) {
        cap.done = true;
        clearInterval(cap.timer);
        cap.timer = null;
      }
    } catch (e) { }
  }, 2);
  return true;
}
function stopCapture() {
  if (cap !== null && cap.timer !== null) { clearInterval(cap.timer); cap.timer = null; }
}
function getCapture() {
  if (cap === null) return null;
  return { done: cap.done, started: cap.started, launch: cap.launch, frames: cap.frames };
}

// ---------------------------------------------------------------- investigation helpers
function rawQwords(p, n) {
  const out = [];
  for (let o = 0; o < n; o += 8) {
    let q = '??', d = NaN, lo = 0, hi = 0;
    try { q = p.add(o).readU64().toString(16); d = p.add(o).readDouble(); lo = p.add(o).readS32(); hi = p.add(o + 4).readS32(); } catch (e) { }
    out.push({ o, q, d, lo, hi });
  }
  return out;
}
function dump() {
  const tl = ensureTL();
  if (tl === null) return { ok: false };
  return {
    ok: true,
    tl: rawQwords(tl, 0x300),
    strikers: setNodes(tl, 0x168).map(n => ({ id: n.add(0x30).toString(), raw: rawQwords(n, 0x30 + 0x100) })),
    pucks: setNodes(tl, 0x180).map(n => ({ id: n.add(0x30).toString(), raw: rawQwords(n, 0x30 + 0x100) })),
  };
}

rpc.exports = {
  init() { TL = null; const c = findTL(); TL = c.length ? bestTL(c) : null; return { found: c.length, tl: TL ? TL.toString() : null }; },
  state() { return state(); },
  candidates() { return candidates(); },
  useTl(addr) { return useTL(addr); },
  startCapture(maxMs) { return startCapture(maxMs || 6000); },
  getCapture() { return getCapture(); },
  stopCapture() { stopCapture(); return true; },
  dump() { return dump(); },
};
