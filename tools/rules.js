// Quoridor rules in JavaScript, used by the user interface, the board-recognition consistency check
// and the Node tests. The search engine itself is Rust; this module is a second, independent
// implementation of the rules (also used for differential testing).
//
// Coordinates: x = column 0..8 (a..i, left to right), y = row 0..8 (1..9, bottom to top).
// Cell index: s = y*9 + x.  Player 0 starts on row 0 and heads for row 8; player 1 the other way round.
// Wall anchor: (x, y), x,y in 0..7, index a = y*8 + x.
//   H (horizontal) wall (x,y): blocks the way between rows y and y+1 in columns x and x+1.
//   V (vertical) wall (x,y): blocks the way between columns x and x+1 in rows y and y+1.
// Move code (shared with the engine): 0..80 = pawn move to that cell; 81+a = H wall; 145+a = V wall.

export const N = 9;
export const WALL_H_BASE = 81;
export const WALL_V_BASE = 145;
export const MOVE_COUNT = 209;

export const sq = (x, y) => y * 9 + x;
export const sqX = s => s % 9;
export const sqY = s => (s / 9) | 0;
export const FILES = 'abcdefghi';

export function createInitial(walls0 = 10, walls1 = walls0) {
  return { pawns: [sq(4, 0), sq(4, 8)], h: new Uint8Array(64), v: new Uint8Array(64), wallsLeft: [walls0, walls1], turn: 0 };
}

export function cloneState(st) {
  return { pawns: [st.pawns[0], st.pawns[1]], h: st.h.slice(), v: st.v.slice(), wallsLeft: [st.wallsLeft[0], st.wallsLeft[1]], turn: st.turn };
}

// Is the way out of cell (x,y) blocked in the given direction? dir: 0=up(+y), 1=down(-y), 2=left(-x), 3=right(+x)
export function blocked(st, x, y, dir) {
  switch (dir) {
    case 0: // y -> y+1 : H fal (x-1,y) vagy (x,y)
      if (y >= 8) return true;
      return (x > 0 && st.h[y * 8 + x - 1] === 1) || (x < 8 && st.h[y * 8 + x] === 1);
    case 1: // y -> y-1 : H fal (x-1,y-1) vagy (x,y-1)
      if (y <= 0) return true;
      return (x > 0 && st.h[(y - 1) * 8 + x - 1] === 1) || (x < 8 && st.h[(y - 1) * 8 + x] === 1);
    case 2: // x -> x-1 : V fal (x-1,y-1) vagy (x-1,y)
      if (x <= 0) return true;
      return (y > 0 && st.v[(y - 1) * 8 + x - 1] === 1) || (y < 8 && st.v[y * 8 + x - 1] === 1);
    case 3: // x -> x+1 : V fal (x,y-1) vagy (x,y)
      if (x >= 8) return true;
      return (y > 0 && st.v[(y - 1) * 8 + x] === 1) || (y < 8 && st.v[y * 8 + x] === 1);
  }
  return true;
}

const DX = [0, 0, -1, 1];
const DY = [1, -1, 0, 0];

// Legal pawn moves of the player (target cell indices), jumps included.
export function pawnMoves(st, player = st.turn) {
  const me = st.pawns[player], op = st.pawns[1 - player];
  const x = sqX(me), y = sqY(me);
  const res = [];
  for (let d = 0; d < 4; d++) {
    if (blocked(st, x, y, d)) continue;
    const nx = x + DX[d], ny = y + DY[d];
    const n = sq(nx, ny);
    if (n !== op) { res.push(n); continue; }
    // opponent next to us: straight jump if there is no wall or board edge behind it
    if (!blocked(st, nx, ny, d)) { res.push(sq(nx + DX[d], ny + DY[d])); continue; }
    // otherwise diagonal moves to the cells beside the opponent (unless a wall blocks them)
    const perp = d < 2 ? [2, 3] : [0, 1];
    for (const p of perp) {
      if (!blocked(st, nx, ny, p)) {
        const t = sq(nx + DX[p], ny + DY[p]);
        if (t !== me && !res.includes(t)) res.push(t);
      }
    }
  }
  return res;
}

// BFS distance to the goal row (pawns ignored). Unreachable: -1.
export function distanceToGoal(st, player) {
  const goalY = player === 0 ? 8 : 0;
  const start = st.pawns[player];
  if (sqY(start) === goalY) return 0;
  const dist = new Int8Array(81).fill(-1);
  const q = new Uint8Array(81);
  let qh = 0, qt = 0;
  dist[start] = 0; q[qt++] = start;
  while (qh < qt) {
    const s = q[qh++], x = sqX(s), y = sqY(s);
    for (let d = 0; d < 4; d++) {
      if (blocked(st, x, y, d)) continue;
      const n = sq(x + DX[d], y + DY[d]);
      if (dist[n] >= 0) continue;
      dist[n] = dist[s] + 1;
      if (sqY(n) === goalY) return dist[n];
      q[qt++] = n;
    }
  }
  return -1;
}

// Distance map back from the goal row (steps left from every cell, -1 = unreachable).
export function distanceMap(st, player) {
  const goalY = player === 0 ? 8 : 0;
  const dist = new Int8Array(81).fill(-1);
  const q = new Uint8Array(81);
  let qh = 0, qt = 0;
  for (let x = 0; x < 9; x++) { const s = sq(x, goalY); dist[s] = 0; q[qt++] = s; }
  while (qh < qt) {
    const s = q[qh++], x = sqX(s), y = sqY(s);
    for (let d = 0; d < 4; d++) {
      if (blocked(st, x, y, d)) continue;
      const n = sq(x + DX[d], y + DY[d]);
      if (dist[n] >= 0) continue;
      dist[n] = dist[s] + 1;
      q[qt++] = n;
    }
  }
  return dist;
}

// Geometric wall collision (overlap / crossing), without the path check.
export function wallConflicts(st, o, x, y) {
  if (x < 0 || x > 7 || y < 0 || y > 7) return true;
  const a = y * 8 + x;
  if (st.h[a] || st.v[a]) return true; // same anchor: overlap or crossing
  if (o === 'h') {
    if (x > 0 && st.h[a - 1]) return true;
    if (x < 7 && st.h[a + 1]) return true;
  } else {
    if (y > 0 && st.v[a - 8]) return true;
    if (y < 7 && st.v[a + 8]) return true;
  }
  return false;
}

export function canPlaceWall(st, o, x, y, player = st.turn) {
  if (st.wallsLeft[player] <= 0) return false;
  if (wallConflicts(st, o, x, y)) return false;
  const arr = o === 'h' ? st.h : st.v;
  const a = y * 8 + x;
  arr[a] = 1;
  const ok = distanceToGoal(st, 0) >= 0 && distanceToGoal(st, 1) >= 0;
  arr[a] = 0;
  return ok;
}

export function winner(st) {
  if (sqY(st.pawns[0]) === 8) return 0;
  if (sqY(st.pawns[1]) === 0) return 1;
  return -1;
}

export function legalMoves(st) {
  if (winner(st) >= 0) return [];
  const res = pawnMoves(st, st.turn).map(s => s);
  if (st.wallsLeft[st.turn] > 0) {
    for (let a = 0; a < 64; a++) {
      const x = a % 8, y = (a / 8) | 0;
      if (canPlaceWall(st, 'h', x, y)) res.push(WALL_H_BASE + a);
      if (canPlaceWall(st, 'v', x, y)) res.push(WALL_V_BASE + a);
    }
  }
  return res;
}

export function isLegal(st, m) {
  if (winner(st) >= 0) return false;
  if (m < 81) return pawnMoves(st, st.turn).includes(m);
  if (m < WALL_V_BASE) { const a = m - WALL_H_BASE; return canPlaceWall(st, 'h', a % 8, (a / 8) | 0); }
  if (m < MOVE_COUNT) { const a = m - WALL_V_BASE; return canPlaceWall(st, 'v', a % 8, (a / 8) | 0); }
  return false;
}

// Applies a move (returns a new state, the input is unchanged). Does not check legality.
export function applyMove(st, m) {
  const n = cloneState(st);
  if (m < 81) n.pawns[st.turn] = m;
  else if (m < WALL_V_BASE) { n.h[m - WALL_H_BASE] = 1; n.wallsLeft[st.turn]--; }
  else { n.v[m - WALL_V_BASE] = 1; n.wallsLeft[st.turn]--; }
  n.turn = 1 - st.turn;
  return n;
}

// Notation: pawn move "e2", wall "e7h" / "e7v" (named after the bottom-left cell of its anchor).
export function squareName(s) { return FILES[sqX(s)] + (sqY(s) + 1); }
export function moveToString(m) {
  if (m < 81) return squareName(m);
  if (m < WALL_V_BASE) { const a = m - WALL_H_BASE; return FILES[a % 8] + (((a / 8) | 0) + 1) + 'h'; }
  const a = m - WALL_V_BASE; return FILES[a % 8] + (((a / 8) | 0) + 1) + 'v';
}
export function parseMove(str) {
  const t = String(str).trim().toLowerCase();
  const mm = /^([a-i])([1-9])([hv])?$/.exec(t);
  if (!mm) return -1;
  const x = FILES.indexOf(mm[1]), y = +mm[2] - 1;
  if (!mm[3]) return sq(x, y);
  if (x > 7 || y > 7) return -1;
  return (mm[3] === 'h' ? WALL_H_BASE : WALL_V_BASE) + y * 8 + x;
}

export function wallCount(st) {
  let n = 0; for (let a = 0; a < 64; a++) n += st.h[a] + st.v[a]; return n;
}

// Text code of a position for saving/loading: QPOS1;e1;e9;10;10;0;h=e7,c3;v=d4
export function encodePosition(st) {
  const hs = [], vs = [];
  for (let a = 0; a < 64; a++) {
    const name = FILES[a % 8] + (((a / 8) | 0) + 1);
    if (st.h[a]) hs.push(name);
    if (st.v[a]) vs.push(name);
  }
  return ['QPOS1', squareName(st.pawns[0]), squareName(st.pawns[1]), st.wallsLeft[0], st.wallsLeft[1], st.turn, 'h=' + hs.join(','), 'v=' + vs.join(',')].join(';');
}
export function decodePosition(code) {
  const parts = String(code).trim().split(';');
  if (parts[0] !== 'QPOS1' || parts.length < 8) throw new Error('Érvénytelen állás-kód');
  const st = createInitial(0, 0);
  const p0 = parseMove(parts[1]), p1 = parseMove(parts[2]);
  if (p0 < 0 || p0 > 80 || p1 < 0 || p1 > 80 || p0 === p1) throw new Error('Érvénytelen bábupozíció');
  st.pawns = [p0, p1];
  st.wallsLeft = [Math.max(0, Math.min(20, +parts[3] | 0)), Math.max(0, Math.min(20, +parts[4] | 0))];
  st.turn = (+parts[5]) === 1 ? 1 : 0;
  for (const [key, arr] of [['h=', st.h], ['v=', st.v]]) {
    const p = parts.find(x => x.startsWith(key));
    if (!p) continue;
    for (const w of p.slice(2).split(',').filter(Boolean)) {
      const m = /^([a-h])([1-8])$/.exec(w.trim().toLowerCase());
      if (!m) throw new Error('Érvénytelen fal: ' + w);
      arr[(+m[2] - 1) * 8 + FILES.indexOf(m[1])] = 1;
    }
  }
  return st;
}

// Consistency of a position: no overlapping/crossing walls, both players have a path.
export function validateState(st) {
  const errs = [];
  if (st.pawns[0] === st.pawns[1]) errs.push('A két bábu ugyanazon a mezőn áll');
  for (let a = 0; a < 64; a++) {
    const x = a % 8, y = (a / 8) | 0;
    if (st.h[a] && st.v[a]) errs.push('Keresztező falak: ' + FILES[x] + (y + 1));
    if (st.h[a] && x < 7 && st.h[a + 1]) errs.push('Átfedő vízszintes falak: ' + FILES[x] + (y + 1));
    if (st.v[a] && y < 7 && st.v[a + 8]) errs.push('Átfedő függőleges falak: ' + FILES[x] + (y + 1));
  }
  if (distanceToGoal(st, 0) < 0) errs.push('A 0. játékos el van zárva');
  if (distanceToGoal(st, 1) < 0) errs.push('Az 1. játékos el van zárva');
  return errs;
}

export function statesEqual(a, b, { ignoreTurn = false, ignoreWallsLeft = false } = {}) {
  if (a.pawns[0] !== b.pawns[0] || a.pawns[1] !== b.pawns[1]) return false;
  for (let i = 0; i < 64; i++) if (a.h[i] !== b.h[i] || a.v[i] !== b.v[i]) return false;
  if (!ignoreWallsLeft && (a.wallsLeft[0] !== b.wallsLeft[0] || a.wallsLeft[1] !== b.wallsLeft[1])) return false;
  if (!ignoreTurn && a.turn !== b.turn) return false;
  return true;
}
