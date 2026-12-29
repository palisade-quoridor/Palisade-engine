// Local match between any two engines that speak the qcli serve protocol ("go ms p0 p1 w0 w1 stm hw vw" -> "bestmove ...").
// Random openings (2-4 plies), played in pairs with sides swapped. Engines are described in JSON: {"name","exe"?,"args":[..],"env"?:{..},"ms"?}
// Usage: node tools/engine-match.mjs <pairs> <ms> <parallel> '<A JSON>' '<B JSON>' [seed=1]
// Example: node tools/engine-match.mjs 20 1000 2 '{"name":"cnn","args":["mcts","10000000","32"],"env":{"CNN":"x.qcn","CNN_THREADS":"7"}}' '{"name":"ab","args":["serve","7","tuned"]}'
import { spawn } from 'node:child_process';
import readline from 'node:readline';
import path from 'node:path';
import * as R from './rules.js';
const [pairsA, msA, parA, aJ, bJ, seedA] = process.argv.slice(2);
const PAIRS = +pairsA, MS = +msA, PAR = +parA;
const A = JSON.parse(aJ), B = JSON.parse(bJ);
let seed = +(seedA || 1);
const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const QCLI = process.env.QCLI || path.resolve('engine/target/release/qcli');
function lineProc(spec) {
  const p = spawn(spec.exe || QCLI, spec.args, { stdio: ['pipe', 'pipe', 'inherit'], env: { ...process.env, PYTHONIOENCODING: 'utf-8', ...(spec.env || {}) } });
  const rl = readline.createInterface({ input: p.stdout }); const w = []; rl.on('line', l => { const f = w.shift(); if (f) f(l); });
  const ask = c => new Promise(r => { w.push(r); if (c != null) p.stdin.write(c + '\n'); });
  return { p, ask, ready: ask(null), close: () => p.stdin.write('quit\n') };
}
const mask = a => { let m = 0n; for (let i = 0; i < 64; i++) if (a[i]) m |= 1n << BigInt(i); return m; };
const posArgs = st => `${st.pawns[0]} ${st.pawns[1]} ${st.wallsLeft[0]} ${st.wallsLeft[1]} ${st.turn} ${mask(st.h)} ${mask(st.v)}`;
function opening() {
  let st = R.createInitial(10, 10); const mv = []; const n = 2 + Math.floor(rnd() * 3);
  for (let i = 0; i < n; i++) { const L = R.legalMoves(st); const pw = L.filter(m => m < 81), wl = L.filter(m => m >= 81); const m = rnd() < 0.3 ? wl[Math.floor(rnd() * wl.length)] : pw[Math.floor(rnd() * pw.length)]; mv.push(m); st = R.applyMove(st, m); }
  return mv;
}
const stats = { A: { nodes: 0, moves: 0 }, B: { nodes: 0, moves: 0 } };
async function game(ea, eb, open, aFirst) {
  let st = R.createInitial(10, 10); for (const m of open) st = R.applyMove(st, m);
  const aSide = aFirst ? 0 : 1; await ea.ask('new'); await eb.ask('new');
  for (let ply = open.length; ply < 300; ply++) {
    const w = R.winner(st); if (w >= 0) return w === aSide ? 1 : 0;
    const isA = st.turn === aSide, e = isA ? ea : eb, spec = isA ? A : B;
    const l = await e.ask(`go ${spec.ms || MS} ${posArgs(st)}`); const t = l.split(' ');
    const m = R.parseMove(t[1]);
    const s = stats[isA ? 'A' : 'B']; s.nodes += +t[7] || 0; s.moves++;
    if (m < 0 || !R.isLegal(st, m)) { console.error('illegal move', isA ? A.name : B.name, l); return isA ? 0 : 1; }
    st = R.applyMove(st, m);
  }
  return 0.5;
}
const jobs = []; for (let i = 0; i < PAIRS; i++) { const o = opening(); jobs.push([o, true], [o, false]); }
let next = 0, score = 0, done = 0, wins = 0, losses = 0;
const t0 = Date.now();
await Promise.all(Array.from({ length: PAR }, async () => {
  const ea = lineProc(A), eb = lineProc(B); await ea.ready; await eb.ready;
  while (next < jobs.length) {
    const [o, f] = jobs[next++]; const r = await game(ea, eb, o, f);
    score += r; done++; if (r === 1) wins++; else if (r === 0) losses++;
    if (done % 4 === 0) process.stderr.write(`${done}/${jobs.length}: ${A.name} ${wins}-${losses} ${B.name}\n`);
  }
  ea.close(); eb.close();
}));
const s = score / done, elo = s > 0 && s < 1 ? -400 * Math.log10(1 / s - 1) : (s >= 1 ? Infinity : -Infinity);
const res = { test: 'engine-match', A: A.name, B: B.name, ms: MS, games: done, A_wins: wins, B_wins: losses, score: +s.toFixed(3), elo_A_minus_B: Math.round(elo),
  A_nodes_per_move: Math.round(stats.A.nodes / Math.max(1, stats.A.moves)), B_nodes_per_move: Math.round(stats.B.nodes / Math.max(1, stats.B.moves)), seconds: Math.round((Date.now() - t0) / 1000) };
console.log(JSON.stringify(res));
process.exit(0);
