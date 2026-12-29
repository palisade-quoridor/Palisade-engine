//! Native command-line tool for benchmarks, tournaments and parameter tuning (NOT shipped in the extension).
//!   qcli bench <ms>                       speed: depth / nodes / nps on a fixed position set
//!   qcli baseline <random|greedy|search2> <games> <ms> [threads]
//!   qcli match <presetA> <presetB> <games> <ms> [threads]   presets: v0, tuned, nolmr, nofilter, or k=v,... overrides
//!   qcli spsa <iters> <nodes> [threads]
//!   qcli perft <depth>

use qengine::board::*;
use qengine::eval::{Params, NPARAMS, PARAM_NAMES};
use qengine::search::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
}

trait Bot { fn choose(&mut self, b: &mut Board) -> u8; fn name(&self) -> String; }

struct RandomBot(Rng);
impl Bot for RandomBot {
    fn choose(&mut self, b: &mut Board) -> u8 { let mut v = Vec::new(); b.legal_moves(&mut v); v[self.0.below(v.len())] }
    fn name(&self) -> String { "random".into() }
}

/// Always walks along a shortest path (random tie-break), never places walls.
struct GreedyBot(Rng);
impl Bot for GreedyBot {
    fn choose(&mut self, b: &mut Board) -> u8 {
        let p = b.stm as usize;
        let mut pm = [0u8; 8];
        let n = b.pawn_moves(p, &mut pm);
        let mut best = Vec::new();
        let mut bd = i32::MAX;
        for &t in &pm[..n] {
            let u = b.make(t);
            let d = b.dist(p);
            b.unmake(u);
            if d < bd { bd = d; best.clear(); best.push(t); } else if d == bd { best.push(t); }
        }
        best[self.0.below(best.len())]
    }
    fn name(&self) -> String { "greedy".into() }
}

/// Plain 2-ply minimax over ALL legal moves, evaluation = opponent distance - own distance.
struct Search2Bot(Rng);
impl Search2Bot {
    fn ev(b: &Board, me: usize) -> i32 {
        if b.on_goal(me) { return 10000; }
        if b.on_goal(me ^ 1) { return -10000; }
        b.dist(me ^ 1) - b.dist(me)
    }
}
impl Bot for Search2Bot {
    fn choose(&mut self, b: &mut Board) -> u8 {
        let me = b.stm as usize;
        let mut v = Vec::new();
        b.legal_moves(&mut v);
        let mut best = Vec::new();
        let mut bv = i32::MIN;
        for &m in &v {
            let u = b.make(m);
            let val = if b.on_goal(me) { 10000 } else {
                let mut w = Vec::new();
                b.legal_moves(&mut w);
                let mut worst = i32::MAX;
                for &r in &w { let u2 = b.make(r); let e = Self::ev(b, me); b.unmake(u2); if e < worst { worst = e; } }
                worst
            };
            b.unmake(u);
            if val > bv { bv = val; best.clear(); best.push(m); } else if val == bv { best.push(m); }
        }
        best[self.0.below(best.len())]
    }
    fn name(&self) -> String { "search2".into() }
}

struct EngineBot { s: Searcher, ms: f64, nodes: u64, label: String, threads: usize }
impl EngineBot {
    fn new(params: Params, ms: f64, nodes: u64, label: &str, lmr: bool, filter: bool) -> EngineBot {
        let mut s = Searcher::new(18);
        let mut params = params;
        if params.jump >= 15000 { params.jump -= 20000; s.lmr_mode = 1; }
        if params.jump >= 5000 { params.jump -= 10000; s.threat_ext = false; }
        s.params = params;
        s.lmr = lmr;
        s.filter_walls = filter;
        s.max_nodes = nodes;
        EngineBot { s, ms, nodes, label: label.into(), threads: 1 }
    }
}
impl Bot for EngineBot {
    fn choose(&mut self, b: &mut Board) -> u8 {
        self.s.board = b.clone();
        let t = if self.nodes > 0 { 1e9 } else { self.ms };
        if self.threads > 1 { self.s.think_smp(self.threads, 60, t).mv } else { self.s.think(60, t, 1).mv }
    }
    fn name(&self) -> String { self.label.clone() }
}

/// Returns 0 if player 0 (first mover) wins, 1 if player 1 wins, 2 draw (ply cap).
fn play(bots: [&mut dyn Bot; 2], opening: &[u8], cap: usize) -> (u8, usize) {
    let mut b = Board::new(10, 10);
    for &m in opening { if b.is_legal(m) { b.make(m); } }
    let mut ply = opening.len();
    let [b0, b1] = bots;
    let mut bs: [&mut dyn Bot; 2] = [b0, b1];
    while ply < cap {
        if b.winner() >= 0 { return (b.winner() as u8, ply); }
        let p = b.stm as usize;
        let m = bs[p].choose(&mut b);
        if !b.is_legal(m) { eprintln!("ILLEGAL move {} by {}", move_to_string(m), bs[p].name()); return (1 - p as u8, ply); }
        b.make(m);
        ply += 1;
    }
    if b.winner() >= 0 { (b.winner() as u8, ply) } else { (2, ply) }
}

/// Random but sane opening: 2..4 plies of pawn moves / occasional walls near the centre.
fn random_opening(rng: &mut Rng) -> Vec<u8> {
    let mut b = Board::new(10, 10);
    let n = 2 + rng.below(3);
    let mut out = Vec::new();
    for _ in 0..n {
        let mut v = Vec::new();
        b.legal_moves(&mut v);
        let pawns: Vec<u8> = v.iter().cloned().filter(|&m| m < 81).collect();
        let walls: Vec<u8> = v.iter().cloned().filter(|&m| m >= 81).collect();
        let m = if rng.f() < 0.3 && !walls.is_empty() { walls[rng.below(walls.len())] } else { pawns[rng.below(pawns.len())] };
        b.make(m);
        out.push(m);
    }
    out
}

static NOEXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn preset(name: &str) -> (Params, bool, bool) {
    let mut p = Params::tuned();
    let (mut lmr, mut filter) = (true, true);
    for part in name.split('+') {
        match part {
            "v0" => p = Params::v0(),
            "tuned" => p = Params::tuned(),
            "nolmr" => lmr = false,
            "lmr2" => { p.set(7, p.get(7) + 20000); } // marker: aggressive LMR, decoded in EngineBot::new
            "nofilter" => filter = false,
            "nn" => p.nn = 1, // neural correction (shipped network, or the QNN env var)
            "nn2" => p.nn = 2, // slot-2 network (QNN2 env var)
            "nonn" => p.nn = 0,
            "ec" => p.sflags |= 1,
            "rfp" => p.sflags |= 2,
            "nmp" => p.sflags |= 4,
            "lmp" => p.sflags |= 8,
            "loglmr" => p.sflags |= 16,
            "full1" => p.sflags |= 32,
            "fulld" => p.sflags |= 64,
            "nosf" => p.sflags = 0,
            "noext" => { p.set(7, p.get(7) + 10000); } // marker, decoded in EngineBot::new
            kv if kv.contains('=') => {
                for item in kv.split(',') {
                    let mut it = item.split('=');
                    let (k, v) = (it.next().unwrap(), it.next().unwrap().parse::<i32>().unwrap());
                    if let Some(i) = PARAM_NAMES.iter().position(|n| *n == k) { p.set(i, v); }
                }
            }
            _ => {}
        }
    }
    (p, lmr, filter)
}

static SMP_OLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SMP_NOVOTE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Search threads from a preset token "tN" (Lazy SMP), default 1.
fn smp_threads(name: &str) -> usize {
    if name.contains("smpold") { SMP_OLD.store(true, Ordering::Relaxed); }
    if name.contains("novote") { SMP_NOVOTE.store(true, Ordering::Relaxed); }
    name.split('+').find_map(|p| p.strip_prefix('t').and_then(|n| n.parse().ok())).unwrap_or(1) }
fn smp_bot(p: Params, ms: f64, label: &str, lmr: bool, filter: bool, threads: usize) -> EngineBot {
    let mut e = EngineBot::new(p, ms, 0, label, lmr, filter);
    if threads > 1 { let (pr, lm, lmode, te) = (e.s.params, e.s.lmr, e.s.lmr_mode, e.s.threat_ext); e.s = Searcher::new(22); e.s.params = pr; e.s.lmr = lm; e.s.lmr_mode = lmode; e.s.threat_ext = te; e.s.filter_walls = filter; e.threads = threads; }
    e.s.smp_skip = !SMP_OLD.load(Ordering::Relaxed);
    e.s.smp_vote = !SMP_NOVOTE.load(Ordering::Relaxed);
    e
}

/// GPU evaluator in a child process (tools/nn/eval_server.py, Claustrophobia network), binary pipe protocol.
struct ExtEval { child: std::process::Child }
impl ExtEval {
    fn spawn() -> ExtEval {
        let child = std::process::Command::new("py").args(["-3.12", "tools/nn/eval_server.py"])
            .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn().expect("eval_server");
        ExtEval { child }
    }
}
impl qengine::mcts::Evaluator for ExtEval {
    fn eval(&mut self, boards: &[Board]) -> Vec<([f32; 209], f32)> {
        use std::io::{Read, Write};
        let mut req = (boards.len() as u32).to_le_bytes().to_vec();
        for b in boards {
            req.extend_from_slice(&[b.pawn[0], b.pawn[1], b.walls_left[0], b.walls_left[1], b.stm, 0, 0, 0]);
            req.extend_from_slice(&b.hw.to_le_bytes()); req.extend_from_slice(&b.vw.to_le_bytes());
        }
        let si = self.child.stdin.as_mut().unwrap(); si.write_all(&req).unwrap(); si.flush().unwrap();
        let mut buf = vec![0u8; boards.len() * 210 * 4];
        self.child.stdout.as_mut().unwrap().read_exact(&mut buf).unwrap();
        let f: Vec<f32> = buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        (0..boards.len()).map(|i| { let mut p = [0f32; 209]; p.copy_from_slice(&f[i * 210..i * 210 + 209]); (p, f[i * 210 + 209]) }).collect()
    }
}

fn threads_arg(a: &[String], i: usize) -> usize { a.get(i).and_then(|s| s.parse().ok()).unwrap_or(14) }

fn bench(ms: f64, params: Params) {
    let positions = [
        ("start", Board::new(10, 10)),
        ("open-1", Board::from_parts(4 * 9 + 4 - 18, 4 * 9 + 4 + 18, 9, 9, 0, 1 << (3 * 8 + 3), 1 << (4 * 8 + 5))),
        ("mid-walls", { let mut b = Board::new(10, 10); for m in ["e2", "e8", "e3", "e7", "d7h", "c3h", "e4", "f6v"] { b.make(parse_move(m).unwrap()); } b }),
        ("late", { let mut b = Board::new(10, 10); for m in ["e2", "e8", "e3", "e7", "e4", "e6", "d6h", "d4h", "f4v", "c5v", "e5", "b6h", "g3h", "a3h"] { if let Some(x) = parse_move(m) { if b.is_legal(x) { b.make(x); } } } b }),
    ];
    let mut s = Searcher::new(20);
    s.params = params;
    println!("{{\"bench_ms\": {}, \"positions\": [", ms);
    for (i, (name, b)) in positions.iter().enumerate() {
        s.clear_tt();
        s.board = b.clone();
        let t0 = now();
        let l = s.think(60, ms, 1);
        let el = now() - t0;
        println!("  {{\"name\": \"{}\", \"depth\": {}, \"seldepth\": {}, \"nodes\": {}, \"nps\": {:.0}, \"best\": \"{}\", \"score\": {}, \"ms\": {:.0}}}{}",
            name, s.completed_depth, s.seldepth, s.nodes, s.nodes as f64 / (el / 1000.0), move_to_string(l.mv), l.score, el, if i + 1 < positions.len() { "," } else { "" });
    }
    println!("]}}");
}

fn run_pairs<F>(games: usize, threads: usize, seed: u64, mk: F) -> (usize, usize, usize, f64)
where F: Fn(usize) -> (Box<dyn Bot>, Box<dyn Bot>) + Sync {
    // returns (wins of A, losses of A, draws, avg plies); even game index: A plays first, odd: B plays first, same opening
    let next = AtomicUsize::new(0);
    let res = Mutex::new((0usize, 0usize, 0usize, 0usize));
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let g = next.fetch_add(1, Ordering::SeqCst);
                if g >= games { break; }
                let mut rng = Rng(seed ^ ((g / 2) as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
                let opening = random_opening(&mut rng);
                let (mut a, mut bb) = mk(g);
                let a_first = g % 2 == 0;
                let (w, plies) = if a_first { play([a.as_mut(), bb.as_mut()], &opening, 300) } else { play([bb.as_mut(), a.as_mut()], &opening, 300) };
                let mut r = res.lock().unwrap();
                r.3 += plies;
                match (w, a_first) { (2, _) => r.2 += 1, (0, true) | (1, false) => r.0 += 1, _ => r.1 += 1 }
            });
        }
    });
    let r = res.into_inner().unwrap();
    (r.0, r.1, r.2, r.3 as f64 / games as f64)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if let Ok(f) = std::env::var("QNN") {
        let ok = std::fs::read(&f).map(|d| qengine::nnue::install(&d)).unwrap_or(false);
        if !ok { eprintln!("QNN: cannot load: {}", f); std::process::exit(2); }
    }
    if let Ok(f) = std::env::var("QNN2") {
        let ok = std::fs::read(&f).map(|d| qengine::nnue::install2(&d)).unwrap_or(false);
        if !ok { eprintln!("QNN2: cannot load: {}", f); std::process::exit(2); }
    }
    match a.get(1).map(|s| s.as_str()) {
        Some("showgame") => {
            // qcli showgame <greedy|search2> <seed> <ms> <engineFirst 0/1>
            let kind = a[2].clone();
            let seed: u64 = a[3].parse().unwrap();
            let ms: f64 = a[4].parse().unwrap();
            let eng_first = a[5] == "1";
            let mut rng = Rng(seed);
            let opening = random_opening(&mut rng);
            let mut eng = EngineBot::new(Params::tuned(), ms, 0, "engine", true, true);
            let mut opp: Box<dyn Bot> = match kind.as_str() { "greedy" => Box::new(GreedyBot(Rng(seed + 5))), _ => Box::new(Search2Bot(Rng(seed + 5))) };
            let mut b = Board::new(10, 10);
            for &m in &opening { b.make(m); println!("opening {}", move_to_string(m)); }
            let eng_side = if eng_first { 0 } else { 1 };
            for _ in 0..200 {
                if b.winner() >= 0 { println!("WINNER player {} ({})", b.winner(), if b.winner() == eng_side { "engine" } else { "opponent" }); break; }
                let p = b.stm as usize;
                let m = if p == eng_side as usize { let m = eng.choose(&mut b); let l = &eng.s.lines[0]; print!("E d{} sc{:>6} pv[{}] ", eng.s.completed_depth, l.score, l.pv.iter().map(|&x| move_to_string(x)).collect::<Vec<_>>().join(" ")); m } else { print!("O "); opp.choose(&mut b) };
                b.make(m);
                println!("{:>4}  dist0={} dist1={} walls={:?}", move_to_string(m), b.dist(0), b.dist(1), b.walls_left);
            }
        }
        Some("serve") => {
            // qcli serve <threads> [preset]  – stdin: "go <ms> <p0> <p1> <w0> <w1> <stm> <hw> <vw>" (squares 0..80, wall bitboards u64)
            //                                  stdout: "bestmove <move> score <s> depth <d> nodes <n> ms <t>"; "new" clears the table
            use std::io::BufRead;
            let threads: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
            let (p, lmr, filter) = preset(a.get(3).map(|s| s.as_str()).unwrap_or("tuned"));
            let mut bot = smp_bot(p, 1000.0, "serve", lmr, filter, threads.max(2));
            bot.threads = threads.max(1);
            println!("ready threads {}", threads);
            for line in std::io::stdin().lock().lines() {
                let line = match line { Ok(l) => l, Err(_) => break };
                let t: Vec<&str> = line.split_whitespace().collect();
                match t.first().copied() {
                    Some("new") => { bot.s.clear_tt(); println!("ok"); }
                    Some("go") if t.len() == 9 => {
                        let n = |i: usize| t[i].parse::<u64>().unwrap_or(0);
                        bot.s.board = Board::from_parts(n(2) as u8, n(3) as u8, n(4) as u8, n(5) as u8, n(6) as u8, n(7), n(8));
                        let ms: f64 = t[1].parse().unwrap_or(1000.0);
                        let t0 = now();
                        let l = if bot.threads > 1 { bot.s.think_smp(bot.threads, 60, ms) } else { let l = bot.s.think(60, ms, 1); bot.s.smp_nodes = bot.s.nodes; l };
                        println!("bestmove {} score {} depth {} nodes {} ms {:.0}", move_to_string(l.mv), l.score, bot.s.completed_depth, bot.s.smp_nodes, now() - t0);
                    }
                    Some("quit") => break,
                    _ => println!("error"),
                }
            }
        }
        Some("mcts") => {
            // qcli mcts <max_visits> [batch] [c_puct]  – like serve, but PUCT-MCTS with the GPU evaluator (tools/nn/eval_server.py)
            use std::io::BufRead;
            let maxv: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1_000_000);
            let mut m = qengine::mcts::Mcts::new();
            if let Some(b) = a.get(3).and_then(|s| s.parse().ok()) { m.batch = b; }
            if let Some(c) = a.get(4).and_then(|s| s.parse().ok()) { m.c_puct = c; }
            m.reuse = std::env::var("REUSE").map(|v| v == "1").unwrap_or(false);
            if let Some(v) = std::env::var("FPU").ok().and_then(|v| v.parse().ok()) { m.fpu = v; }
            if let Some(v) = std::env::var("PTEMP").ok().and_then(|v| v.parse().ok()) { m.ptemp = v; }
            // NOISE=<e>: root prior noise (variety); seeded from the clock unless SEED is given
            m.noise = std::env::var("NOISE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            m.rng = std::env::var("SEED").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64) | 1;
            // CNN=<file.qcn> [CNN_THREADS=n]: the distilled CPU network instead of the GPU teacher
            let mut ev: Box<dyn qengine::mcts::Evaluator> = match std::env::var("CNN") {
                Ok(f) => {
                    let net = qengine::cnn::Cnn::from_bytes(&std::fs::read(&f).expect("CNN file")).expect("QCN1");
                    let threads = std::env::var("CNN_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(14);
                    Box::new(qengine::cnn::CnnEval { net: std::sync::Arc::new(net), threads })
                }
                Err(_) => Box::new(ExtEval::spawn()),
            };
            ev.eval(&[Board::new(10, 10)]); // waits for the model + warm-up
            println!("ready mcts");
            for line in std::io::stdin().lock().lines() {
                let line = match line { Ok(l) => l, Err(_) => break };
                let t: Vec<&str> = line.split_whitespace().collect();
                match t.first().copied() {
                    Some("new") => println!("ok"),
                    Some("go") if t.len() == 9 => {
                        let n = |i: usize| t[i].parse::<u64>().unwrap_or(0);
                        let b = Board::from_parts(n(2) as u8, n(3) as u8, n(4) as u8, n(5) as u8, n(6) as u8, n(7), n(8));
                        let ms: f64 = t[1].parse().unwrap_or(1000.0);
                        let t0 = now();
                        let (mv, q, vis) = m.search(&b, &mut *ev, maxv, ms);
                        println!("bestmove {} score {} depth 0 nodes {} ms {:.0} reused {}", move_to_string(mv), (q * 1000.0) as i32, vis, now() - t0, m.reused);
                    }
                    Some("quit") => break,
                    _ => println!("error"),
                }
            }
        }
        Some("cnnbench") => {
            // qcli cnnbench <file.qcn> [n=2000]: single-thread forward speed on positions from a fixed game
            let net = qengine::cnn::Cnn::from_bytes(&std::fs::read(&a[2]).unwrap()).expect("QCN1");
            let n: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2000);
            let mut sc = net.scratch(); let mut x = vec![0f32; qengine::cnn::INPUT_LEN]; let mut p = [0f32; 209];
            let mut b = Board::new(10, 10);
            for m in ["e2", "e8", "e3", "e7", "d7h", "c3h", "e4", "f6v"] { b.make(parse_move(m).unwrap()); }
            qengine::cnn::encode(&b, &mut x);
            let t0 = now(); let mut acc = 0f32;
            for _ in 0..n { acc += net.forward(&x, &mut sc, &mut p); }
            let el = now() - t0;
            let t1 = now(); for _ in 0..n { qengine::cnn::encode(&b, &mut x); } let el2 = now() - t1;
            println!("{{\"blocks\":{},\"ch\":{},\"macs\":{},\"forward_us\":{:.1},\"encode_us\":{:.1},\"gmacs\":{:.2},\"chk\":{}}}",
                net.blocks, net.ch, net.macs(), el * 1000.0 / n as f64, el2 * 1000.0 / n as f64, net.macs() as f64 * n as f64 / (el / 1000.0) / 1e9, acc / n as f32);
        }
        Some("cnndump") => {
            // qcli cnndump <file.qcn> <raw.bin> <start> <count>: value + 209 logits per record (text), to check against PyTorch
            let net = qengine::cnn::Cnn::from_bytes(&std::fs::read(&a[2]).unwrap()).expect("QCN1");
            let raw = std::fs::read(&a[3]).unwrap();
            let (st, cnt): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
            let mut sc = net.scratch(); let mut x = vec![0f32; qengine::cnn::INPUT_LEN]; let mut p = [0f32; 209];
            for j in st..st + cnt {
                let r = &raw[j * 24..j * 24 + 24];
                let b = Board::from_parts(r[0], r[1], r[2], r[3], r[4], u64::from_le_bytes(r[8..16].try_into().unwrap()), u64::from_le_bytes(r[16..24].try_into().unwrap()));
                qengine::cnn::encode(&b, &mut x);
                let v = net.forward(&x, &mut sc, &mut p);
                println!("{} {}", v, p.iter().map(|f| format!("{:.4}", f)).collect::<Vec<_>>().join(" "));
            }
        }
        Some("perft") => { let d: u32 = a[2].parse().unwrap(); let mut b = Board::new(10, 10); let t0 = now(); let n = qengine::perft(&mut b, d); println!("perft({}) = {} in {:.0} ms", d, n, now() - t0); }
        Some("bench") => bench(a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2000.0), preset(a.get(3).map(|s| s.as_str()).unwrap_or("tuned")).0),
        Some("baseline") => {
            let kind = a[2].clone();
            let games: usize = a[3].parse().unwrap();
            let ms: f64 = a[4].parse().unwrap();
            let th = threads_arg(&a, 5);
            let (pe, le, fe) = preset(a.get(6).map(|s| s.as_str()).unwrap_or("tuned"));
            let t0 = now();
            let (w, l, d, plies) = run_pairs(games, th, 777, |g| {
                let eng: Box<dyn Bot> = Box::new(EngineBot::new(pe, ms, 0, "engine", le, fe));
                let r = Rng(1000 + g as u64);
                let opp: Box<dyn Bot> = match kind.as_str() { "random" => Box::new(RandomBot(r)), "greedy" => Box::new(GreedyBot(r)), _ => Box::new(Search2Bot(r)) };
                (eng, opp)
            });
            println!("{{\"test\":\"baseline\",\"preset\":\"{}\",\"opponent\":\"{}\",\"games\":{},\"ms_per_move\":{},\"engine_wins\":{},\"engine_losses\":{},\"draws\":{},\"avg_plies\":{:.1},\"seconds\":{:.0}}}", a.get(6).map(|s| s.as_str()).unwrap_or("tuned"), kind, games, ms, w, l, d, plies, (now() - t0) / 1000.0);
        }
        Some("match") => {
            let (pa, la, fa) = preset(&a[2]);
            let (pb, lb, fb) = preset(&a[3]);
            let games: usize = a[4].parse().unwrap();
            let ms: f64 = a[5].parse().unwrap();
            let th = threads_arg(&a, 6);
            let (ta, tb) = (smp_threads(&a[2]), smp_threads(&a[3]));
            let t0 = now();
            let (w, l, d, plies) = run_pairs(games, th, 4242, |_| {
                (Box::new(smp_bot(pa, ms, "A", la, fa, ta)) as Box<dyn Bot>, Box::new(smp_bot(pb, ms, "B", lb, fb, tb)) as Box<dyn Bot>)
            });
            let score = (w as f64 + d as f64 / 2.0) / games as f64;
            let elo = if score > 0.0 && score < 1.0 { -400.0 * (1.0 / score - 1.0).log10() } else { f64::NAN };
            println!("{{\"test\":\"match\",\"A\":\"{}\",\"B\":\"{}\",\"games\":{},\"ms_per_move\":{},\"A_wins\":{},\"B_wins\":{},\"draws\":{},\"A_score\":{:.3},\"elo_A_minus_B\":{:.0},\"avg_plies\":{:.1},\"seconds\":{:.0}}}", a[2], a[3], games, ms, w, l, d, score, elo, plies, (now() - t0) / 1000.0);
        }
        Some("spsa") => {
            let iters: usize = a[2].parse().unwrap();
            let nodes: u64 = a[3].parse().unwrap();
            let th = threads_arg(&a, 4);
            let mut theta: Vec<f64> = (0..NPARAMS).map(|i| Params::tuned().get(i) as f64).collect();
            let c_base = [10.0, 12.0, 2.0, 15.0, 6.0, 8.0, 10.0, 8.0, 8.0, 4.0];
            let a_base = 0.6;
            let mut rng = Rng(99);
            let batch = th.max(2) & !1; // games per iteration (pairs)
            for k in 0..iters {
                let ck: Vec<f64> = c_base.iter().map(|c| c / ((k + 1) as f64).powf(0.101)).collect();
                let ak = a_base / ((k + 1 + 50) as f64).powf(0.602);
                let delta: Vec<f64> = (0..NPARAMS).map(|_| if rng.next() & 1 == 0 { 1.0 } else { -1.0 }).collect();
                let mut pp = Params::tuned();
                let mut pm = Params::tuned();
                for i in 0..NPARAMS { pp.set(i, (theta[i] + ck[i] * delta[i]).round() as i32); pm.set(i, (theta[i] - ck[i] * delta[i]).round() as i32); }
                let (w, l, _d, _) = run_pairs(batch, th, 1_000_000 + k as u64 * 977, |_| {
                    (Box::new(EngineBot::new(pp, 0.0, nodes, "plus", true, true)) as Box<dyn Bot>, Box::new(EngineBot::new(pm, 0.0, nodes, "minus", true, true)) as Box<dyn Bot>)
                });
                let r = (w as f64 - l as f64) / batch as f64; // in [-1, 1]
                for i in 0..NPARAMS { theta[i] += ak * r * ck[i] * ck[i] / (ck[i] * delta[i]) * 2.0; }
                // keep sane ranges
                theta[0] = theta[0].clamp(0.0, 100.0);
                theta[1] = theta[1].clamp(0.0, 200.0);
                if k % 10 == 9 || k + 1 == iters {
                    let s: Vec<String> = (0..NPARAMS).map(|i| format!("\"{}\":{:.1}", PARAM_NAMES[i], theta[i])).collect();
                    println!("{{\"iter\":{},\"theta\":{{{}}}}}", k + 1, s.join(","));
                }
            }
        }
        Some("gen") => {
            // qcli gen <games> <nodesPerMove> <out.bin> [threads] [preset] [seed]
            let games: usize = a[2].parse().unwrap();
            let nodes: u64 = a[3].parse().unwrap();
            let out = a[4].clone();
            let th = threads_arg(&a, 5);
            let (params, lmr, filter) = preset(a.get(6).map(|s| s.as_str()).unwrap_or("tuned"));
            let seed: u64 = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(12345);
            gen_selfplay(games, nodes, &out, th, params, lmr, filter, seed);
        }
        Some("texel") => {
            // qcli texel <data.bin> [iters] [preset]  -> fitted weights
            let iters: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2000);
            let (params, _, _) = preset(a.get(4).map(|s| s.as_str()).unwrap_or("tuned"));
            texel(&a[2], iters, params);
        }
        Some("gennn") => {
            // qcli gennn <games> <nodesPerMove> <out.bin> [threads] [preset] [seed]  -> raw positions for trainnn
            let (params, lmr, filter) = preset(a.get(6).map(|s| s.as_str()).unwrap_or("tuned"));
            gen_raw(a[2].parse().unwrap(), a[3].parse().unwrap(), &a[4], threads_arg(&a, 5), params, lmr, filter, a.get(7).and_then(|s| s.parse().ok()).unwrap_or(777));
        }
        Some("trainnn") => {
            // qcli trainnn <out.qnn> <hidden> <epochs> <K> <preset> <data1.bin> [data2.bin ...]
            let (params, _, _) = preset(&a[6]);
            train_nn(&a[2], a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap(), params, &a[7..]);
        }
        Some("nnfeat2") => {
            // qcli nnfeat2 <raw.bin> <out.feat2> [preset]  -> per position: hce f32, dm, dop, 2 pad, MAXACT2 u16 indices (pad = NIN2)
            let (params, _, _) = preset(a.get(4).map(|s| s.as_str()).unwrap_or("tuned"));
            nn_features2(&a[2], &a[3], params);
        }
        Some("nnfeat") => {
            // qcli nnfeat <raw.bin> <out.feat> [preset]  -> per position: hce f32 + 40 u16 input indices (pad = NIN)
            let (params, _, _) = preset(a.get(4).map(|s| s.as_str()).unwrap_or("tuned"));
            nn_features(&a[2], &a[3], params);
        }
        _ => eprintln!("usage: qcli bench|baseline|match|spsa|perft|gen|texel|gennn|trainnn|nnfeat ..."),
    }
}

// ---------------------------------------------------------------------------------------------
// Self-play training data: every position (except exact races) is stored as
// [base, f0..f{NPARAMS-1}, result] (f32), result from the side-to-move's view (1 win, 0 loss).
const REC: usize = NPARAMS + 2;

fn gen_selfplay(games: usize, nodes: u64, out: &str, th: usize, params: Params, lmr: bool, filter: bool, seed: u64) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    let next = Arc::new(AtomicUsize::new(0));
    let file = Arc::new(Mutex::new(std::io::BufWriter::new(std::fs::File::create(out).unwrap())));
    let stats = Arc::new(Mutex::new((0usize, 0usize, 0usize))); // games, positions, p0 wins
    let t0 = now();
    let mut hs = Vec::new();
    for t in 0..th {
        let (next, file, stats) = (next.clone(), file.clone(), stats.clone());
        hs.push(std::thread::spawn(move || {
            let mut eng = EngineBot::new(params, 0.0, nodes, "self", lmr, filter);
            let mut buf: Vec<f32> = Vec::new();
            loop {
                let g = next.fetch_add(1, Ordering::Relaxed);
                if g >= games { break; }
                let mut rng = Rng(seed ^ (g as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15) ^ t as u64);
                rng.next();
                // random opening 2..7 plies for diversity
                let mut b = Board::new(10, 10);
                let n = 2 + rng.below(6);
                for _ in 0..n {
                    let mut v = Vec::new();
                    b.legal_moves(&mut v);
                    let pawns: Vec<u8> = v.iter().cloned().filter(|&m| m < 81).collect();
                    let walls: Vec<u8> = v.iter().cloned().filter(|&m| m >= 81).collect();
                    let m = if rng.f() < 0.3 && !walls.is_empty() { walls[rng.below(walls.len())] } else { pawns[rng.below(pawns.len())] };
                    b.make(m);
                    if b.winner() >= 0 { break; }
                }
                let mut recs: Vec<([f32; NPARAMS + 1], u8)> = Vec::new();
                let mut ply = 0;
                while b.winner() < 0 && ply < 200 {
                    if b.walls_left != [0, 0] {
                        let (base, f) = qengine::eval::features(&b);
                        let mut r = [0f32; NPARAMS + 1];
                        r[0] = base as f32;
                        for i in 0..NPARAMS { r[i + 1] = f[i] as f32; }
                        recs.push((r, b.stm));
                    }
                    let m = eng.choose(&mut b);
                    if !b.is_legal(m) { break; }
                    b.make(m);
                    ply += 1;
                }
                let w = b.winner();
                if w < 0 { continue; }
                buf.clear();
                for (r, stm) in &recs {
                    buf.extend_from_slice(r);
                    buf.push(if *stm as i32 == w { 1.0 } else { 0.0 });
                }
                let bytes: Vec<u8> = buf.iter().flat_map(|x| x.to_le_bytes()).collect();
                { use std::io::Write; file.lock().unwrap().write_all(&bytes).unwrap(); }
                let mut st = stats.lock().unwrap();
                st.0 += 1; st.1 += recs.len(); if w == 0 { st.2 += 1; }
                if st.0 % 2000 == 0 { eprintln!("{} games, {} positions, {:.0} s", st.0, st.1, (now() - t0) / 1000.0); }
            }
        }));
    }
    for h in hs { h.join().unwrap(); }
    let st = stats.lock().unwrap();
    println!("{{\"test\":\"gen\",\"games\":{},\"positions\":{},\"p0_wins\":{},\"nodes_per_move\":{},\"seconds\":{:.0},\"out\":\"{}\"}}", st.0, st.1, st.2, nodes, (now() - t0) / 1000.0, out);
}

/// Texel tuning: minimise mean (sigmoid(eval/K) - result)^2 over the stored positions with Adam.
fn texel(path: &str, iters: usize, start: Params) {
    let raw = std::fs::read(path).unwrap();
    let fl: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let n = fl.len() / REC;
    eprintln!("{} positions", n);
    let mut w: Vec<f64> = (0..NPARAMS).map(|i| start.get(i) as f64).collect();
    let evalf = |w: &[f64], r: &[f32]| -> f64 { let mut e = r[0] as f64; for i in 0..NPARAMS { e += w[i] * r[i + 1] as f64; } e };
    let loss = |w: &[f64], k: f64| -> f64 {
        let mut s = 0.0;
        for j in 0..n { let r = &fl[j * REC..(j + 1) * REC]; let p = 1.0 / (1.0 + (-evalf(w, r) / k).exp()); let d = p - r[REC - 1] as f64; s += d * d; }
        s / n as f64
    };
    // 1) scale K for the starting weights
    let mut best_k = 100.0; let mut best_l = f64::MAX;
    let mut k = 50.0;
    while k <= 1500.0 { let l = loss(&w, k); if l < best_l { best_l = l; best_k = k; } k *= 1.1; }
    let k = best_k;
    eprintln!("K = {:.0}, start loss = {:.6}", k, best_l);
    // 2) Adam on the weights (tempo..gain_w); the base distance term (100/step) stays fixed as the unit
    let (mut m, mut v) = (vec![0.0; NPARAMS], vec![0.0; NPARAMS]);
    let lr = 2.0;
    for it in 0..iters {
        let mut g = vec![0.0; NPARAMS];
        for j in 0..n {
            let r = &fl[j * REC..(j + 1) * REC];
            let p = 1.0 / (1.0 + (-evalf(&w, r) / k).exp());
            let c = 2.0 * (p - r[REC - 1] as f64) * p * (1.0 - p) / k;
            for i in 0..NPARAMS { g[i] += c * r[i + 1] as f64; }
        }
        for i in 0..NPARAMS {
            g[i] /= n as f64;
            m[i] = 0.9 * m[i] + 0.1 * g[i];
            v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
            let mh = m[i] / (1.0 - 0.9f64.powi(it as i32 + 1));
            let vh = v[i] / (1.0 - 0.999f64.powi(it as i32 + 1));
            w[i] -= lr * mh / (vh.sqrt() + 1e-12);
        }
        if it % 200 == 199 || it + 1 == iters {
            let s: Vec<String> = (0..NPARAMS).map(|i| format!("{}={:.0}", PARAM_NAMES[i], w[i])).collect();
            eprintln!("iter {} loss {:.6} {}", it + 1, loss(&w, k), s.join(","));
        }
    }
    let s: Vec<String> = (0..NPARAMS).map(|i| format!("{}={}", PARAM_NAMES[i], w[i].round() as i32)).collect();
    println!("{{\"test\":\"texel\",\"positions\":{},\"K\":{:.0},\"start_loss\":{:.6},\"end_loss\":{:.6},\"preset\":\"{}\"}}", n, k, best_l, loss(&w, k), s.join(","));
}

// ---------------------------------------------------------------------------------------------
// Neural evaluator data + training (see engine/src/nnue.rs).
// Raw record (24 bytes): pawn0, pawn1, walls0, walls1, stm, result (1 = side to move won), 0, 0, hw u64, vw u64.
const RAWREC: usize = 24;

fn gen_raw(games: usize, nodes: u64, out: &str, th: usize, params: Params, lmr: bool, filter: bool, seed: u64) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    let next = Arc::new(AtomicUsize::new(0));
    let file = Arc::new(Mutex::new(std::io::BufWriter::new(std::fs::File::create(out).unwrap())));
    let stats = Arc::new(Mutex::new((0usize, 0usize, 0usize)));
    let t0 = now();
    let mut hs = Vec::new();
    for t in 0..th {
        let (next, file, stats) = (next.clone(), file.clone(), stats.clone());
        hs.push(std::thread::spawn(move || {
            let mut eng = EngineBot::new(params, 0.0, nodes, "self", lmr, filter);
            let mut buf: Vec<u8> = Vec::new();
            loop {
                let g = next.fetch_add(1, Ordering::Relaxed);
                if g >= games { break; }
                let mut rng = Rng(seed ^ (g as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15) ^ t as u64);
                rng.next();
                let mut b = Board::new(10, 10);
                let n = 2 + rng.below(6);
                for _ in 0..n {
                    let mut v = Vec::new();
                    b.legal_moves(&mut v);
                    let pawns: Vec<u8> = v.iter().cloned().filter(|&m| m < 81).collect();
                    let walls: Vec<u8> = v.iter().cloned().filter(|&m| m >= 81).collect();
                    let m = if rng.f() < 0.3 && !walls.is_empty() { walls[rng.below(walls.len())] } else { pawns[rng.below(pawns.len())] };
                    b.make(m);
                    if b.winner() >= 0 { break; }
                }
                let mut recs: Vec<Board> = Vec::new();
                let mut ply = 0;
                while b.winner() < 0 && ply < 200 {
                    if b.walls_left != [0, 0] { recs.push(b.clone()); }
                    let m = eng.choose(&mut b);
                    if !b.is_legal(m) { break; }
                    b.make(m);
                    ply += 1;
                }
                let w = b.winner();
                if w < 0 { continue; }
                buf.clear();
                for r in &recs {
                    buf.extend_from_slice(&[r.pawn[0], r.pawn[1], r.walls_left[0], r.walls_left[1], r.stm, (r.stm as i32 == w) as u8, 0, 0]);
                    buf.extend_from_slice(&r.hw.to_le_bytes());
                    buf.extend_from_slice(&r.vw.to_le_bytes());
                }
                { use std::io::Write; file.lock().unwrap().write_all(&buf).unwrap(); }
                let mut st = stats.lock().unwrap();
                st.0 += 1; st.1 += recs.len(); if w == 0 { st.2 += 1; }
                if st.0 % 2000 == 0 { eprintln!("{} games, {} positions, {:.0} s", st.0, st.1, (now() - t0) / 1000.0); }
            }
        }));
    }
    for h in hs { h.join().unwrap(); }
    let st = stats.lock().unwrap();
    println!("{{\"test\":\"gennn\",\"games\":{},\"positions\":{},\"p0_wins\":{},\"nodes_per_move\":{},\"seconds\":{:.0},\"out\":\"{}\"}}", st.0, st.1, st.2, nodes, (now() - t0) / 1000.0, out);
}

fn train_nn(out: &str, hidden: usize, epochs: usize, k: f32, params: Params, files: &[String]) {
    use qengine::nnue::{inputs, Net, MAXACT, NIN};
    let t0 = now();
    let mut raw = Vec::new();
    for f in files { raw.extend_from_slice(&std::fs::read(f).unwrap()); }
    let n = raw.len() / RAWREC;
    eprintln!("{} positions", n);
    // features (parallel)
    let th = 16;
    let chunk = (n + th - 1) / th;
    let parts: Vec<(Vec<u16>, Vec<u8>, Vec<f32>, Vec<f32>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..th).map(|t| {
            let raw = &raw;
            sc.spawn(move || {
                let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(n));
                let (mut fe, mut cnt, mut hce, mut tg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut act = [0u16; MAXACT];
                for j in lo..hi {
                    let r = &raw[j * RAWREC..(j + 1) * RAWREC];
                    let hw = u64::from_le_bytes(r[8..16].try_into().unwrap());
                    let vw = u64::from_le_bytes(r[16..24].try_into().unwrap());
                    let b = Board::from_parts(r[0], r[1], r[2], r[3], r[4], hw, vw);
                    let (s, dm, dop, gm, go) = qengine::eval::eval_parts(&b, &params);
                    let c = inputs(&b, dm, dop, gm, go, &mut act);
                    fe.extend_from_slice(&act[..c]);
                    cnt.push(c as u8);
                    hce.push(s as f32);
                    tg.push(r[5] as f32);
                }
                (fe, cnt, hce, tg)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut fe, mut off, mut hce, mut tg) = (Vec::<u16>::new(), vec![0u32], Vec::<f32>::new(), Vec::<f32>::new());
    for (f, c, h, t) in parts {
        let mut base = fe.len() as u32;
        fe.extend_from_slice(&f);
        for x in c { base += x as u32; off.push(base); }
        hce.extend_from_slice(&h);
        tg.extend_from_slice(&t);
    }
    drop(raw);
    eprintln!("features ready, {:.0} s", (now() - t0) / 1000.0);
    // shuffle; last 2% (by game order chunks, roughly) as validation
    let mut idx: Vec<u32> = (0..n as u32).collect();
    let mut rng = Rng(0xC0FFEE);
    let nval = n / 50;
    let (train_idx, val_idx) = { let (a, b) = idx.split_at_mut(n - nval); (a.to_vec(), b.to_vec()) };
    let mut train_idx = train_idx;
    const SC: f32 = 100.0; // network output scale (eval units)
    let mut net = Net::new_random(hidden, 12345);
    let h = hidden;
    let np = NIN * h + 2 * h + 1;
    let mut m1 = vec![0f32; np];
    let mut v1 = vec![0f32; np];
    let lr = 1e-3f32;
    let (b1a, b2a) = (0.9f32, 0.999f32);
    let mut step = 0i32;
    let eval_set = |net: &Net, set: &[u32], use_net: bool| -> (f64, f64) {
        let mut acc = vec![0f32; h];
        let (mut ce, mut mse) = (0f64, 0f64);
        for &j in set {
            let j = j as usize;
            let o = if use_net { net.forward(&fe[off[j] as usize..off[j + 1] as usize], &mut acc) * SC } else { 0.0 };
            let p = (1.0 / (1.0 + (-(hce[j] + o) / k).exp())).clamp(1e-6, 1.0 - 1e-6) as f64;
            let t = tg[j] as f64;
            ce -= t * p.ln() + (1.0 - t) * (1.0 - p).ln();
            mse += (p - t) * (p - t);
        }
        (ce / set.len() as f64, mse / set.len() as f64)
    };
    let base = eval_set(&net, &val_idx, false);
    eprintln!("validation, hand-crafted only: ce {:.5} mse {:.5}", base.0, base.1);
    let bs = 16384usize;
    let mut best = (f64::MAX, net.clone());
    for ep in 0..epochs {
        for i in (1..train_idx.len()).rev() { let j = rng.below(i + 1); train_idx.swap(i, j); }
        let mut tl = 0f64;
        for batch in train_idx.chunks(bs) {
            let per = (batch.len() + th - 1) / th;
            let grads: Vec<(Vec<f32>, f64)> = std::thread::scope(|sc| {
                let hs: Vec<_> = batch.chunks(per).map(|part| {
                    let (net, fe, off, hce, tg) = (&net, &fe, &off, &hce, &tg);
                    sc.spawn(move || {
                        let mut g = vec![0f32; np];
                        let mut acc = vec![0f32; h];
                        let mut l = 0f64;
                        for &j in part {
                            let j = j as usize;
                            let act = &fe[off[j] as usize..off[j + 1] as usize];
                            let o = net.forward(act, &mut acc) * SC;
                            let p = 1.0 / (1.0 + (-(hce[j] + o) / k).exp());
                            let t = tg[j];
                            let pc = (p as f64).clamp(1e-6, 1.0 - 1e-6);
                            l -= t as f64 * pc.ln() + (1.0 - t as f64) * (1.0 - pc).ln();
                            let d = (p - t) * SC / k; // dL/d(net raw output)
                            g[np - 1] += d;
                            for q in 0..h {
                                let a = acc[q];
                                let r = a.clamp(0.0, 1.0);
                                g[NIN * h + h + q] += d * r;
                                if a > 0.0 && a < 1.0 {
                                    let da = d * net.w2[q];
                                    g[NIN * h + q] += da;
                                    for &i in act { g[i as usize * h + q] += da; }
                                }
                            }
                        }
                        (g, l)
                    })
                }).collect();
                hs.into_iter().map(|x| x.join().unwrap()).collect()
            });
            let mut g = vec![0f32; np];
            for (gg, l) in grads { tl += l; for (a, b) in g.iter_mut().zip(gg) { *a += b; } }
            let inv = 1.0 / batch.len() as f32;
            step += 1;
            let (c1, c2) = (1.0 - b1a.powi(step), 1.0 - b2a.powi(step));
            let mut upd = |pi: usize, w: &mut f32| {
                let gi = g[pi] * inv;
                if gi == 0.0 && m1[pi] == 0.0 { return; }
                m1[pi] = b1a * m1[pi] + (1.0 - b1a) * gi;
                v1[pi] = b2a * v1[pi] + (1.0 - b2a) * gi * gi;
                *w -= lr * (m1[pi] / c1) / ((v1[pi] / c2).sqrt() + 1e-8);
            };
            for (pi, w) in net.w1.iter_mut().enumerate() { upd(pi, w); }
            for (q, w) in net.b1.iter_mut().enumerate() { upd(NIN * h + q, w); }
            for (q, w) in net.w2.iter_mut().enumerate() { upd(NIN * h + h + q, w); }
            let mut b2 = net.b2; upd(np - 1, &mut b2); net.b2 = b2;
        }
        let v = eval_set(&net, &val_idx, true);
        eprintln!("epoch {}: train ce {:.5} | validation ce {:.5} mse {:.5} | {:.0} s", ep + 1, tl / train_idx.len() as f64, v.0, v.1, (now() - t0) / 1000.0);
        if v.0 < best.0 { best = (v.0, net.clone()); }
    }
    let mut outnet = best.1.clone();
    for w in outnet.w2.iter_mut() { *w *= SC; }
    outnet.b2 *= SC;
    std::fs::write(out, outnet.to_bytes()).unwrap();
    println!("{{\"test\":\"trainnn\",\"positions\":{},\"hidden\":{},\"epochs\":{},\"K\":{},\"val_ce_hce\":{:.5},\"val_mse_hce\":{:.5},\"val_ce_best\":{:.5},\"seconds\":{:.0},\"out\":\"{}\"}}", n, hidden, epochs, k, base.0, base.1, best.0, (now() - t0) / 1000.0, out);
    let _ = &mut idx;
}

/// Feature export for the GPU trainer (tools/nn/train_palisade.py). Record: hce f32, dm u8, dop u8, 2 pad, 40 x u16.
fn nn_features2(inp: &str, out: &str, params: Params) {
    use qengine::nnue::{inputs2, MAXACT2, NIN2};
    let raw = std::fs::read(inp).unwrap();
    let n = raw.len() / RAWREC;
    let th = 16;
    let chunk = (n + th - 1) / th;
    let t0 = now();
    let mut params = params; params.nn = 0; // the HCE part only
    let parts: Vec<Vec<u8>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..th).map(|t| {
            let raw = &raw;
            sc.spawn(move || {
                let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(n));
                let mut o = Vec::with_capacity((hi.saturating_sub(lo)) * (8 + 2 * MAXACT2));
                let mut act = [0u16; MAXACT2];
                let mut mx = 0usize;
                for j in lo..hi {
                    let r = &raw[j * RAWREC..(j + 1) * RAWREC];
                    let hw = u64::from_le_bytes(r[8..16].try_into().unwrap());
                    let vw = u64::from_le_bytes(r[16..24].try_into().unwrap());
                    let b = Board::from_parts(r[0], r[1], r[2], r[3], r[4], hw, vw);
                    let (s, dm, dop, gm, go) = qengine::eval::eval_parts(&b, &params);
                    let c = inputs2(&b, dm, dop, gm, go, &mut act);
                    mx = mx.max(c);
                    o.extend_from_slice(&(s as f32).to_le_bytes());
                    o.extend_from_slice(&[dm.clamp(0, 255) as u8, dop.clamp(0, 255) as u8, 0, 0]);
                    for k in 0..MAXACT2 { let v = if k < c { act[k] } else { NIN2 as u16 }; o.extend_from_slice(&v.to_le_bytes()); }
                }
                if mx >= MAXACT2 { eprintln!("warning: MAXACT2 limit reached"); }
                o
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
    use std::io::Write;
    for p in &parts { f.write_all(p).unwrap(); }
    println!("{{\"test\":\"nnfeat2\",\"positions\":{},\"seconds\":{:.0}}}", n, (now() - t0) / 1000.0);
}

fn nn_features(inp: &str, out: &str, params: Params) {
    use qengine::nnue::{inputs, MAXACT, NIN};
    let raw = std::fs::read(inp).unwrap();
    let n = raw.len() / RAWREC;
    let th = 16;
    let chunk = (n + th - 1) / th;
    let t0 = now();
    let parts: Vec<Vec<u8>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..th).map(|t| {
            let raw = &raw;
            sc.spawn(move || {
                let (lo, hi) = (t * chunk, ((t + 1) * chunk).min(n));
                let mut o = Vec::with_capacity((hi.saturating_sub(lo)) * 88);
                let mut act = [0u16; MAXACT];
                for j in lo..hi {
                    let r = &raw[j * RAWREC..(j + 1) * RAWREC];
                    let hw = u64::from_le_bytes(r[8..16].try_into().unwrap());
                    let vw = u64::from_le_bytes(r[16..24].try_into().unwrap());
                    let b = Board::from_parts(r[0], r[1], r[2], r[3], r[4], hw, vw);
                    let (s, dm, dop, gm, go) = qengine::eval::eval_parts(&b, &params);
                    let c = inputs(&b, dm, dop, gm, go, &mut act);
                    o.extend_from_slice(&(s as f32).to_le_bytes());
                    o.extend_from_slice(&[dm.clamp(0, 255) as u8, dop.clamp(0, 255) as u8, 0, 0]);
                    for k in 0..MAXACT { let v = if k < c { act[k] } else { NIN as u16 }; o.extend_from_slice(&v.to_le_bytes()); }
                }
                o
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
    { use std::io::Write; for p in parts { f.write_all(&p).unwrap(); } }
    println!("{{\"test\":\"nnfeat\",\"positions\":{},\"seconds\":{:.0},\"out\":\"{}\"}}", n, (now() - t0) / 1000.0, out);
}
