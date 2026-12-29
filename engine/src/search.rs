//! Iterative-deepening PVS (negamax alpha-beta) with a persistent transposition table, killer/history
//! ordering, aspiration windows, MultiPV at the root, late-move reductions for walls, wall-candidate
//! filtering below the root and exact race solving when no walls are left. Time-sliced (`step`) so the
//! JS host can stay responsive and abort/replace the search at any time.

use crate::board::*;
use crate::eval::{evaluate, Params};
use crate::race::{idx as race_idx, RaceCache};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

pub const MATE: i32 = 30000;
pub const MATE_BOUND: i32 = 29000;
pub const RACE_WIN: i32 = 20000;
pub const INF: i32 = 32000;
pub const MAX_PLY: usize = 100;
/// search feature flags (Params::sflags)
pub const SF_ECACHE: u32 = 1; // static-evaluation cache (the neural correction is the expensive part)
pub const SF_RFP: u32 = 2; // reverse futility pruning (static null move) at shallow depth
pub const SF_NMP: u32 = 4; // null-move pruning
pub const SF_LMP: u32 = 8; // late wall-move pruning at shallow depth
pub const SF_LMR2: u32 = 16; // logarithmic late-move reductions
pub const SF_FULL1: u32 = 32; // all walls (no candidate filter) also at ply 1 (the opponent's replies to the root move)
pub const SF_FULLD: u32 = 64; // all walls at nodes with remaining depth >= 6
const ECACHE_LOG2: usize = 18;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" { fn now_ms() -> f64; }
#[cfg(target_arch = "wasm32")]
pub fn now() -> f64 { unsafe { now_ms() } }
#[cfg(not(target_arch = "wasm32"))]
pub fn now() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

#[derive(Clone, Copy, Default)]
struct TTEntry { key: u64, score: i16, mv: u8, depth: i8, flag: u8, gen: u8 }

/// Transposition table shared between search threads (Lazy SMP). Each slot holds (key ^ data, data) so a
/// torn write from another thread is detected as a key mismatch (no locks; relaxed atomics are plain moves).
/// In the browser (WASM without threads) several engine instances in separate workers share one table that
/// lives in a SharedArrayBuffer owned by JS (`external`): slots are read/written through the env.tt_get /
/// env.tt_put imports (4 x u32 per slot: key^data lo/hi, data lo/hi).
pub struct SharedTT { slots: Vec<[AtomicU64; 2]>, mask: usize, ext: bool }
#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" { fn tt_get(slot: u32, out: *mut u32); fn tt_put(slot: u32, src: *const u32); fn tt_clear(); }
impl SharedTT {
    pub fn new(log2: u32) -> SharedTT {
        let n = 1usize << log2.clamp(10, 26);
        SharedTT { slots: (0..n).map(|_| [AtomicU64::new(0), AtomicU64::new(0)]).collect(), mask: n - 1, ext: false }
    }
    /// Table stored outside the WASM memory (see above); only meaningful on wasm32.
    pub fn new_external(log2: u32) -> SharedTT { SharedTT { slots: Vec::new(), mask: (1usize << log2.clamp(10, 26)) - 1, ext: true } }
    #[inline]
    fn raw_load(&self, i: usize) -> (u64, u64) {
        #[cfg(target_arch = "wasm32")]
        if self.ext { let mut b = [0u32; 4]; unsafe { tt_get(i as u32, b.as_mut_ptr()) }; return ((b[0] as u64) | (b[1] as u64) << 32, (b[2] as u64) | (b[3] as u64) << 32); }
        let s = &self.slots[i];
        (s[0].load(Relaxed), s[1].load(Relaxed))
    }
    #[inline]
    fn raw_store(&self, i: usize, kx: u64, d: u64) {
        #[cfg(target_arch = "wasm32")]
        if self.ext { let b = [kx as u32, (kx >> 32) as u32, d as u32, (d >> 32) as u32]; unsafe { tt_put(i as u32, b.as_ptr()) }; return; }
        let s = &self.slots[i];
        s[0].store(kx, Relaxed);
        s[1].store(d, Relaxed);
    }
    #[inline]
    fn load(&self, key: u64) -> TTEntry {
        let (kx, d) = self.raw_load((key as usize) & self.mask);
        let k = kx ^ d;
        TTEntry { key: k, score: d as u16 as i16, mv: (d >> 16) as u8, depth: (d >> 24) as u8 as i8, flag: (d >> 32) as u8, gen: (d >> 40) as u8 }
    }
    #[inline]
    fn store(&self, e: TTEntry) {
        let d = (e.score as u16 as u64) | (e.mv as u64) << 16 | (e.depth as u8 as u64) << 24 | (e.flag as u64) << 32 | (e.gen as u64) << 40;
        self.raw_store((e.key as usize) & self.mask, e.key ^ d, d);
    }
    pub fn clear(&self) {
        #[cfg(target_arch = "wasm32")]
        if self.ext { unsafe { tt_clear() }; return; }
        for s in &self.slots { s[0].store(0, Relaxed); s[1].store(0, Relaxed); }
    }
}
const F_EXACT: u8 = 1;
const F_LOWER: u8 = 2;
const F_UPPER: u8 = 3;

#[derive(Clone, Debug)]
pub struct Line { pub mv: u8, pub score: i32, pub pv: Vec<u8> }

const NEAR2: [u128; 81] = {
    let mut t = [0u128; 81];
    let mut s = 0;
    while s < 81 {
        let (x, y) = ((s % 9) as i32, (s / 9) as i32);
        let mut m = 0u128;
        let mut q = 0;
        while q < 81 {
            let (qx, qy) = ((q % 9) as i32, (q / 9) as i32);
            let d = (qx - x).abs() + (qy - y).abs();
            if d <= 2 { m |= 1u128 << q; }
            q += 1;
        }
        t[s] = m;
        s += 1;
    }
    t
};

pub struct Searcher {
    pub board: Board,
    tt: Arc<SharedTT>,
    gen: u8,
    killers: [[u8; 2]; MAX_PLY],
    history: [[i32; 209]; 2],
    pub nodes: u64,
    stop: bool,
    deadline: f64,
    pub params: Params,
    pub race: RaceCache,
    race_budget: u32,
    path: Vec<u64>,
    pv: Vec<[u8; MAX_PLY]>,
    pvlen: [usize; MAX_PLY],
    pub seldepth: usize,
    // iterative deepening state
    pub completed_depth: i32,
    pub max_depth: i32,
    pub multipv: usize,
    pub lines: Vec<Line>,
    pub start_ms: f64,
    pub hard_deadline: f64,
    pub root_moves: Vec<u8>,
    pub finished: bool,
    /// LMR enabled (can be switched off for testing)
    pub lmr: bool,
    /// wall candidate filtering below the root (false = full width, for testing)
    pub filter_walls: bool,
    /// optional node budget per search (0 = unlimited); used by tuning/tournament tools
    pub max_nodes: u64,
    /// threat extensions used on the current path
    ext_used: u32,
    /// horizon tactics (immediate win / one-move threat extension); can be disabled to compare versions
    pub threat_ext: bool,
    /// 0 = original late-move reductions, 1 = more aggressive (walls reduced earlier and deeper)
    pub lmr_mode: u8,
    ecache: Vec<(u64, i32)>,
    /// Lazy SMP: stop flag shared with the helper threads, helper searchers (kept between moves), helper index
    shared_stop: Option<Arc<AtomicBool>>,
    helpers: Vec<Searcher>,
    helper_id: usize,
    /// total nodes of the last search including helper threads
    pub smp_nodes: u64,
    /// Lazy SMP variants (for measurement): Stockfish skip pattern for helper depths, best-thread selection
    pub smp_skip: bool,
    pub smp_vote: bool,
}

impl Searcher {
    pub fn new(tt_log2: u32) -> Searcher { Self::with_tt(Arc::new(SharedTT::new(tt_log2.clamp(10, 24)))) }

    pub fn with_tt(tt: Arc<SharedTT>) -> Searcher {
        Searcher {
            board: Board::default(),
            tt,
            gen: 0,
            killers: [[NO_MOVE; 2]; MAX_PLY],
            history: [[0; 209]; 2],
            nodes: 0,
            stop: false,
            deadline: f64::INFINITY,
            params: Params::default(),
            race: RaceCache::default(),
            race_budget: 0,
            path: Vec::with_capacity(256),
            pv: vec![[NO_MOVE; MAX_PLY]; MAX_PLY],
            pvlen: [0; MAX_PLY],
            seldepth: 0,
            completed_depth: 0,
            max_depth: 0,
            multipv: 1,
            lines: Vec::new(),
            start_ms: 0.0,
            hard_deadline: 0.0,
            root_moves: Vec::new(),
            finished: true,
            lmr: true,
            filter_walls: true,
            max_nodes: 0,
            ext_used: 0,
            threat_ext: true,
            lmr_mode: 0,
            ecache: vec![(0, 0); 1 << ECACHE_LOG2],
            shared_stop: None,
            helpers: Vec::new(),
            helper_id: 0,
            smp_nodes: 0,
            smp_skip: true,
            smp_vote: true,
        }
    }

    pub fn clear_tt(&mut self) {
        self.tt.clear();
        self.history = [[0; 209]; 2];
        for e in self.ecache.iter_mut() { *e = (0, 0); }
        for h in self.helpers.iter_mut() { h.history = [[0; 209]; 2]; for e in h.ecache.iter_mut() { *e = (0, 0); } }
    }

    #[inline]
    fn tt_probe(&self, key: u64) -> Option<TTEntry> {
        let e = self.tt.load(key);
        if e.key == key && e.flag != 0 { Some(e) } else { None }
    }
    #[inline]
    fn tt_store(&mut self, key: u64, depth: i32, flag: u8, score: i32, mv: u8, ply: i32) {
        let e = self.tt.load(key);
        if e.key == key || e.gen != self.gen || depth >= e.depth as i32 || e.flag == 0 {
            let s = if score >= MATE_BOUND { score + ply } else if score <= -MATE_BOUND { score - ply } else { score };
            self.tt.store(TTEntry { key, score: s.clamp(-32000, 32000) as i16, mv, depth: depth.clamp(-1, 120) as i8, flag, gen: self.gen });
        }
    }
    #[inline]
    fn from_tt(s: i16, ply: i32) -> i32 { let s = s as i32; if s >= MATE_BOUND { s - ply } else if s <= -MATE_BOUND { s + ply } else { s } }

    pub fn eval(&self) -> i32 { evaluate(&self.board, &self.params) }

    /// Static evaluation through the cache (when SF_ECACHE is on).
    #[inline]
    fn static_eval(&mut self) -> i32 {
        if self.params.sflags & SF_ECACHE == 0 { return evaluate(&self.board, &self.params); }
        let k = self.board.hash | 1;
        let i = (k as usize >> 7) & ((1 << ECACHE_LOG2) - 1);
        let e = self.ecache[i];
        if e.0 == k { return e.1; }
        let v = evaluate(&self.board, &self.params);
        self.ecache[i] = (k, v);
        v
    }

    // ------------------------------------------------------------------ race
    fn race_value(&mut self, ply: usize) -> i32 {
        let (p0, p1, stm, hw, vw) = (self.board.pawn[0] as usize, self.board.pawn[1] as usize, self.board.stm as usize, self.board.hw, self.board.vw);
        let have = self.race.lookup(hw, vw).is_some();
        if have || ply == 0 || self.race_budget > 0 {
            if !have && ply > 0 { self.race_budget -= 1; }
            let v = self.race.get(hw, vw).vals[race_idx(p0, p1, stm)] as i32;
            return if v > 0 { MATE - ply as i32 - (1000 - v) } else if v < 0 { -(MATE - ply as i32 - (1000 + v)) } else { 0 };
        }
        // approximate (not proven): pure race without interaction
        let me = stm;
        let dm = self.board.dist(me);
        let dop = self.board.dist(me ^ 1);
        if dm <= dop { RACE_WIN + 100 * (dop - dm) - dm } else { -(RACE_WIN + 100 * (dm - dop) - dop) }
    }

    // ------------------------------------------------------------------ move generation
    fn wall_candidates(&self, me: usize) -> (u64, u64) {
        let op = me ^ 1;
        let b = &self.board;
        let (opu, opr, _) = b.shortest_dag(op);
        let (mut h, mut v) = (0u64, 0u64);
        let mut m = opu;
        while m != 0 {
            let s = lsb(m) as u32; m &= m - 1;
            let (x, y) = (s % 9, s / 9);
            if y < 8 { if x <= 7 { h |= 1 << (y * 8 + x); } if x >= 1 { h |= 1 << (y * 8 + x - 1); } }
        }
        let mut m = opr;
        while m != 0 {
            let s = lsb(m) as u32; m &= m - 1;
            let (x, y) = (s % 9, s / 9);
            if x < 8 { if y <= 7 { v |= 1 << (y * 8 + x); } if y >= 1 { v |= 1 << ((y - 1) * 8 + x); } }
        }
        for p in [me, op] {
            let s = b.pawn[p] as u32;
            let (px, py) = (s % 9, s / 9);
            for ay in py.saturating_sub(1)..=py.min(7) {
                for ax in px.saturating_sub(1)..=px.min(7) { let a = ay * 8 + ax; h |= 1 << a; v |= 1 << a; }
            }
        }
        // defensive: walls that would make the opponent's path-cutting walls near my pawn impossible (crossing)
        let (mu, mr, _) = b.shortest_dag(me);
        let near = NEAR2[b.pawn[me] as usize];
        let mut m = mu & near;
        while m != 0 {
            let s = lsb(m) as u32; m &= m - 1;
            let (x, y) = (s % 9, s / 9);
            if y < 8 { if x <= 7 { v |= 1 << (y * 8 + x); } if x >= 1 { v |= 1 << (y * 8 + x - 1); } }
        }
        let mut m = mr & near;
        while m != 0 {
            let s = lsb(m) as u32; m &= m - 1;
            let (x, y) = (s % 9, s / 9);
            if x < 8 { if y <= 7 { h |= 1 << (y * 8 + x); } if y >= 1 { h |= 1 << ((y - 1) * 8 + x); } }
        }
        (h, v)
    }

    /// Generates moves with ordering scores. Pawn moves are always all generated.
    fn gen_moves(&mut self, ply: usize, depth: i32, tt_move: u8, out: &mut Vec<(u8, i32)>) {
        out.clear();
        let me = self.board.stm as usize;
        let op = me ^ 1;
        let mut pm = [0u8; 8];
        let np = self.board.pawn_moves(me, &mut pm);
        let mut dmap = [0u8; 81];
        self.board.dist_map(me, &mut dmap);
        let cur = dmap[self.board.pawn[me] as usize] as i32;
        for &t in &pm[..np] {
            let gain = cur - dmap[t as usize] as i32; // +1 forward, +2 jump forward
            let sc = if t == tt_move { 100_000_000 } else { 2_000_000 + gain * 1_000_000 + self.history[me][t as usize] };
            out.push((t, sc));
        }
        if self.board.walls_left[me] > 0 {
            let paths = [self.board.one_path(0), self.board.one_path(1)];
            let sf = self.params.sflags;
            let full = ply == 0 || !self.filter_walls || (ply == 1 && sf & SF_FULL1 != 0) || (depth >= 6 && sf & SF_FULLD != 0);
            let (ch, cv) = if full { (u64::MAX, u64::MAX) } else { self.wall_candidates(me) };
            let hs = ch & self.board.free_h();
            let vs = cv & self.board.free_v();
            let precise = depth >= 3 || ply == 0;
            let (dm0, dop0) = if precise { (self.board.dist(me), self.board.dist(op)) } else { (0, 0) };
            let k = if ply < MAX_PLY { self.killers[ply] } else { [NO_MOVE; 2] };
            for (horiz, set) in [(true, hs), (false, vs)] {
                let mut m = set;
                while m != 0 {
                    let a = m.trailing_zeros() as u8; m &= m - 1;
                    if !self.board.wall_keeps_paths(horiz, a, &paths) { continue; }
                    let mv = if horiz { H_BASE + a } else { V_BASE + a };
                    let mut sc = self.history[me][mv as usize];
                    if mv == tt_move { sc = 100_000_000; }
                    else if mv == k[0] { sc += 1_500_000; }
                    else if mv == k[1] { sc += 1_400_000; }
                    if precise && mv != tt_move {
                        self.board.place_wall_raw(horiz, a);
                        let dop1 = self.board.dist(op);
                        let dm1 = self.board.dist(me);
                        self.board.remove_wall_raw(horiz, a);
                        sc += 400_000 * ((dop1 - dop0) - (dm1 - dm0));
                    }
                    out.push((mv, sc));
                }
            }
        }
    }

    #[inline]
    fn is_repetition(&self) -> bool {
        let h = self.board.hash;
        let n = self.path.len();
        if n < 5 { return false; }
        let mut i = n as isize - 5;
        while i >= 0 { if self.path[i as usize] == h { return true; } i -= 2; }
        false
    }

    // ------------------------------------------------------------------ negamax
    fn negamax(&mut self, depth: i32, ply: usize, mut alpha: i32, mut beta: i32, pv_node: bool) -> i32 {
        self.pvlen[ply] = ply;
        self.nodes += 1;
        if self.nodes & 1023 == 0 && (now() >= self.deadline || (self.max_nodes > 0 && self.nodes >= self.max_nodes)
            || self.shared_stop.as_ref().map_or(false, |f| f.load(Relaxed))) { self.stop = true; }
        if self.stop { return 0; }
        if ply > self.seldepth { self.seldepth = ply; }
        let me = self.board.stm as usize;
        if self.board.on_goal(me ^ 1) { return -(MATE - ply as i32); }
        if self.is_repetition() { return 0; }
        // mate distance pruning
        alpha = alpha.max(-(MATE - ply as i32));
        beta = beta.min(MATE - ply as i32 - 1);
        if alpha >= beta { return alpha; }
        if self.board.walls_left[0] == 0 && self.board.walls_left[1] == 0 { return self.race_value(ply); }
        let mut depth = depth;
        if depth <= 0 || ply >= MAX_PLY - 2 {
            // tactical check at the horizon: immediate win / one-move threat by the opponent
            if self.threat_ext && self.board.dist(me) == 1 {
                let mut pm = [0u8; 8];
                let n = self.board.pawn_moves(me, &mut pm);
                let goal = Board::goal_mask(me);
                if pm[..n].iter().any(|&t| bit(t) & goal != 0) { return MATE - (ply as i32 + 1); }
            }
            if self.threat_ext && ply < MAX_PLY - 4 && self.ext_used < 3 && self.board.dist(me ^ 1) == 1 {
                depth = 1; // one extra ply: is there a defence (wall) against the opponent's win?
                self.ext_used += 1;
                let v = self.negamax_inner(depth, ply, alpha, beta, pv_node);
                self.ext_used -= 1;
                return v;
            }
            return self.static_eval();
        }
        self.negamax_inner(depth, ply, alpha, beta, pv_node)
    }

    fn negamax_inner(&mut self, depth: i32, ply: usize, mut alpha: i32, beta: i32, pv_node: bool) -> i32 {
        let me = self.board.stm as usize;

        let key = self.board.hash;
        let mut tt_move = NO_MOVE;
        if let Some(e) = self.tt_probe(key) {
            tt_move = e.mv;
            if !pv_node && e.depth as i32 >= depth {
                let s = Self::from_tt(e.score, ply as i32);
                match e.flag {
                    F_EXACT => return s,
                    F_LOWER if s >= beta => return s,
                    F_UPPER if s <= alpha => return s,
                    _ => {}
                }
            }
        }
        let sf = self.params.sflags;
        let walls_any = self.board.walls_left[0] + self.board.walls_left[1] > 0;
        let near_goal = self.board.dist(me) <= 2 || self.board.dist(me ^ 1) <= 2;
        let mut sev: Option<i32> = None;
        if !pv_node && ply > 0 && walls_any && !near_goal && beta.abs() < RACE_WIN / 2 {
            // reverse futility pruning: far above beta at shallow depth -> fail high
            if sf & SF_RFP != 0 && depth <= 3 {
                let ev = self.static_eval(); sev = Some(ev);
                if ev - 120 * depth >= beta { return ev - 120 * depth; }
            }
            // null-move pruning: give the opponent a free move; if still >= beta, prune
            if sf & SF_NMP != 0 && depth >= 3 && self.board.walls_left[me] > 0 {
                let ev = match sev { Some(v) => v, None => { let v = self.static_eval(); sev = Some(v); v } };
                if ev >= beta {
                    let r = 2 + depth / 4;
                    self.board.stm ^= 1; self.board.hash ^= Z_STM;
                    self.path.push(self.board.hash);
                    let v = -self.negamax(depth - 1 - r, ply + 1, -beta, -beta + 1, false);
                    self.path.pop();
                    self.board.stm ^= 1; self.board.hash ^= Z_STM;
                    if self.stop { return 0; }
                    if v >= beta && v.abs() < MATE_BOUND { return v; }
                }
            }
        }
        let lmp_ok = sf & SF_LMP != 0 && !pv_node && ply > 0 && depth <= 2 && walls_any && !near_goal;
        let lmp_cut = if depth == 1 { 8 } else { 16 };
        let mut moves: Vec<(u8, i32)> = Vec::with_capacity(96);
        self.gen_moves(ply, depth, tt_move, &mut moves);
        if moves.is_empty() { return 0; }
        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = NO_MOVE;
        let n = moves.len();
        for i in 0..n {
            // selection sort step (lazy ordering)
            let mut bi = i;
            for j in i + 1..n { if moves[j].1 > moves[bi].1 { bi = j; } }
            moves.swap(i, bi);
            let (m, msc) = moves[i];
            if lmp_ok && i >= lmp_cut && m >= H_BASE && msc < 1_000_000 && best > -MATE_BOUND { continue; }
            let u = self.board.make(m);
            self.path.push(self.board.hash);
            let mut score;
            if i == 0 {
                score = -self.negamax(depth - 1, ply + 1, -beta, -alpha, pv_node);
            } else {
                let reduce = if !self.lmr || m < H_BASE || msc >= 1_000_000 { 0 }
                    else if sf & SF_LMR2 != 0 { if depth >= 3 && i >= 4 { let r = (0.6 + (depth as f32).ln() * (i as f32).ln() / 2.4) as i32; r.clamp(1, depth - 2) } else { 0 } }
                    else if self.lmr_mode == 0 { if depth >= 3 && i >= 6 { if i >= 16 && depth >= 5 { 2 } else { 1 } } else { 0 } }
                    else if depth >= 2 && i >= 4 { if i >= 24 && depth >= 6 { 3 } else if i >= 10 && depth >= 4 { 2 } else { 1 } } else { 0 };
                score = -self.negamax(depth - 1 - reduce, ply + 1, -alpha - 1, -alpha, false);
                if score > alpha && reduce > 0 { score = -self.negamax(depth - 1, ply + 1, -alpha - 1, -alpha, false); }
                if score > alpha && score < beta && pv_node { score = -self.negamax(depth - 1, ply + 1, -beta, -alpha, true); }
            }
            self.path.pop();
            self.board.unmake(u);
            if self.stop { return 0; }
            if score > best {
                best = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    self.pv[ply][ply] = m;
                    let cl = self.pvlen[ply + 1];
                    for k in ply + 1..cl { self.pv[ply][k] = self.pv[ply + 1][k]; }
                    self.pvlen[ply] = cl.max(ply + 1);
                    if score >= beta {
                        if m >= H_BASE && ply < MAX_PLY && self.killers[ply][0] != m { self.killers[ply][1] = self.killers[ply][0]; self.killers[ply][0] = m; }
                        let h = &mut self.history[me][m as usize];
                        *h += depth * depth;
                        if *h > 400_000 { for row in self.history.iter_mut() { for v in row.iter_mut() { *v /= 2; } } }
                        break;
                    }
                }
            }
        }
        let flag = if best >= beta { F_LOWER } else if best > orig_alpha { F_EXACT } else { F_UPPER };
        self.tt_store(key, depth, flag, best, best_move, ply as i32);
        best
    }

    // ------------------------------------------------------------------ root / iterative deepening
    pub fn start(&mut self, max_depth: i32, time_ms: f64, multipv: usize) {
        self.gen = self.gen.wrapping_add(1);
        self.completed_depth = 0;
        self.max_depth = max_depth.clamp(1, MAX_PLY as i32 - 4);
        self.multipv = multipv.max(1);
        self.lines.clear();
        self.nodes = 0;
        self.seldepth = 0;
        self.finished = false;
        self.stop = false;
        self.start_ms = now();
        self.hard_deadline = if time_ms > 0.0 { self.start_ms + time_ms } else { f64::INFINITY };
        self.race_budget = 48;
        self.path.clear();
        self.path.push(self.board.hash);
        self.killers = [[NO_MOVE; 2]; MAX_PLY];
        for row in self.history.iter_mut() { for v in row.iter_mut() { *v /= 8; } }
        let mut mv: Vec<(u8, i32)> = Vec::new();
        let tt_move = self.tt_probe(self.board.hash).map(|e| e.mv).unwrap_or(NO_MOVE);
        if self.board.winner() >= 0 { self.root_moves.clear(); self.finished = true; return; }
        self.gen_moves(0, 9, tt_move, &mut mv);
        mv.sort_by(|a, b| b.1.cmp(&a.1));
        self.root_moves = mv.iter().map(|x| x.0).collect();
        if self.root_moves.is_empty() { self.finished = true; return; }
        // fallback answer before the first iteration completes
        self.lines = vec![Line { mv: self.root_moves[0], score: 0, pv: vec![self.root_moves[0]] }];
    }

    fn search_root(&mut self, depth: i32, alpha0: i32, beta0: i32, k: usize) -> Option<(i32, Vec<Line>)> {
        let n = self.root_moves.len();
        let mut lines: Vec<Line> = Vec::with_capacity(k + 1);
        let mut scores = vec![-INF; n];
        for i in 0..n {
            let m = self.root_moves[i];
            let wa = if lines.len() < k { alpha0 } else { lines[k - 1].score.max(alpha0) };
            let u = self.board.make(m);
            self.path.push(self.board.hash);
            let mut s;
            if lines.len() < k {
                s = -self.negamax(depth - 1, 1, -beta0, -wa, true);
            } else {
                s = -self.negamax(depth - 1, 1, -wa - 1, -wa, false);
                if s > wa && s < beta0 { s = -self.negamax(depth - 1, 1, -beta0, -wa, true); }
            }
            self.path.pop();
            self.board.unmake(u);
            if self.stop { return None; }
            scores[i] = s;
            if lines.len() < k || s > wa {
                let mut pv = vec![m];
                let cl = self.pvlen[1];
                for j in 1..cl { pv.push(self.pv[1][j]); }
                lines.push(Line { mv: m, score: s, pv });
                lines.sort_by(|a, b| b.score.cmp(&a.score));
                lines.truncate(k);
            }
            if k == 1 && s >= beta0 { break; }
        }
        // order root moves for the next iteration
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| scores[b].cmp(&scores[a]));
        self.root_moves = idx.iter().map(|&i| self.root_moves[i]).collect();
        let best = lines[0].score;
        Some((best, lines))
    }

    fn iterate(&mut self, depth: i32) -> bool {
        let k = self.multipv.min(self.root_moves.len()).max(1);
        let prev = if self.completed_depth > 0 { self.lines[0].score } else { 0 };
        let mut delta = 40;
        let (mut alpha, mut beta) = if k == 1 && depth >= 3 && prev.abs() < RACE_WIN / 2 { (prev - delta, prev + delta) } else { (-INF, INF) };
        loop {
            match self.search_root(depth, alpha, beta, k) {
                None => return false,
                Some((score, lines)) => {
                    if score <= alpha && alpha > -INF { delta *= 3; alpha = if delta > 600 { -INF } else { (score - delta).max(-INF) }; continue; }
                    if score >= beta && beta < INF { delta *= 3; beta = if delta > 600 { INF } else { (score + delta).min(INF) }; continue; }
                    self.lines = lines;
                    return true;
                }
            }
        }
    }

    /// Runs the search for at most `slice_ms`. Returns 0 = still running, 1 = an iteration completed, 2 = finished.
    pub fn step(&mut self, slice_ms: f64) -> i32 {
        if self.finished { return 2; }
        let slice_end = (now() + slice_ms).min(self.hard_deadline);
        let d = self.completed_depth + 1;
        if d > self.max_depth { self.finished = true; return 2; }
        self.deadline = slice_end;
        self.stop = false;
        let done = self.iterate(d);
        if done {
            self.completed_depth = d;
            let s = self.lines[0].score;
            if s.abs() >= MATE_BOUND && MATE - s.abs() <= d { self.finished = true; return 2; }
            if self.root_moves.len() == 1 && d >= 3 { self.finished = true; return 2; }
            if self.board.walls_left == [0, 0] && d >= 2 { self.finished = true; return 2; } // exact race
            if now() >= self.hard_deadline || d >= self.max_depth || (self.max_nodes > 0 && self.nodes >= self.max_nodes) { self.finished = true; return 2; }
            return 1;
        }
        if now() >= self.hard_deadline - 0.25 || (self.max_nodes > 0 && self.nodes >= self.max_nodes) { self.finished = true; return 2; }
        0
    }

    pub fn stop_search(&mut self) { self.finished = true; }

    /// Lazy SMP: `threads` searchers share the transposition table; helpers search the same root with
    /// staggered depths and only fill the table, the main thread's result is returned.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn think_smp(&mut self, threads: usize, max_depth: i32, time_ms: f64) -> Line {
        let nh = threads.max(1) - 1;
        while self.helpers.len() < nh { self.helpers.push(Searcher::with_tt(self.tt.clone())); }
        self.start(max_depth, time_ms, 1);
        if nh == 0 || self.finished {
            while self.step(1e9) != 2 {}
            self.smp_nodes = self.nodes;
            return self.lines.first().cloned().unwrap_or(Line { mv: NO_MOVE, score: 0, pv: vec![] });
        }
        let stop = Arc::new(AtomicBool::new(false));
        let mut hs = std::mem::take(&mut self.helpers);
        for (i, h) in hs[..nh].iter_mut().enumerate() {
            h.board = self.board.clone();
            h.params = self.params;
            h.lmr = self.lmr; h.filter_walls = self.filter_walls; h.threat_ext = self.threat_ext; h.lmr_mode = self.lmr_mode;
            h.max_nodes = 0;
            h.helper_id = i + 1;
            h.smp_skip = self.smp_skip;
            h.shared_stop = Some(stop.clone());
            h.start(max_depth, time_ms, 1);
            h.gen = self.gen;
        }
        std::thread::scope(|sc| {
            for h in hs[..nh].iter_mut() { sc.spawn(move || h.run_helper()); }
            while self.step(1e9) != 2 {}
            stop.store(true, Relaxed);
        });
        self.smp_nodes = self.nodes + hs[..nh].iter().map(|h| h.nodes).sum::<u64>();
        if std::env::var("SMPDBG").is_ok() { eprintln!("smp main d{} helpers {:?}", self.completed_depth, hs[..nh].iter().map(|h| h.completed_depth).collect::<Vec<_>>()); }
        // best-thread selection: a helper that completed a deeper iteration (and is not much worse) gives the answer
        if self.smp_vote {
            let mut bi: Option<usize> = None;
            for (i, h) in hs[..nh].iter().enumerate() {
                if h.lines.is_empty() || h.completed_depth <= self.completed_depth { continue; }
                if bi.map_or(true, |b: usize| h.completed_depth > hs[b].completed_depth) { bi = Some(i); }
            }
            if let Some(b) = bi { self.lines = hs[b].lines.clone(); self.completed_depth = hs[b].completed_depth; }
        }
        self.helpers = hs;
        self.lines.first().cloned().unwrap_or(Line { mv: NO_MOVE, score: 0, pv: vec![] })
    }

    /// Table generation (all threads sharing a table must use the same one) and helper index (0 = main).
    pub fn gen(&self) -> u8 { self.gen }
    pub fn set_gen(&mut self, g: u8) { self.gen = g; }
    pub fn set_helper(&mut self, id: usize) { self.helper_id = id; }

    /// Time-sliced helper search (browser workers): staggered iterative deepening that only fills the
    /// shared table. Returns 0 = running, 1 = iteration completed, 2 = finished.
    pub fn helper_step(&mut self, slice_ms: f64) -> i32 {
        if self.finished { return 2; }
        self.deadline = (now() + slice_ms).min(self.hard_deadline);
        let d = self.helper_depth();
        if d > self.max_depth { self.finished = true; return 2; }
        self.stop = false;
        if self.iterate(d) { self.completed_depth = d; return 1; }
        if now() >= self.hard_deadline - 0.25 { self.finished = true; return 2; }
        0
    }

    /// Next iteration depth of a helper thread: Stockfish-style skip pattern so threads are spread over depths.
    fn helper_depth(&self) -> i32 {
        const SKIP_SIZE: [i32; 20] = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
        const SKIP_PHASE: [i32; 20] = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7];
        let i = (self.helper_id - 1) % 20;
        let mut d = self.completed_depth + 1;
        if self.smp_skip { while ((d + SKIP_PHASE[i]) / SKIP_SIZE[i]) % 2 != 0 { d += 1; } }
        else { d += (self.helper_id & 1) as i32; }
        d
    }

    fn run_helper(&mut self) {
        if self.finished { return; }
        self.deadline = self.hard_deadline;
        loop {
            let d = self.helper_depth();
            if d > self.max_depth { break; }
            self.stop = false;
            if !self.iterate(d) { break; }
            self.completed_depth = d;
        }
    }

    /// Convenience: blocking search (used by the CLI and tests).
    pub fn think(&mut self, max_depth: i32, time_ms: f64, multipv: usize) -> Line {
        self.start(max_depth, time_ms, multipv);
        while self.step(1e9) != 2 {}
        self.lines.first().cloned().unwrap_or(Line { mv: NO_MOVE, score: 0, pv: vec![] })
    }
}
