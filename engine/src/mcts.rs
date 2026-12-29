//! AlphaZero-style PUCT Monte-Carlo tree search with a policy/value network evaluator (batched, virtual loss).
//! Exact results are used where Palisade knows them: finished games and pure races (no walls left: exact race
//! solver). The evaluator is pluggable: an external GPU process (qcli mcts, desktop measurements) or, later,
//! a small convolutional network running inside the engine.

use crate::board::*;
use crate::race::{idx as race_idx, RaceCache};

/// Policy (209 logits in the side-to-move's canonical frame) + value in [-1, 1] for the side to move.
pub trait Evaluator { fn eval(&mut self, boards: &[Board]) -> Vec<([f32; 209], f32)>; }

/// Canonical action index of our move `m` for side to move `stm` (cells/slots rotated 180° for player 1).
#[inline]
pub fn canon_index(m: u8, stm: u8) -> usize {
    let m = m as usize;
    if m < 81 { if stm == 1 { 80 - m } else { m } }
    else if m < V_BASE as usize { let s = m - H_BASE as usize; H_BASE as usize + if stm == 1 { 63 - s } else { s } }
    else { let s = m - V_BASE as usize; V_BASE as usize + if stm == 1 { 63 - s } else { s } }
}

#[derive(Clone, Copy)]
struct Edge { mv: u8, prior: f32, n: u32, w: f64, child: u32 } // w: f64, because an f32 sum would stop growing at 2^24
struct Node { first: u32, len: u16, expanded: bool, terminal: Option<f32>, v: f32 }

pub struct Mcts {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    pub c_puct: f32,
    pub fpu: f32,
    /// policy softmax temperature (> 1: flatter priors, wider search)
    pub ptemp: f32,
    pub batch: usize,
    race: RaceCache,
    pub visits: u32,
    root: Board,
    root_v: f32,
    /// keep the searched subtree between moves
    pub reuse: bool,
    /// visits inherited from the previous search at the last begin()
    pub reused: u32,
    /// root prior noise weight (0 = off) and its random state
    pub noise: f32,
    pub rng: u64,
}

impl Mcts {
    pub fn new() -> Mcts { Mcts { nodes: Vec::new(), edges: Vec::new(), c_puct: 1.5, fpu: 0.25, ptemp: 1.0, batch: 32, race: RaceCache::default(), visits: 0, root: Board::new(10, 10), root_v: 0.0, reuse: false, reused: 0, noise: 0.0, rng: 0x9E37_79B9_7F4A_7C15 } }

    fn exact(&mut self, b: &Board) -> Option<f32> {
        let w = b.winner();
        if w >= 0 { return Some(if w as u8 == b.stm { 1.0 } else { -1.0 }); }
        if b.walls_left == [0, 0] {
            let v = self.race.get(b.hw, b.vw).vals[race_idx(b.pawn[0] as usize, b.pawn[1] as usize, b.stm as usize)];
            return Some(if v > 0 { 1.0 } else if v < 0 { -1.0 } else { 0.0 });
        }
        None
    }

    fn expand(&mut self, node: usize, b: &mut Board, logits: &[f32; 209]) {
        let mut mv = Vec::new();
        b.legal_moves(&mut mv);
        let mx = mv.iter().map(|&m| logits[canon_index(m, b.stm)]).fold(f32::MIN, f32::max);
        let mut ps: Vec<f32> = mv.iter().map(|&m| ((logits[canon_index(m, b.stm)] - mx) / self.ptemp).exp()).collect();
        let s: f32 = ps.iter().sum();
        for p in ps.iter_mut() { *p /= s; }
        let first = self.edges.len() as u32;
        for (i, &m) in mv.iter().enumerate() { self.edges.push(Edge { mv: m, prior: ps[i], n: 0, w: 0.0, child: 0 }); }
        let nd = &mut self.nodes[node];
        nd.first = first; nd.len = mv.len() as u16; nd.expanded = true;
    }

    fn select(&self, node: usize) -> usize {
        let nd = &self.nodes[node];
        let (f, l) = (nd.first as usize, nd.len as usize);
        let total: u32 = self.edges[f..f + l].iter().map(|e| e.n).sum();
        let sq = (total.max(1) as f32).sqrt();
        // first-play urgency: unvisited children start a bit below the parent's own network value
        // (not the edge average, which virtual losses distort while a batch is being collected)
        let parent_q = nd.v;
        let mut best = f; let mut bv = f32::MIN;
        for i in f..f + l {
            let e = &self.edges[i];
            let q = if e.n > 0 { (e.w / e.n as f64) as f32 } else { parent_q - self.fpu };
            let u = q + self.c_puct * e.prior * sq / (1.0 + e.n as f32);
            if u > bv { bv = u; best = i; }
        }
        best
    }

    /// Search from `root` for at most `max_visits` visits or `time_ms`; returns (best move, root value, visits).
    pub fn search<E: Evaluator + ?Sized>(&mut self, root: &Board, ev: &mut E, max_visits: u32, time_ms: f64) -> (u8, f32, u32) {
        let t_end = crate::search::now() + time_ms;
        if self.begin(root, ev) { self.run(ev, max_visits, t_end); }
        self.result()
    }

    /// Start a new search (root expanded). Returns false when there is nothing to search (0 or 1 legal moves).
    pub fn begin<E: Evaluator + ?Sized>(&mut self, root: &Board, ev: &mut E) -> bool {
        if self.reuse && self.reroot(root) {
            self.root = root.clone();
            self.visits = 0;
            self.reused = self.edges[self.nodes[0].first as usize..][..self.nodes[0].len as usize].iter().map(|e| e.n).sum();
            self.add_root_noise();
            return self.nodes[0].len > 1;
        }
        self.reused = 0;
        self.nodes.clear(); self.edges.clear(); self.visits = 0;
        self.root = root.clone();
        self.nodes.push(Node { first: 0, len: 0, expanded: false, terminal: None, v: 0.0 });
        let mut rb = root.clone();
        let (lg, v) = ev.eval(std::slice::from_ref(&rb))[0];
        self.root_v = v;
        self.expand(0, &mut rb, &lg);
        self.nodes[0].v = v;
        self.add_root_noise();
        self.nodes[0].len > 1
    }


    /// Optional exploration noise on the root priors (variety between games): p = (1-e) p + e * random share.
    fn add_root_noise(&mut self) {
        if self.noise <= 0.0 || self.nodes.is_empty() { return; }
        let (f, l) = (self.nodes[0].first as usize, self.nodes[0].len as usize);
        let mut r: Vec<f32> = (0..l).map(|_| { self.rng ^= self.rng << 13; self.rng ^= self.rng >> 7; self.rng ^= self.rng << 17; let u = ((self.rng >> 11) as f64 / (1u64 << 53) as f64) as f32; -(u.max(1e-9)).ln() }).collect();
        let s: f32 = r.iter().sum();
        for x in r.iter_mut() { *x /= s; }
        for i in 0..l { let e = &mut self.edges[f + i]; e.prior = (1.0 - self.noise) * e.prior + self.noise * r[i]; }
    }

    fn same(a: &Board, b: &Board) -> bool { a.pawn == b.pawn && a.walls_left == b.walls_left && a.stm == b.stm && a.hw == b.hw && a.vw == b.vw }

    /// Tree reuse: if `root` is reachable from the previous root by one or two searched moves, keep that subtree.
    fn reroot(&mut self, root: &Board) -> bool {
        if self.nodes.is_empty() || !self.nodes[0].expanded { return false; }
        let mut target = None;
        if Self::same(&self.root, root) { target = Some(0usize); }
        let (f0, l0) = (self.nodes[0].first as usize, self.nodes[0].len as usize);
        'outer: for i in f0..f0 + l0 {
            if target.is_some() { break; }
            let e = self.edges[i];
            if e.child == 0 { continue; }
            let mut b1 = self.root.clone(); b1.make(e.mv);
            if Self::same(&b1, root) { target = Some(e.child as usize); break; }
            let c = &self.nodes[e.child as usize];
            if !c.expanded { continue; }
            for j in c.first as usize..c.first as usize + c.len as usize {
                let e2 = self.edges[j];
                if e2.child == 0 { continue; }
                let mut b2 = b1.clone(); b2.make(e2.mv);
                if Self::same(&b2, root) { target = Some(e2.child as usize); break 'outer; }
            }
        }
        let t = match target { Some(t) if self.nodes[t].expanded && self.nodes[t].terminal.is_none() => t, _ => return false };
        if t == 0 { return true; }
        // copy the subtree under t into fresh vectors (t becomes node 0)
        let mut nn: Vec<Node> = Vec::with_capacity(self.nodes.len() / 4);
        let mut ne: Vec<Edge> = Vec::with_capacity(self.edges.len() / 4);
        nn.push(Node { first: 0, len: 0, expanded: false, terminal: None, v: 0.0 });
        let mut stack = vec![(t, 0usize)];
        while let Some((old, new)) = stack.pop() {
            let o = &self.nodes[old];
            nn[new].terminal = o.terminal; nn[new].expanded = o.expanded; nn[new].v = o.v;
            if !o.expanded { continue; }
            let (f, l) = (o.first as usize, o.len as usize);
            nn[new].first = ne.len() as u32; nn[new].len = l as u16;
            for i in f..f + l {
                let mut e = self.edges[i];
                if e.child != 0 {
                    nn.push(Node { first: 0, len: 0, expanded: false, terminal: None, v: 0.0 });
                    let ci = nn.len() - 1;
                    stack.push((e.child as usize, ci));
                    e.child = ci as u32;
                }
                ne.push(e);
            }
        }
        self.nodes = nn; self.edges = ne;
        true
    }

    /// Continue the current search until `max_visits` total visits or the clock passes `t_end`.
    pub fn run<E: Evaluator + ?Sized>(&mut self, ev: &mut E, max_visits: u32, t_end: f64) {
        if self.nodes.is_empty() || self.nodes[0].len <= 1 { return; }
        let root = self.root.clone();
        let mut visits = self.visits;
        const VL: u32 = 1;
        while visits < max_visits && crate::search::now() < t_end {
            // collect a batch of leaves (virtual loss keeps the paths apart)
            let mut pending: Vec<(Vec<usize>, usize, Board)> = Vec::new();
            let mut tries = 0;
            while pending.len() < self.batch && tries < self.batch * 2 {
                tries += 1;
                let mut b = root.clone();
                let mut node = 0usize;
                let mut path: Vec<usize> = Vec::new();
                let leaf_value: Option<f32>;
                loop {
                    if let Some(t) = self.nodes[node].terminal { leaf_value = Some(t); break; }
                    if !self.nodes[node].expanded { leaf_value = None; break; }
                    let ei = self.select(node);
                    path.push(ei);
                    self.edges[ei].n += VL; self.edges[ei].w -= VL as f64; // virtual loss
                    b.make(self.edges[ei].mv);
                    if self.edges[ei].child == 0 {
                        let ex = self.exact(&b);
                        self.nodes.push(Node { first: 0, len: 0, expanded: false, terminal: ex, v: 0.0 });
                        self.edges[ei].child = (self.nodes.len() - 1) as u32;
                    }
                    node = self.edges[ei].child as usize;
                }
                match leaf_value {
                    Some(v) => { self.backup(&path, v, true); visits += 1; }
                    None => {
                        if pending.iter().any(|p| p.1 == node) { // same leaf already queued: undo the virtual loss, evaluate what we have
                            for &ei in &path { self.edges[ei].n -= VL; self.edges[ei].w += VL as f64; }
                            if !pending.is_empty() { break; }
                            continue;
                        }
                        pending.push((path, node, b));
                    }
                }
            }
            if pending.is_empty() { continue; }
            let boards: Vec<Board> = pending.iter().map(|p| p.2.clone()).collect();
            let res = ev.eval(&boards);
            for (k, (path, node, mut b)) in pending.into_iter().enumerate() {
                if !self.nodes[node].expanded { self.expand(node, &mut b, &res[k].0); self.nodes[node].v = res[k].1; }
                self.backup(&path, res[k].1, true);
                visits += 1;
            }
        }
        self.visits = visits;
    }

    /// (most visited root move, its value for the side to move, visits so far).
    pub fn result(&self) -> (u8, f32, u32) {
        if self.nodes.is_empty() || self.nodes[0].len == 0 { return (NO_MOVE, 0.0, 0); }
        let nd = &self.nodes[0];
        let (f, l) = (nd.first as usize, nd.len as usize);
        if l == 1 { return (self.edges[f].mv, self.root_v, self.visits.max(1)); }
        let bi = (f..f + l).max_by_key(|&i| self.edges[i].n).unwrap();
        let e = self.edges[bi];
        (e.mv, if e.n > 0 { (e.w / e.n as f64) as f32 } else { 0.0 }, self.visits)
    }

    /// Principal variation: most visited child at each node (up to `max` plies, children with >= 2 visits).
    pub fn pv(&self, max: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut node = 0usize;
        while out.len() < max && node < self.nodes.len() && self.nodes[node].expanded {
            let nd = &self.nodes[node];
            let (f, l) = (nd.first as usize, nd.len as usize);
            if l == 0 { break; }
            let bi = (f..f + l).max_by_key(|&i| self.edges[i].n).unwrap();
            let e = self.edges[bi];
            if e.n < 2 && !out.is_empty() { break; }
            out.push(e.mv);
            if e.child == 0 { break; }
            node = e.child as usize;
        }
        out
    }

    /// Root moves with visit counts and mean values (for display), most visited first.
    pub fn root_stats(&self) -> Vec<(u8, u32, f32)> {
        if self.nodes.is_empty() { return Vec::new(); }
        let nd = &self.nodes[0];
        let (f, l) = (nd.first as usize, nd.len as usize);
        let mut v: Vec<(u8, u32, f32)> = self.edges[f..f + l].iter().map(|e| (e.mv, e.n, if e.n > 0 { (e.w / e.n as f64) as f32 } else { 0.0 })).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v
    }

    /// `v` = value for the side to move at the leaf; edges store values from the parent's (mover's) view.
    fn backup(&mut self, path: &[usize], v: f32, remove_vl: bool) {
        let mut val = -v; // the last edge was chosen by the opponent of the leaf's side to move
        for &ei in path.iter().rev() {
            let e = &mut self.edges[ei];
            if remove_vl { e.n -= 1; e.w += 1.0; }
            e.n += 1; e.w += val as f64;
            val = -val;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn value_stays_exact_after_2_pow_24_visits() {
        let mut m = Mcts::new();
        m.edges.push(Edge { mv: 0, prior: 1.0, n: 1 << 24, w: 16_777_216.0, child: 0 });
        for _ in 0..1 << 22 { m.backup(&[0], -1.0, false); }
        assert_eq!(m.edges[0].w, m.edges[0].n as f64);
    }
}
