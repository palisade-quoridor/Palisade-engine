//! Quoridor board: bitboard representation, rules, move generation, BFS distances, Zobrist hashing.
//!
//! Coordinates: x = column 0..8, y = row 0..8, square s = y*9 + x.
//! Player 0 starts on row 0 and wins on row 8; player 1 starts on row 8 and wins on row 0.
//! Wall anchors a = y*8 + x (x,y in 0..7).
//!   H wall at (x,y) blocks y <-> y+1 for columns x and x+1.
//!   V wall at (x,y) blocks x <-> x+1 for rows y and y+1.
//! Move codes (shared with JS): 0..80 pawn to square, 81+a H wall, 145+a V wall.

pub const FULL: u128 = (1u128 << 81) - 1;
pub const ROW0: u128 = 0x1FF;
pub const ROW8: u128 = 0x1FFu128 << 72;
pub const COL0: u128 = {
    let mut m = 0u128;
    let mut y = 0;
    while y < 9 { m |= 1u128 << (y * 9); y += 1; }
    m
};
pub const COL8: u128 = COL0 << 8;
pub const H_BASE: u8 = 81;
pub const V_BASE: u8 = 145;
pub const NO_MOVE: u8 = 255;
pub const INF_DIST: i32 = 1000;

/// Up-edge bits blocked by an H wall at anchor a (edge index = lower square).
pub const H_EDGES: [u128; 64] = {
    let mut t = [0u128; 64];
    let mut a = 0;
    while a < 64 { let x = a % 8; let y = a / 8; let s = y * 9 + x; t[a] = (1u128 << s) | (1u128 << (s + 1)); a += 1; }
    t
};
/// Right-edge bits blocked by a V wall at anchor a (edge index = left square).
pub const V_EDGES: [u128; 64] = {
    let mut t = [0u128; 64];
    let mut a = 0;
    while a < 64 { let x = a % 8; let y = a / 8; let s = y * 9 + x; t[a] = (1u128 << s) | (1u128 << (s + 9)); a += 1; }
    t
};
const ANCHOR_COL0: u64 = 0x0101_0101_0101_0101;
const ANCHOR_COL7: u64 = ANCHOR_COL0 << 7;

// ---------------------------------------------------------------- Zobrist
const fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}
const fn zgen<const N: usize>(seed: u64) -> [u64; N] {
    let mut t = [0u64; N];
    let mut i = 0;
    while i < N { t[i] = splitmix(seed.wrapping_mul(1_000_003).wrapping_add(i as u64 * 7919 + 1)); i += 1; }
    t
}
pub static Z_PAWN0: [u64; 81] = zgen::<81>(11);
pub static Z_PAWN1: [u64; 81] = zgen::<81>(23);
pub static Z_H: [u64; 64] = zgen::<64>(37);
pub static Z_V: [u64; 64] = zgen::<64>(41);
pub static Z_WL0: [u64; 32] = zgen::<32>(53);
pub static Z_WL1: [u64; 32] = zgen::<32>(67);
pub const Z_STM: u64 = 0x5bd1e9955bd1e995;

#[inline] pub fn bit(s: u8) -> u128 { 1u128 << s }
#[inline] pub fn lsb(x: u128) -> u8 { x.trailing_zeros() as u8 }

#[derive(Clone, Debug)]
pub struct Board {
    pub pawn: [u8; 2],
    pub walls_left: [u8; 2],
    pub stm: u8,
    pub hw: u64,
    pub vw: u64,
    /// bit s set: moving s -> s+9 is impossible (H wall or top row)
    pub ub: u128,
    /// bit s set: moving s -> s+1 is impossible (V wall or right column)
    pub rb: u128,
    pub hash: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Undo { pub mv: u8, pub from: u8 }

impl Default for Board { fn default() -> Self { Board::new(10, 10) } }

impl Board {
    pub fn new(w0: u8, w1: u8) -> Board {
        let mut b = Board { pawn: [4, 76], walls_left: [w0, w1], stm: 0, hw: 0, vw: 0, ub: ROW8, rb: COL8, hash: 0 };
        b.hash = b.compute_hash();
        b
    }

    pub fn from_parts(p0: u8, p1: u8, w0: u8, w1: u8, stm: u8, hw: u64, vw: u64) -> Board {
        let mut b = Board { pawn: [p0, p1], walls_left: [w0.min(31), w1.min(31)], stm: stm & 1, hw, vw, ub: ROW8, rb: COL8, hash: 0 };
        for a in 0..64u8 {
            if hw >> a & 1 == 1 { b.ub |= H_EDGES[a as usize]; }
            if vw >> a & 1 == 1 { b.rb |= V_EDGES[a as usize]; }
        }
        b.hash = b.compute_hash();
        b
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = Z_PAWN0[self.pawn[0] as usize] ^ Z_PAWN1[self.pawn[1] as usize]
            ^ Z_WL0[self.walls_left[0] as usize] ^ Z_WL1[self.walls_left[1] as usize];
        for a in 0..64 {
            if self.hw >> a & 1 == 1 { h ^= Z_H[a]; }
            if self.vw >> a & 1 == 1 { h ^= Z_V[a]; }
        }
        if self.stm == 1 { h ^= Z_STM; }
        h
    }

    #[inline] pub fn db(&self) -> u128 { ((self.ub << 9) & FULL) | ROW0 }
    #[inline] pub fn lb(&self) -> u128 { ((self.rb << 1) | COL0) & FULL }
    #[inline] pub fn goal_mask(p: usize) -> u128 { if p == 0 { ROW8 } else { ROW0 } }
    #[inline] pub fn on_goal(&self, p: usize) -> bool { bit(self.pawn[p]) & Board::goal_mask(p) != 0 }

    #[inline]
    pub fn expand(&self, s: u128, db: u128, lb: u128) -> u128 {
        ((s & !self.ub) << 9) | ((s & !db) >> 9) | ((s & !self.rb) << 1) | ((s & !lb) >> 1)
    }

    /// Shortest path length to the goal row (pawns ignored). INF_DIST if unreachable.
    pub fn dist(&self, p: usize) -> i32 {
        let goal = Board::goal_mask(p);
        let start = bit(self.pawn[p]);
        if start & goal != 0 { return 0; }
        let (db, lb) = (self.db(), self.lb());
        let (mut seen, mut fr, mut d) = (start, start, 0);
        loop {
            let nb = self.expand(fr, db, lb) & !seen;
            if nb == 0 { return INF_DIST; }
            d += 1;
            if nb & goal != 0 { return d; }
            seen |= nb;
            fr = nb;
        }
    }

    #[inline] pub fn reachable(&self, p: usize) -> bool { self.dist(p) < INF_DIST }

    /// Forward layers from the pawn (F[k] = squares at exact distance k), returns D (distance to goal) or INF.
    pub fn layers_from_pawn(&self, p: usize, f: &mut [u128; 82]) -> i32 {
        let goal = Board::goal_mask(p);
        let start = bit(self.pawn[p]);
        f[0] = start;
        if start & goal != 0 { return 0; }
        let (db, lb) = (self.db(), self.lb());
        let (mut seen, mut d) = (start, 0usize);
        loop {
            let nb = self.expand(f[d], db, lb) & !seen;
            if nb == 0 { return INF_DIST; }
            d += 1;
            f[d] = nb;
            if nb & goal != 0 { return d as i32; }
            seen |= nb;
        }
    }

    /// Backward layers from the goal row up to `max` (B[k] = squares at exact distance k from goal).
    pub fn layers_from_goal(&self, p: usize, bl: &mut [u128; 82], max: usize) -> usize {
        let goal = Board::goal_mask(p);
        bl[0] = goal;
        let (db, lb) = (self.db(), self.lb());
        let mut seen = goal;
        let mut k = 0usize;
        while k < max {
            let nb = self.expand(bl[k], db, lb) & !seen;
            if nb == 0 { break; }
            k += 1;
            bl[k] = nb;
            seen |= nb;
        }
        k
    }

    /// Distance-to-goal for every square (255 = unreachable).
    pub fn dist_map(&self, p: usize, out: &mut [u8; 81]) {
        let mut bl = [0u128; 82];
        let n = self.layers_from_goal(p, &mut bl, 81);
        out.fill(255);
        for (k, layer) in bl.iter().enumerate().take(n + 1) {
            let mut m = *layer;
            while m != 0 { let s = lsb(m); out[s as usize] = k as u8; m &= m - 1; }
        }
    }

    /// Edges of ALL shortest paths of player p (up-edge mask, right-edge mask) and the distance.
    pub fn shortest_dag(&self, p: usize) -> (u128, u128, i32) {
        let mut f = [0u128; 82];
        let d = self.layers_from_pawn(p, &mut f);
        if d == 0 || d >= INF_DIST { return (0, 0, d); }
        let mut bl = [0u128; 82];
        self.layers_from_goal(p, &mut bl, d as usize);
        let (db, lb) = (self.db(), self.lb());
        let (mut pu, mut pr) = (0u128, 0u128);
        let du = d as usize;
        for k in 0..du {
            let a = f[k] & bl[du - k];
            let n = f[k + 1] & bl[du - k - 1];
            pu |= (a & !self.ub) & (n >> 9);
            pu |= ((a & !db) >> 9) & n;
            pr |= (a & !self.rb) & (n >> 1);
            pr |= ((a & !lb) >> 1) & n;
        }
        (pu, pr, d)
    }

    /// Edges of ONE shortest path (cheaper connectivity filter).
    pub fn one_path(&self, p: usize) -> (u128, u128) {
        let mut f = [0u128; 82];
        let d = self.layers_from_pawn(p, &mut f);
        if d == 0 || d >= INF_DIST { return (0, 0); }
        let mut bl = [0u128; 82];
        self.layers_from_goal(p, &mut bl, d as usize);
        let du = d as usize;
        let (mut pu, mut pr) = (0u128, 0u128);
        let mut cur = self.pawn[p];
        let db = self.db();
        let lb = self.lb();
        for k in 0..du {
            let nxt = f[k + 1] & bl[du - k - 1];
            let c = bit(cur);
            let s = cur as i32;
            if c & self.ub == 0 && nxt & bit((s + 9) as u8) != 0 { pu |= c; cur = (s + 9) as u8; }
            else if c & db == 0 && s >= 9 && nxt & bit((s - 9) as u8) != 0 { pu |= bit((s - 9) as u8); cur = (s - 9) as u8; }
            else if c & self.rb == 0 && nxt & bit((s + 1) as u8) != 0 { pr |= c; cur = (s + 1) as u8; }
            else if c & lb == 0 && s >= 1 && nxt & bit((s - 1) as u8) != 0 { pr |= bit((s - 1) as u8); cur = (s - 1) as u8; }
            else { break; }
        }
        (pu, pr)
    }

    // ------------------------------------------------------------ pawn moves
    #[inline] fn can(&self, s: u8, dir: usize, db: u128, lb: u128) -> bool {
        let b = bit(s);
        match dir { 0 => b & self.ub == 0, 1 => b & db == 0, 2 => b & lb == 0, _ => b & self.rb == 0 }
    }
    #[inline] fn step(s: u8, dir: usize) -> u8 { match dir { 0 => s + 9, 1 => s - 9, 2 => s - 1, _ => s + 1 } }

    /// Pawn moves for player p (targets), with jump rules. Returns count written into out.
    pub fn pawn_moves(&self, p: usize, out: &mut [u8; 8]) -> usize {
        let me = self.pawn[p];
        let op = self.pawn[1 - p];
        let (db, lb) = (self.db(), self.lb());
        let mut n = 0;
        for d in 0..4 {
            if !self.can(me, d, db, lb) { continue; }
            let t = Board::step(me, d);
            if t != op { out[n] = t; n += 1; continue; }
            if self.can(t, d, db, lb) { out[n] = Board::step(t, d); n += 1; continue; }
            let perp = if d < 2 { [2usize, 3] } else { [0usize, 1] };
            for &q in perp.iter() {
                if self.can(t, q, db, lb) {
                    let u = Board::step(t, q);
                    if u != me && !out[..n].contains(&u) { out[n] = u; n += 1; }
                }
            }
        }
        n
    }

    // ------------------------------------------------------------ walls
    /// Anchors where an H wall is geometrically possible (no overlap/crossing).
    #[inline]
    pub fn free_h(&self) -> u64 {
        let hw = self.hw;
        !(hw | ((hw << 1) & !ANCHOR_COL0) | ((hw >> 1) & !ANCHOR_COL7) | self.vw)
    }
    #[inline]
    pub fn free_v(&self) -> u64 {
        let vw = self.vw;
        !(vw | (vw << 8) | (vw >> 8) | self.hw)
    }

    #[inline]
    pub fn place_wall_raw(&mut self, horiz: bool, a: u8) {
        if horiz { self.hw |= 1u64 << a; self.ub |= H_EDGES[a as usize]; } else { self.vw |= 1u64 << a; self.rb |= V_EDGES[a as usize]; }
    }
    #[inline]
    pub fn remove_wall_raw(&mut self, horiz: bool, a: u8) {
        if horiz { self.hw &= !(1u64 << a); self.ub &= !H_EDGES[a as usize]; } else { self.vw &= !(1u64 << a); self.rb &= !V_EDGES[a as usize]; }
    }

    /// Full legality test for a wall given precomputed single-path edge masks of both players.
    #[inline]
    pub fn wall_keeps_paths(&mut self, horiz: bool, a: u8, paths: &[(u128, u128); 2]) -> bool {
        let e = if horiz { H_EDGES[a as usize] } else { V_EDGES[a as usize] };
        let cut0 = if horiz { paths[0].0 & e != 0 } else { paths[0].1 & e != 0 };
        let cut1 = if horiz { paths[1].0 & e != 0 } else { paths[1].1 & e != 0 };
        if !cut0 && !cut1 { return true; }
        self.place_wall_raw(horiz, a);
        let ok = (!cut0 || self.reachable(0)) && (!cut1 || self.reachable(1));
        self.remove_wall_raw(horiz, a);
        ok
    }

    pub fn is_legal_wall(&mut self, horiz: bool, a: u8) -> bool {
        if a >= 64 || self.walls_left[self.stm as usize] == 0 { return false; }
        let free = if horiz { self.free_h() } else { self.free_v() };
        if free >> a & 1 == 0 { return false; }
        let paths = [self.one_path(0), self.one_path(1)];
        self.wall_keeps_paths(horiz, a, &paths)
    }

    /// All legal moves (pawn moves first, then walls).
    pub fn legal_moves(&mut self, out: &mut Vec<u8>) {
        out.clear();
        if self.on_goal(0) || self.on_goal(1) { return; }
        let p = self.stm as usize;
        let mut pm = [0u8; 8];
        let n = self.pawn_moves(p, &mut pm);
        out.extend_from_slice(&pm[..n]);
        if self.walls_left[p] == 0 { return; }
        let paths = [self.one_path(0), self.one_path(1)];
        let (fh, fv) = (self.free_h(), self.free_v());
        for a in 0..64u8 {
            if fh >> a & 1 == 1 && self.wall_keeps_paths(true, a, &paths) { out.push(H_BASE + a); }
            if fv >> a & 1 == 1 && self.wall_keeps_paths(false, a, &paths) { out.push(V_BASE + a); }
        }
    }

    pub fn is_legal(&mut self, m: u8) -> bool {
        if self.on_goal(0) || self.on_goal(1) { return false; }
        if m < 81 { let mut pm = [0u8; 8]; let n = self.pawn_moves(self.stm as usize, &mut pm); return pm[..n].contains(&m); }
        if m < V_BASE { return self.is_legal_wall(true, m - H_BASE); }
        if m < 209 { return self.is_legal_wall(false, m - V_BASE); }
        false
    }

    // ------------------------------------------------------------ make / unmake
    #[inline]
    pub fn make(&mut self, m: u8) -> Undo {
        let p = self.stm as usize;
        let u = Undo { mv: m, from: self.pawn[p] };
        if m < 81 {
            let z = if p == 0 { &Z_PAWN0 } else { &Z_PAWN1 };
            self.hash ^= z[self.pawn[p] as usize] ^ z[m as usize];
            self.pawn[p] = m;
        } else {
            let zw = if p == 0 { &Z_WL0 } else { &Z_WL1 };
            let w = self.walls_left[p] as usize;
            self.hash ^= zw[w] ^ zw[w - 1];
            self.walls_left[p] -= 1;
            if m < V_BASE { let a = m - H_BASE; self.place_wall_raw(true, a); self.hash ^= Z_H[a as usize]; }
            else { let a = m - V_BASE; self.place_wall_raw(false, a); self.hash ^= Z_V[a as usize]; }
        }
        self.stm ^= 1;
        self.hash ^= Z_STM;
        u
    }

    #[inline]
    pub fn unmake(&mut self, u: Undo) {
        self.stm ^= 1;
        self.hash ^= Z_STM;
        let p = self.stm as usize;
        let m = u.mv;
        if m < 81 {
            let z = if p == 0 { &Z_PAWN0 } else { &Z_PAWN1 };
            self.hash ^= z[m as usize] ^ z[u.from as usize];
            self.pawn[p] = u.from;
        } else {
            let zw = if p == 0 { &Z_WL0 } else { &Z_WL1 };
            let w = self.walls_left[p] as usize;
            self.hash ^= zw[w] ^ zw[w + 1];
            self.walls_left[p] += 1;
            if m < V_BASE { let a = m - H_BASE; self.remove_wall_raw(true, a); self.hash ^= Z_H[a as usize]; }
            else { let a = m - V_BASE; self.remove_wall_raw(false, a); self.hash ^= Z_V[a as usize]; }
        }
    }

    pub fn winner(&self) -> i32 { if self.on_goal(0) { 0 } else if self.on_goal(1) { 1 } else { -1 } }
}

pub fn move_to_string(m: u8) -> String {
    let files = b"abcdefghi";
    if m < 81 { return format!("{}{}", files[(m % 9) as usize] as char, m / 9 + 1); }
    if m < V_BASE { let a = m - H_BASE; return format!("{}{}h", files[(a % 8) as usize] as char, a / 8 + 1); }
    if m < 209 { let a = m - V_BASE; return format!("{}{}v", files[(a % 8) as usize] as char, a / 8 + 1); }
    "--".to_string()
}

pub fn parse_move(s: &str) -> Option<u8> {
    let b = s.trim().as_bytes();
    if b.len() < 2 || b.len() > 3 { return None; }
    let x = b[0].wrapping_sub(b'a');
    let y = b[1].wrapping_sub(b'1');
    if x > 8 || y > 8 { return None; }
    if b.len() == 2 { return Some(y * 9 + x); }
    if x > 7 || y > 7 { return None; }
    match b[2] { b'h' => Some(H_BASE + y * 8 + x), b'v' => Some(V_BASE + y * 8 + x), _ => None }
}
