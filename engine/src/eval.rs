//! Static evaluation (side-to-move perspective). Units: 100 = one step of path length.

use crate::board::{Board, INF_DIST};

pub const NPARAMS: usize = 10;
pub const PARAM_NAMES: [&str; NPARAMS] = ["tempo", "wall", "wall_sq", "no_walls_opp", "wall_urgency", "dist_far", "robust", "jump", "gain", "gain_w"];

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub tempo: i32,
    pub wall: i32,
    pub wall_sq: i32,
    pub no_walls_opp: i32,
    pub wall_urgency: i32,
    /// extra weight on the distance difference when both sides are out of walls (race certainty), per step
    pub dist_far: i32,
    /// path robustness: penalty when the own shortest-path DAG has a 1-wide bottleneck near the pawn
    pub robust: i32,
    /// side to move can jump over the adjacent opponent
    pub jump: i32,
    /// wall effectiveness: value per step of the largest path increase one wall of mine can cause the opponent
    /// (only counted while I still have walls); symmetric for the opponent
    pub gain: i32,
    /// additional effectiveness value per wall in hand (up to 4 walls)
    pub gain_w: i32,
    /// add the neural-network correction (crate::nnue) when a network is installed; not tuned by Texel/SPSA
    /// 0: off, 1: network slot 1 (shipped / QNN env), 2: slot 2 (QNN2 env; for net-vs-net matches)
    pub nn: u8,
    /// search features (bit flags, see search.rs SF_*); not tuned by Texel/SPSA
    pub sflags: u32,
}

impl Default for Params {
    fn default() -> Self { Params::tuned() }
}

impl Params {
    /// Version 0 ("old engine"): plain distance difference + linear wall value.
    pub const fn v0() -> Params { Params { tempo: 50, wall: 60, wall_sq: 0, no_walls_opp: 0, wall_urgency: 0, dist_far: 0, robust: 0, jump: 0, gain: 0, gain_w: 0, nn: 0, sflags: 0 } }
    /// sflags 15 = eval cache + reverse futility + null move + late wall pruning (gated 2026-12-05: +137 Elo @100 ms, +96 @400 ms).
    /// Current parameters (+ neural correction, engine/nets/palisade.qnn, gated 2026-12-05: +149 Elo @100 ms, +130 @400 ms).
    /// Hand-crafted part: self-play + Texel tuning, gated (2026-12-04, round 12 of 30x20k; see docs/TESZTRIPORT.md).
    /// Previous (SPSA) set: tempo 50, wall 150, wall_sq -4, no_walls_opp 150, wall_urgency 10, dist_far 20, robust 30, jump 20, gain 0, gain_w 0.
    pub const fn tuned() -> Params { Params { tempo: 44, wall: 198, wall_sq: -21, no_walls_opp: -8, wall_urgency: 17, dist_far: 20, robust: -26, jump: 7, gain: 81, gain_w: 0, nn: 1, sflags: 79 } }
    pub fn get(&self, i: usize) -> i32 { [self.tempo, self.wall, self.wall_sq, self.no_walls_opp, self.wall_urgency, self.dist_far, self.robust, self.jump, self.gain, self.gain_w][i] }
    pub fn set(&mut self, i: usize, v: i32) {
        match i { 0 => self.tempo = v, 1 => self.wall = v, 2 => self.wall_sq = v, 3 => self.no_walls_opp = v, 4 => self.wall_urgency = v, 5 => self.dist_far = v, 6 => self.robust = v, 7 => self.jump = v, 8 => self.gain = v, _ => self.gain_w = v }
    }
}

/// Per-side path information from one layered BFS: distance, bottleneck flag (a 1-square layer within the
/// first 3 steps of the shortest-path DAG) and, if requested, the largest distance increase a single legal
/// wall can cause. A wall raises the distance only if it cuts ALL shortest-path edges between two consecutive
/// layers; a wall blocks at most two adjacent parallel edges, so only layers with <= 2 edges give candidates.
pub fn side_info(b: &Board, p: usize, want_bottleneck: bool, want_gain: bool) -> (i32, bool, i32) {
    let mut f = [0u128; 82];
    let d0 = b.layers_from_pawn(p, &mut f);
    if d0 == 0 || d0 >= INF_DIST || (!want_bottleneck && !want_gain) { return (d0, false, 0); }
    let du = d0 as usize;
    let mut bl = [0u128; 82];
    b.layers_from_goal(p, &mut bl, du);
    let mut bottleneck = false;
    if want_bottleneck && d0 > 1 {
        for k in 1..du.min(4) { if (f[k] & bl[du - k]).count_ones() == 1 { bottleneck = true; break; } }
    }
    if !want_gain { return (d0, bottleneck, 0); }
    let (db, lb) = (b.db(), b.lb());
    let (mut h, mut v) = (0u64, 0u64);
    for k in 0..du {
        let a = f[k] & bl[du - k];
        let n = f[k + 1] & bl[du - k - 1];
        let up = ((a & !b.ub) & (n >> 9)) | (((a & !db) >> 9) & n);
        let rt = ((a & !b.rb) & (n >> 1)) | (((a & !lb) >> 1) & n);
        let (cu, cr) = (up.count_ones(), rt.count_ones());
        if cu + cr > 2 || (cu > 0 && cr > 0) { continue; }
        if cr == 0 {
            let s0 = up.trailing_zeros();
            let (x, y) = (s0 % 9, s0 / 9);
            if y >= 8 { continue; }
            if cu == 1 { if x <= 7 { h |= 1 << (y * 8 + x); } if x >= 1 { h |= 1 << (y * 8 + x - 1); } }
            else if up >> (s0 + 1) & 1 == 1 && x <= 7 { h |= 1 << (y * 8 + x); }
        } else {
            let s0 = rt.trailing_zeros();
            let (x, y) = (s0 % 9, s0 / 9);
            if x >= 8 { continue; }
            if cr == 1 { if y <= 7 { v |= 1 << (y * 8 + x); } if y >= 1 { v |= 1 << ((y - 1) * 8 + x); } }
            else if (rt >> (s0 + 9)) & 1 == 1 && y <= 7 { v |= 1 << (y * 8 + x); }
        }
    }
    h &= b.free_h();
    v &= b.free_v();
    let mut best = 0;
    if h | v != 0 {
        let mut bb = b.clone();
        for (horiz, set) in [(true, h), (false, v)] {
            let mut m = set;
            while m != 0 {
                let a = m.trailing_zeros() as u8; m &= m - 1;
                bb.place_wall_raw(horiz, a);
                let d = bb.dist(p);
                if d < INF_DIST && d - d0 > best && bb.reachable(p ^ 1) { best = d - d0; }
                bb.remove_wall_raw(horiz, a);
            }
        }
    }
    (d0, bottleneck, best.min(100))
}

/// Largest increase of player `p`'s shortest path that a single legal wall can cause.
pub fn wall_gain(b: &Board, p: usize) -> i32 { side_info(b, p, false, true).2 }

thread_local! {
    // (key, dist, bottleneck, gain) by wall configuration + pawn square + player
    static SIDE_CACHE: std::cell::RefCell<Vec<(u64, i16, bool, i8)>> = std::cell::RefCell::new(vec![(0, 0, false, 0); 1 << 18]);
}

#[inline]
fn side_info_cached(b: &Board, p: usize, want_bottleneck: bool, want_gain: bool) -> (i32, bool, i32) {
    if !want_gain { return side_info(b, p, want_bottleneck, false); }
    let mut k = b.hw.wrapping_mul(0x9E3779B97F4A7C15) ^ b.vw.wrapping_mul(0xC2B2AE3D27D4EB4F).rotate_left(29);
    k ^= ((b.pawn[p] as u64) << 1 | p as u64).wrapping_mul(0x165667B19E3779F9);
    k = (k ^ (k >> 29)).wrapping_mul(0xBF58476D1CE4E5B9);
    let key = k ^ (k >> 32) | 1;
    let slot = (key as usize) & ((1 << 18) - 1);
    let hit = SIDE_CACHE.with(|c| { let e = c.borrow()[slot]; if e.0 == key { Some((e.1 as i32, e.2, e.3 as i32)) } else { None } });
    if let Some(v) = hit { return v; }
    let r = side_info(b, p, true, true);
    SIDE_CACHE.with(|c| c.borrow_mut()[slot] = (key, r.0 as i16, r.1, r.2 as i8));
    (r.0, r.1 && want_bottleneck, r.2)
}

pub fn evaluate(b: &Board, p: &Params) -> i32 {
    let (s, dm, dop, g_me, g_op) = eval_parts(b, p);
    if p.nn != 0 { s + crate::nnue::correction(p.nn, b, dm, dop, g_me, g_op) } else { s }
}

/// Hand-crafted evaluation plus the path lengths and wall gains it used (inputs of the neural correction).
pub fn eval_parts(b: &Board, p: &Params) -> (i32, i32, i32, i32, i32) {
    let me = b.stm as usize;
    let op = me ^ 1;
    let wm = b.walls_left[me] as i32;
    let wo = b.walls_left[op] as i32;
    let use_gain = p.gain != 0 || p.gain_w != 0;
    // my path matters for the opponent's walls and vice versa
    let (dm, bn_me, g_me) = side_info_cached(b, me, p.robust != 0 && wo > 0, use_gain && wo > 0);
    let (dop, bn_op, g_op) = side_info_cached(b, op, p.robust != 0 && wm > 0, use_gain && wm > 0);
    let mut s = 100 * (dop - dm) + p.tempo;
    s += p.wall * (wm - wo) + p.wall_sq * (wm * wm - wo * wo) / 4;
    if wo == 0 && wm > 0 { s += p.no_walls_opp; }
    if wm == 0 && wo > 0 { s -= p.no_walls_opp; }
    s += p.wall_urgency * (wm * (12 - dop.min(12)) - wo * (12 - dm.min(12))) / 12;
    if wm == 0 && wo == 0 { s += p.dist_far * (dop - dm); }
    if bn_me { s -= p.robust; }
    if bn_op { s += p.robust; }
    if use_gain {
        if wm > 0 { s += (p.gain + p.gain_w * wm.min(4)) * g_op; }
        if wo > 0 { s -= (p.gain + p.gain_w * wo.min(4)) * g_me; }
    }
    if p.jump != 0 {
        let a = b.pawn[me] as i32;
        let c = b.pawn[op] as i32;
        let adj = (a - c).abs() == 9 || ((a - c).abs() == 1 && a / 9 == c / 9);
        if adj { s += p.jump; }
    }
    let gm = if use_gain && wo > 0 { g_me } else { 0 };
    let go = if use_gain && wm > 0 { g_op } else { 0 };
    (s, dm, dop, gm, go)
}

/// Feature vector of the linear evaluation (side-to-move perspective):
/// evaluate(b, p) == base + sum_i p[i] * f[i] (up to integer rounding). Used by self-play training (Texel tuning).
pub fn features(b: &Board) -> (f64, [f64; NPARAMS]) {
    let me = b.stm as usize;
    let op = me ^ 1;
    let wm = b.walls_left[me] as i32;
    let wo = b.walls_left[op] as i32;
    let (dm, bn_me, g_me) = side_info(b, me, wo > 0, wo > 0);
    let (dop, bn_op, g_op) = side_info(b, op, wm > 0, wm > 0);
    let mut f = [0f64; NPARAMS];
    f[0] = 1.0;
    f[1] = (wm - wo) as f64;
    f[2] = (wm * wm - wo * wo) as f64 / 4.0;
    f[3] = ((wo == 0 && wm > 0) as i32 - (wm == 0 && wo > 0) as i32) as f64;
    f[4] = (wm * (12 - dop.min(12)) - wo * (12 - dm.min(12))) as f64 / 12.0;
    f[5] = if wm == 0 && wo == 0 { (dop - dm) as f64 } else { 0.0 };
    f[6] = (bn_op as i32 - bn_me as i32) as f64;
    let a = b.pawn[me] as i32;
    let c = b.pawn[op] as i32;
    f[7] = ((a - c).abs() == 9 || ((a - c).abs() == 1 && a / 9 == c / 9)) as i32 as f64;
    let gop = if wm > 0 { g_op } else { 0 };
    let gme = if wo > 0 { g_me } else { 0 };
    f[8] = (gop - gme) as f64;
    f[9] = (wm.min(4) * gop - wo.min(4) * gme) as f64;
    (100.0 * (dop - dm) as f64, f)
}
