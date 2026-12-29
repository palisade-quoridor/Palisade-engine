//! Small neural evaluator in the spirit of Stockfish's NNUE: sparse binary inputs -> one hidden layer
//! (clipped ReLU) -> correction added to the hand-crafted evaluation (HCE).
//!
//! Inputs are taken from the side-to-move's perspective (the board is rotated 180° for player 1, so the
//! side to move always heads for row 8). Active features per position are few (2 pawns, placed walls,
//! walls-in-hand, path lengths, wall gain), so the first layer is computed as a sum of weight columns.
//!
//! The network is trained on self-play results (see qcli `gennn` / `trainnn`): the target is the game
//! result, prediction = sigmoid((hce + net) / K). Everything is local; weights are a plain f32 file.

use crate::board::Board;
use std::sync::OnceLock;

pub const F_MYPAWN: usize = 0;
pub const F_OPPAWN: usize = 81;
pub const F_HWALL: usize = 162;
pub const F_VWALL: usize = 226;
pub const F_MYWL: usize = 290; // 0..10
pub const F_OPWL: usize = 301; // 0..10
pub const F_MYDIST: usize = 312; // 0..20 (clipped)
pub const F_OPDIST: usize = 333; // 0..20
pub const F_MYGAIN: usize = 354; // 0..8: largest path increase one opponent wall could cause me
pub const F_OPGAIN: usize = 363; // 0..8
pub const F_DIFF: usize = 372; // dist difference (op - me) clipped to -10..10
pub const NIN: usize = 393;
pub const MAXACT: usize = 40;

/// Collect the active input indices. `dm`/`dop`: shortest paths (side to move / opponent),
/// `g_me`/`g_op`: wall gains as computed by the HCE (0 when not computed).
pub fn inputs(b: &Board, dm: i32, dop: i32, g_me: i32, g_op: i32, out: &mut [u16; MAXACT]) -> usize {
    let me = b.stm as usize;
    let op = me ^ 1;
    let flip = me == 1;
    let sq = |s: u8| if flip { 80 - s as usize } else { s as usize };
    let wa = |a: usize| if flip { 63 - a } else { a };
    let mut n = 0;
    let mut push = |i: usize, n: &mut usize| { if *n < MAXACT { out[*n] = i as u16; *n += 1; } };
    push(F_MYPAWN + sq(b.pawn[me]), &mut n);
    push(F_OPPAWN + sq(b.pawn[op]), &mut n);
    let mut h = b.hw;
    while h != 0 { let a = h.trailing_zeros() as usize; h &= h - 1; push(F_HWALL + wa(a), &mut n); }
    let mut v = b.vw;
    while v != 0 { let a = v.trailing_zeros() as usize; v &= v - 1; push(F_VWALL + wa(a), &mut n); }
    push(F_MYWL + (b.walls_left[me] as usize).min(10), &mut n);
    push(F_OPWL + (b.walls_left[op] as usize).min(10), &mut n);
    push(F_MYDIST + dm.clamp(0, 20) as usize, &mut n);
    push(F_OPDIST + dop.clamp(0, 20) as usize, &mut n);
    push(F_MYGAIN + g_me.clamp(0, 8) as usize, &mut n);
    push(F_OPGAIN + g_op.clamp(0, 8) as usize, &mut n);
    push(F_DIFF + ((dop - dm).clamp(-10, 10) + 10) as usize, &mut n);
    n
}

/// Feature set 2: set 1 + the squares on ALL shortest paths of each player (side-to-move frame).
pub const F_MYPATH: usize = 393;
pub const F_OPPATH: usize = 474;
pub const NIN2: usize = 555;
pub const MAXACT2: usize = 200;

/// Squares touched by any shortest path of player p (including the pawn square).
pub fn path_squares(b: &Board, p: usize) -> u128 {
    let (pu, pr, d) = b.shortest_dag(p);
    if d <= 0 || d >= 1000 { return 0; }
    let all = (1u128 << 81) - 1;
    (pu | (pu << 9) | pr | (pr << 1) | (1u128 << b.pawn[p])) & all
}

pub fn inputs2(b: &Board, dm: i32, dop: i32, g_me: i32, g_op: i32, out: &mut [u16; MAXACT2]) -> usize {
    let mut a1 = [0u16; MAXACT];
    let mut n = inputs(b, dm, dop, g_me, g_op, &mut a1);
    out[..n].copy_from_slice(&a1[..n]);
    let me = b.stm as usize;
    let flip = me == 1;
    for (base, p) in [(F_MYPATH, me), (F_OPPATH, me ^ 1)] {
        let mut m = path_squares(b, p);
        while m != 0 && n < MAXACT2 {
            let s = m.trailing_zeros() as usize; m &= m - 1;
            out[n] = (base + if flip { 80 - s } else { s }) as u16; n += 1;
        }
    }
    n
}

/// Network: w1[NIN][H], b1[H], w2[H], b2. Output in evaluation units (100 = one step).
#[derive(Clone)]
pub struct Net {
    pub h: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: f32,
}

impl Net {
    pub fn new_random(h: usize, seed: u64) -> Net {
        let mut s = seed | 1;
        let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5 };
        let w1 = (0..NIN * h).map(|_| rnd() * 0.2).collect();
        let b1 = (0..h).map(|_| 0.5 + rnd() * 0.1).collect();
        let w2 = (0..h).map(|_| rnd() * 0.1).collect();
        Net { h, w1, b1, w2, b2: 0.0 }
    }
    /// File format: "QNN1", u32 H, then f32 LE: w1 (NIN*H), b1 (H), w2 (H), b2.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = b"QNN1".to_vec();
        v.extend_from_slice(&(self.h as u32).to_le_bytes());
        for x in self.w1.iter().chain(self.b1.iter()).chain(self.w2.iter()).chain(std::iter::once(&self.b2)) { v.extend_from_slice(&x.to_le_bytes()); }
        v
    }
    pub fn from_bytes(d: &[u8]) -> Option<Net> {
        if d.len() < 8 || &d[0..4] != b"QNN1" { return None; }
        let h = u32::from_le_bytes([d[4], d[5], d[6], d[7]]) as usize;
        let need = 8 + 4 * (NIN * h + 2 * h + 1);
        if d.len() != need || h == 0 || h > 4096 { return None; }
        let f: Vec<f32> = d[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Some(Net { h, w1: f[..NIN * h].to_vec(), b1: f[NIN * h..NIN * h + h].to_vec(), w2: f[NIN * h + h..NIN * h + 2 * h].to_vec(), b2: f[NIN * h + 2 * h] })
    }
    /// Forward pass; `acc` receives the hidden pre-activations (len H).
    #[inline]
    pub fn forward(&self, act: &[u16], acc: &mut [f32]) -> f32 {
        let h = self.h;
        acc[..h].copy_from_slice(&self.b1);
        for &i in act {
            let col = &self.w1[i as usize * h..i as usize * h + h];
            for (a, w) in acc[..h].iter_mut().zip(col) { *a += *w; }
        }
        let mut out = self.b2;
        for (a, w) in acc[..h].iter().zip(&self.w2) { out += a.clamp(0.0, 1.0) * *w; }
        out
    }
}

static NET: OnceLock<Option<Net>> = OnceLock::new();
static NET2: OnceLock<Option<Net>> = OnceLock::new();

/// The shipped network (engine/nets/palisade.qnn, trained with tools/nn/pipeline.sh; teacher: Claustrophobia, MIT).
pub static DEFAULT_NET: &[u8] = include_bytes!("../nets/palisade.qnn");

/// Install a network instead of the shipped one (once per process, before the first evaluation).
pub fn install(bytes: &[u8]) -> bool {
    match Net::from_bytes(bytes) { Some(n) => NET.set(Some(n)).is_ok(), None => false }
}
/// Install the slot-2 network (net-vs-net matches).
pub fn install2(bytes: &[u8]) -> bool {
    match Net::from_bytes(bytes) { Some(n) => NET2.set(Some(n)).is_ok(), None => false }
}
#[inline]
pub fn net() -> Option<&'static Net> { NET.get_or_init(|| Net::from_bytes(DEFAULT_NET)).as_ref() }
#[inline]
pub fn net_slot(k: u8) -> Option<&'static Net> { if k == 2 { NET2.get_or_init(|| Net::from_bytes(DEFAULT_NET)).as_ref() } else { net() } }

thread_local! {
    static ACC: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(vec![0.0; 4096]);
}

/// Network correction for a position (0 when no network is installed).
#[inline]
pub fn correction(slot: u8, b: &Board, dm: i32, dop: i32, g_me: i32, g_op: i32) -> i32 {
    let Some(n) = net_slot(slot) else { return 0 };
    let mut act = [0u16; MAXACT];
    let k = inputs(b, dm, dop, g_me, g_op, &mut act);
    let o = ACC.with(|a| n.forward(&act[..k], &mut a.borrow_mut()));
    o.clamp(-3000.0, 3000.0) as i32
}
