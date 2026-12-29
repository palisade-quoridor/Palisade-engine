//! Small convolutional policy+value network (C plan): distilled from the Claustrophobia (MIT) teacher, runs on the
//! CPU (native and WASM/SIMD). Input: the teacher's 20 planes (encoded by the vendored Claustrophobia encoder,
//! canonical side-to-move frame). Output: 209 policy logits (canonical frame) + value in [-1, 1] for the side to move.
//! Weights: "QCN1" files written by tools/nn/train_student.py (batch-norm folded in).

use crate::board::Board;

pub const PLANES: usize = 20;
pub const INPUT_LEN: usize = PLANES * 81;

pub struct Cnn {
    pub blocks: usize,
    pub ch: usize,
    pub vh: usize,
    stem: (Vec<f32>, Vec<f32>),           // [9][20][ch], [ch]
    tower: Vec<[(Vec<f32>, Vec<f32>); 2]>, // [9][ch][ch], [ch]
    pc: (Vec<f32>, Vec<f32>),             // [ch][8], [8]
    po: (Vec<f32>, Vec<f32>),             // [8][3], [3]
    vc: (Vec<f32>, Vec<f32>),             // [ch][4], [4]
    fc1: (Vec<f32>, Vec<f32>),            // [vh][324], [vh]
    fc2: (Vec<f32>, f32),                 // [vh], 1
}

/// Scratch buffers for one forward pass (one per thread).
pub struct CnnScratch { a: Vec<f32>, b: Vec<f32>, t: Vec<f32> }

struct Rd<'a> { d: &'a [u8], p: usize }
impl<'a> Rd<'a> {
    fn u32(&mut self) -> Option<u32> { let v = u32::from_le_bytes(self.d.get(self.p..self.p + 4)?.try_into().ok()?); self.p += 4; Some(v) }
    fn f32s(&mut self, n: usize) -> Option<Vec<f32>> {
        let s = self.d.get(self.p..self.p + 4 * n)?; self.p += 4 * n;
        Some(s.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

/// PyTorch conv weight [co][ci][3][3] -> [k][ci][co].
fn repack3(w: &[f32], ci: usize, co: usize) -> Vec<f32> {
    let mut o = vec![0f32; 9 * ci * co];
    for c_o in 0..co { for c_i in 0..ci { for k in 0..9 { o[(k * ci + c_i) * co + c_o] = w[(c_o * ci + c_i) * 9 + k]; } } }
    o
}
/// PyTorch 1x1 conv weight [co][ci] -> [ci][co].
fn repack1(w: &[f32], ci: usize, co: usize) -> Vec<f32> {
    let mut o = vec![0f32; ci * co];
    for c_o in 0..co { for c_i in 0..ci { o[c_i * co + c_o] = w[c_o * ci + c_i]; } }
    o
}

impl Cnn {
    pub fn from_bytes(d: &[u8]) -> Option<Cnn> {
        if d.get(0..4)? != b"QCN1" { return None; }
        let mut r = Rd { d, p: 4 };
        let (blocks, ch, vh) = (r.u32()? as usize, r.u32()? as usize, r.u32()? as usize);
        if ch == 0 || ch > 512 || blocks > 64 || vh == 0 || vh > 1024 { return None; }
        let stem = (repack3(&r.f32s(ch * PLANES * 9)?, PLANES, ch), r.f32s(ch)?);
        let mut tower = Vec::new();
        for _ in 0..blocks {
            let c1 = (repack3(&r.f32s(ch * ch * 9)?, ch, ch), r.f32s(ch)?);
            let c2 = (repack3(&r.f32s(ch * ch * 9)?, ch, ch), r.f32s(ch)?);
            tower.push([c1, c2]);
        }
        let pc = (repack1(&r.f32s(8 * ch)?, ch, 8), r.f32s(8)?);
        let po = (repack1(&r.f32s(3 * 8)?, 8, 3), r.f32s(3)?);
        let vc = (repack1(&r.f32s(4 * ch)?, ch, 4), r.f32s(4)?);
        let fc1 = (r.f32s(vh * 324)?, r.f32s(vh)?);
        let fc2 = (r.f32s(vh)?, r.f32s(1)?[0]);
        if r.p != d.len() { return None; }
        Some(Cnn { blocks, ch, vh, stem, tower, pc, po, vc, fc1, fc2 })
    }

    pub fn scratch(&self) -> CnnScratch {
        let n = 81 * self.ch.max(PLANES);
        CnnScratch { a: vec![0.0; n], b: vec![0.0; n], t: vec![0.0; n] }
    }

    /// Multiply-accumulates per forward pass (for benchmarks).
    pub fn macs(&self) -> usize { 81 * 9 * (PLANES * self.ch + 2 * self.blocks * self.ch * self.ch) + 81 * self.ch * 12 + 324 * self.vh }

    /// `input`: 20 planes CHW (as the teacher's encoder writes them). Returns value; fills `pol`.
    pub fn forward(&self, input: &[f32], s: &mut CnnScratch, pol: &mut [f32; 209]) -> f32 {
        let ch = self.ch;
        // CHW -> HWC
        for c in 0..PLANES { for p in 0..81 { s.t[p * PLANES + c] = input[c * 81 + p]; } }
        conv3x3(&s.t, PLANES, &mut s.a, ch, &self.stem.0, &self.stem.1, None);
        for blk in &self.tower {
            conv3x3(&s.a, ch, &mut s.b, ch, &blk[0].0, &blk[0].1, None);
            conv3x3(&s.b, ch, &mut s.t, ch, &blk[1].0, &blk[1].1, Some(&s.a));
            std::mem::swap(&mut s.a, &mut s.t);
        }
        let h = &s.a;
        // policy head
        let mut ph = [0f32; 81 * 8];
        conv1x1(h, ch, &mut ph, 8, &self.pc.0, &self.pc.1, true);
        let mut po = [0f32; 81 * 3];
        conv1x1(&ph, 8, &mut po, 3, &self.po.0, &self.po.1, false);
        for p in 0..81 { pol[p] = po[p * 3]; }
        for r in 0..8 { for c in 0..8 { pol[81 + r * 8 + c] = po[(r * 9 + c) * 3 + 1]; pol[145 + r * 8 + c] = po[(r * 9 + c) * 3 + 2]; } }
        // value head (flatten order = PyTorch CHW: index c*81 + p)
        let mut vh4 = [0f32; 81 * 4];
        conv1x1(h, ch, &mut vh4, 4, &self.vc.0, &self.vc.1, true);
        let mut flat = [0f32; 324];
        for p in 0..81 { for c in 0..4 { flat[c * 81 + p] = vh4[p * 4 + c]; } }
        let mut acc = self.fc2.1;
        for j in 0..self.vh {
            let w = &self.fc1.0[j * 324..j * 324 + 324];
            let mut z = self.fc1.1[j];
            for i in 0..324 { z += w[i] * flat[i]; }
            if z > 0.0 { acc += z * self.fc2.0[j]; }
        }
        acc.tanh()
    }
}

/// 3x3 same-padding convolution, HWC layout, ReLU after (optional residual added before the ReLU).
fn conv3x3(inp: &[f32], cin: usize, out: &mut [f32], cout: usize, w: &[f32], b: &[f32], res: Option<&[f32]>) {
    if cout % 32 == 0 { return conv3x3_blk(inp, cin, out, cout, w, b, res); }
    let mut acc = [0f32; 512];
    for p in 0..81 {
        let (r, c) = ((p / 9) as i32, (p % 9) as i32);
        let acc = &mut acc[..cout];
        acc.copy_from_slice(&b[..cout]);
        for k in 0..9 {
            let (rr, cc) = (r + k as i32 / 3 - 1, c + k as i32 % 3 - 1);
            if !(0..9).contains(&rr) || !(0..9).contains(&cc) { continue; }
            let q = (rr * 9 + cc) as usize;
            let x = &inp[q * cin..q * cin + cin];
            let wk = &w[k * cin * cout..(k + 1) * cin * cout];
            for ci in 0..cin {
                let xv = x[ci];
                if xv == 0.0 { continue; }
                let wr = &wk[ci * cout..ci * cout + cout];
                for co in 0..cout { acc[co] += xv * wr[co]; }
            }
        }
        let o = &mut out[p * cout..p * cout + cout];
        match res {
            Some(rs) => { let rr = &rs[p * cout..p * cout + cout]; for co in 0..cout { o[co] = (acc[co] + rr[co]).max(0.0); } }
            None => { for co in 0..cout { o[co] = acc[co].max(0.0); } }
        }
    }
}

/// WASM SIMD kernel: zero-padded 11x11 input, two board squares x 16 output channels per register block
/// (each weight vector is loaded once for both squares).
#[cfg(target_arch = "wasm32")]
#[allow(dead_code)]
fn conv3x3_pair(inp: &[f32], cin: usize, out: &mut [f32], cout: usize, w: &[f32], b: &[f32], res: Option<&[f32]>) {
    use core::arch::wasm32::*;
    let mut pad = vec![0f32; 121 * cin];
    for p in 0..81 { let q = (p / 9 + 1) * 11 + p % 9 + 1; pad[q * cin..q * cin + cin].copy_from_slice(&inp[p * cin..p * cin + cin]); }
    let qof = |p: usize| (p / 9 + 1) * 11 + p % 9 + 1;
    const OFF: [isize; 9] = [-12, -11, -10, -1, 0, 1, 10, 11, 12];
    let z = f32x4_splat(0.0);
    let mut p = 0;
    while p < 81 {
        let p1 = if p + 1 < 81 { p + 1 } else { p };
        let (q0, q1) = (qof(p) as isize, qof(p1) as isize);
        for cb in (0..cout).step_by(16) {
            unsafe {
                let bp = b.as_ptr().add(cb) as *const v128;
                let mut a0 = [v128_load(bp), v128_load(bp.add(1)), v128_load(bp.add(2)), v128_load(bp.add(3))];
                let mut a1 = a0;
                for k in 0..9 {
                    let x0 = pad.as_ptr().offset((q0 + OFF[k]) * cin as isize);
                    let x1 = pad.as_ptr().offset((q1 + OFF[k]) * cin as isize);
                    let wb = w.as_ptr().add(k * cin * cout + cb);
                    for ci in 0..cin {
                        let (s0, s1) = (*x0.add(ci), *x1.add(ci));
                        if s0 == 0.0 && s1 == 0.0 { continue; }
                        let wp = wb.add(ci * cout) as *const v128;
                        let (w0, w1, w2, w3) = (v128_load(wp), v128_load(wp.add(1)), v128_load(wp.add(2)), v128_load(wp.add(3)));
                        let (v0, v1) = (f32x4_splat(s0), f32x4_splat(s1));
                        a0[0] = f32x4_add(a0[0], f32x4_mul(v0, w0)); a0[1] = f32x4_add(a0[1], f32x4_mul(v0, w1));
                        a0[2] = f32x4_add(a0[2], f32x4_mul(v0, w2)); a0[3] = f32x4_add(a0[3], f32x4_mul(v0, w3));
                        a1[0] = f32x4_add(a1[0], f32x4_mul(v1, w0)); a1[1] = f32x4_add(a1[1], f32x4_mul(v1, w1));
                        a1[2] = f32x4_add(a1[2], f32x4_mul(v1, w2)); a1[3] = f32x4_add(a1[3], f32x4_mul(v1, w3));
                    }
                }
                for (pp, a) in [(p, &a0), (p1, &a1)] {
                    let op = out.as_mut_ptr().add(pp * cout + cb) as *mut v128;
                    match res {
                        Some(rs) => { let rp = rs.as_ptr().add(pp * cout + cb) as *const v128; for j in 0..4 { v128_store(op.add(j), f32x4_max(f32x4_add(a[j], v128_load(rp.add(j))), z)); } }
                        None => { for j in 0..4 { v128_store(op.add(j), f32x4_max(a[j], z)); } }
                    }
                }
            }
        }
        p += 2;
    }
}

/// Register-blocked variant: 32 output channels stay in SIMD registers across the whole 3x3xCin reduction.
fn conv3x3_blk(inp: &[f32], cin: usize, out: &mut [f32], cout: usize, w: &[f32], b: &[f32], res: Option<&[f32]>) {
    const K: usize = 32;
    let mut nb = [(0usize, 0usize); 9]; // (input offset, weight offset) of in-board neighbours
    for p in 0..81 {
        let (r, c) = ((p / 9) as i32, (p % 9) as i32);
        let mut nn = 0;
        for k in 0..9 {
            let (rr, cc) = (r + k as i32 / 3 - 1, c + k as i32 % 3 - 1);
            if !(0..9).contains(&rr) || !(0..9).contains(&cc) { continue; }
            nb[nn] = ((rr * 9 + cc) as usize * cin, k * cin * cout); nn += 1;
        }
        #[cfg(target_arch = "wasm32")]
        {
            use core::arch::wasm32::*;
            for cb in (0..cout).step_by(K) {
                unsafe {
                    let bp = b.as_ptr().add(cb) as *const v128;
                    let mut a: [v128; 8] = [v128_load(bp), v128_load(bp.add(1)), v128_load(bp.add(2)), v128_load(bp.add(3)),
                        v128_load(bp.add(4)), v128_load(bp.add(5)), v128_load(bp.add(6)), v128_load(bp.add(7))];
                    for &(xo, wo) in &nb[..nn] {
                        let x = inp.as_ptr().add(xo);
                        let wbase = w.as_ptr().add(wo + cb);
                        for ci in 0..cin {
                            let xv = *x.add(ci);
                            if xv == 0.0 { continue; }
                            let xs = f32x4_splat(xv);
                            let wp = wbase.add(ci * cout) as *const v128;
                            for j in 0..8 { a[j] = f32x4_add(a[j], f32x4_mul(xs, v128_load(wp.add(j)))); }
                        }
                    }
                    let op = out.as_mut_ptr().add(p * cout + cb) as *mut v128;
                    let z = f32x4_splat(0.0);
                    match res {
                        Some(rs) => { let rp = rs.as_ptr().add(p * cout + cb) as *const v128; for j in 0..8 { v128_store(op.add(j), f32x4_max(f32x4_add(a[j], v128_load(rp.add(j))), z)); } }
                        None => { for j in 0..8 { v128_store(op.add(j), f32x4_max(a[j], z)); } }
                    }
                }
            }
            continue;
        }
        #[allow(unreachable_code)]
        for cb in (0..cout).step_by(K) {
            let mut acc = [0f32; K];
            acc.copy_from_slice(&b[cb..cb + K]);
            for &(xo, wo) in &nb[..nn] {
                let x = &inp[xo..xo + cin];
                for ci in 0..cin {
                    let xv = x[ci];
                    if xv == 0.0 { continue; }
                    let wr: &[f32; K] = (&w[wo + ci * cout + cb..wo + ci * cout + cb + K]).try_into().unwrap();
                    for j in 0..K { acc[j] += xv * wr[j]; }
                }
            }
            let o = &mut out[p * cout + cb..p * cout + cb + K];
            match res {
                Some(rs) => { let rr = &rs[p * cout + cb..p * cout + cb + K]; for j in 0..K { o[j] = (acc[j] + rr[j]).max(0.0); } }
                None => { for j in 0..K { o[j] = acc[j].max(0.0); } }
            }
        }
    }
}

fn conv1x1(inp: &[f32], cin: usize, out: &mut [f32], cout: usize, w: &[f32], b: &[f32], relu: bool) {
    for p in 0..81 {
        let o = &mut out[p * cout..p * cout + cout];
        o.copy_from_slice(&b[..cout]);
        let x = &inp[p * cin..p * cin + cin];
        for ci in 0..cin {
            let xv = x[ci];
            if xv == 0.0 { continue; }
            let wr = &w[ci * cout..ci * cout + cout];
            for co in 0..cout { o[co] += xv * wr[co]; }
        }
        if relu { for v in o.iter_mut() { *v = v.max(0.0); } }
    }
}

/// The teacher's 20 input planes for `b` (vendored Claustrophobia encoder, MIT).
pub fn encode(b: &Board, out: &mut [f32]) {
    let mut s = quoridor::GameState::with_pawns(b.pawn[0], b.pawn[1], b.stm);
    for slot in 0..64 {
        if b.hw >> slot & 1 == 1 { s.setup_wall(slot, true); }
        if b.vw >> slot & 1 == 1 { s.setup_wall(slot, false); }
    }
    s.walls_left = b.walls_left;
    quoridor::encode20_into(&s, out);
}

/// MCTS evaluator running the CNN on the CPU (native: `threads` OS threads split each batch).
pub struct CnnEval { pub net: std::sync::Arc<Cnn>, pub threads: usize }

impl crate::mcts::Evaluator for CnnEval {
    fn eval(&mut self, boards: &[Board]) -> Vec<([f32; 209], f32)> {
        let mut res = vec![([0f32; 209], 0f32); boards.len()];
        let run = |bs: &[Board], rs: &mut [([f32; 209], f32)], net: &Cnn| {
            let mut sc = net.scratch();
            let mut x = vec![0f32; INPUT_LEN];
            for (b, r) in bs.iter().zip(rs.iter_mut()) { encode(b, &mut x); r.1 = net.forward(&x, &mut sc, &mut r.0); }
        };
        #[cfg(not(target_arch = "wasm32"))]
        if self.threads > 1 && boards.len() > 1 {
            let per = (boards.len() + self.threads - 1) / self.threads;
            let net = &*self.net;
            std::thread::scope(|sc| {
                for (bs, rs) in boards.chunks(per).zip(res.chunks_mut(per)) { sc.spawn(move || run(bs, rs, net)); }
            });
            return res;
        }
        run(boards, &mut res, &self.net);
        res
    }
}
