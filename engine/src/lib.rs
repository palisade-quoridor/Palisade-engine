//! qengine – Quoridor engine compiled to WebAssembly (no wasm-bindgen; plain C ABI).
//!
//! JS usage (see extension/engine/engine-worker.js):
//!   ptr = q_init(ttLog2)               -> address of the Int32 I/O buffer (IO_LEN entries)
//!   q_set_position(p0,p1,w0,w1,stm,hwLo,hwHi,vwLo,vwHi) -> 1 if valid
//!   q_start(maxDepth, timeMs, multipv); while ((st = q_step(sliceMs)) != 2) {...}  (1 = new iteration)
//!   results in the I/O buffer (layout below)

pub mod board;
pub mod eval;
pub mod nnue;
pub mod race;
pub mod search;
pub mod mcts;
pub mod cnn;

use board::*;
use search::*;
use std::cell::UnsafeCell;

pub const IO_LEN: usize = 512;
// I/O buffer layout (i32):
//  0 status | 1 depth | 2 score | 3 nodes lo | 4 nodes hi | 5 elapsed ms | 6 seldepth | 7 lines K | 8 pv len | 9..41 pv
//  48 + i*16 : line i -> [mv, score, pvlen, pv0..pv12]
//  300.. : scratch for legal move lists etc.
const IO_PV: usize = 9;
const IO_LINES: usize = 48;
const IO_SCRATCH: usize = 300;

struct Global { s: UnsafeCell<Option<Searcher>>, io: UnsafeCell<[i32; IO_LEN]> }
unsafe impl Sync for Global {}
static G: Global = Global { s: UnsafeCell::new(None), io: UnsafeCell::new([0; IO_LEN]) };

#[allow(clippy::mut_from_ref)]
fn eng() -> &'static mut Searcher {
    unsafe {
        let s = &mut *G.s.get();
        if s.is_none() { *s = Some(Searcher::new(20)); }
        s.as_mut().unwrap()
    }
}
fn io() -> &'static mut [i32; IO_LEN] { unsafe { &mut *G.io.get() } }

#[no_mangle]
pub extern "C" fn q_init(tt_log2: u32) -> *const i32 {
    unsafe { *G.s.get() = Some(Searcher::new(tt_log2)); }
    io().as_ptr()
}

/// Engine whose transposition table lives in a JS SharedArrayBuffer (env.tt_get/tt_put/tt_clear),
/// shared by several workers (Lazy SMP in the browser).
#[no_mangle]
pub extern "C" fn q_init_shared(tt_log2: u32) -> *const i32 {
    unsafe { *G.s.get() = Some(Searcher::with_tt(std::sync::Arc::new(SharedTT::new_external(tt_log2)))); }
    io().as_ptr()
}
#[no_mangle]
pub extern "C" fn q_set_helper(id: u32) { eng().set_helper(id as usize); }
#[no_mangle]
pub extern "C" fn q_get_gen() -> u32 { eng().gen() as u32 }
#[no_mangle]
pub extern "C" fn q_set_gen(g: u32) { eng().set_gen(g as u8); }
#[no_mangle]
pub extern "C" fn q_helper_step(slice_ms: f64) -> i32 { let st = eng().helper_step(slice_ms); write_results(st); st }

#[no_mangle]
pub extern "C" fn q_io() -> *const i32 { io().as_ptr() }

#[no_mangle]
pub extern "C" fn q_set_position(p0: u32, p1: u32, w0: u32, w1: u32, stm: u32, hw_lo: u32, hw_hi: u32, vw_lo: u32, vw_hi: u32) -> i32 {
    if p0 > 80 || p1 > 80 || p0 == p1 || w0 > 31 || w1 > 31 { return 0; }
    let hw = (hw_lo as u64) | ((hw_hi as u64) << 32);
    let vw = (vw_lo as u64) | ((vw_hi as u64) << 32);
    let b = Board::from_parts(p0 as u8, p1 as u8, w0 as u8, w1 as u8, stm as u8, hw, vw);
    // validity: no overlapping/crossing walls, both players have a path
    let mut chk = Board::from_parts(p0 as u8, p1 as u8, 0, 0, 0, 0, 0);
    for a in 0..64u8 {
        if hw >> a & 1 == 1 { if chk.free_h() >> a & 1 == 0 { return 0; } chk.place_wall_raw(true, a); }
        if vw >> a & 1 == 1 { if chk.free_v() >> a & 1 == 0 { return 0; } chk.place_wall_raw(false, a); }
    }
    if !b.reachable(0) || !b.reachable(1) { return 0; }
    let e = eng();
    e.board = b;
    e.finished = true;
    1
}

fn write_results(status: i32) {
    let e = eng();
    let io = io();
    io[0] = status;
    io[1] = e.completed_depth;
    let best = e.lines.first();
    io[2] = best.map(|l| l.score).unwrap_or(0);
    io[3] = (e.nodes & 0xffff_ffff) as u32 as i32;
    io[4] = (e.nodes >> 32) as u32 as i32;
    io[5] = (now() - e.start_ms) as i32;
    io[6] = e.seldepth as i32;
    io[7] = e.lines.len().min(15) as i32;
    let pv = best.map(|l| l.pv.clone()).unwrap_or_default();
    let pl = pv.len().min(32);
    io[8] = pl as i32;
    for i in 0..pl { io[IO_PV + i] = pv[i] as i32; }
    for (i, l) in e.lines.iter().take(15).enumerate() {
        let base = IO_LINES + i * 16;
        io[base] = l.mv as i32;
        io[base + 1] = l.score;
        let n = l.pv.len().min(13);
        io[base + 2] = n as i32;
        for j in 0..n { io[base + 3 + j] = l.pv[j] as i32; }
    }
}

#[no_mangle]
pub extern "C" fn q_start(max_depth: i32, time_ms: f64, multipv: i32) -> i32 {
    let e = eng();
    e.start(max_depth, time_ms, multipv.max(1) as usize);
    write_results(if e.finished { 2 } else { 0 });
    e.root_moves.len() as i32
}

#[no_mangle]
pub extern "C" fn q_step(slice_ms: f64) -> i32 {
    let st = eng().step(slice_ms);
    write_results(st);
    st
}

#[no_mangle]
pub extern "C" fn q_stop() { eng().stop_search(); }

#[no_mangle]
pub extern "C" fn q_clear_tt() { eng().clear_tt(); }

/// Legal moves of the current position into io[IO_SCRATCH..], returns count.
#[no_mangle]
pub extern "C" fn q_legal_moves() -> i32 {
    let e = eng();
    let mut v = Vec::new();
    e.board.legal_moves(&mut v);
    let io = io();
    for (i, m) in v.iter().enumerate() { if IO_SCRATCH + i < IO_LEN { io[IO_SCRATCH + i] = *m as i32; } }
    v.len() as i32
}

#[no_mangle]
pub extern "C" fn q_is_legal(m: u32) -> i32 { if m > 255 { return 0; } eng().board.is_legal(m as u8) as i32 }

/// Apply a move to the current position (returns 1 if it was legal).
#[no_mangle]
pub extern "C" fn q_apply(m: u32) -> i32 {
    let e = eng();
    if m > 255 || !e.board.is_legal(m as u8) { return 0; }
    e.board.make(m as u8);
    1
}

#[no_mangle]
pub extern "C" fn q_eval() -> i32 { eng().eval() }

#[no_mangle]
pub extern "C" fn q_dist(p: u32) -> i32 { eng().board.dist((p & 1) as usize) }

/// Exact race value (only meaningful with no walls left): +(1000-n) win in n plies, -(1000-n) loss, 0 draw.
#[no_mangle]
pub extern "C" fn q_race() -> i32 {
    let e = eng();
    let b = e.board.clone();
    e.race.get(b.hw, b.vw).vals[race::idx(b.pawn[0] as usize, b.pawn[1] as usize, b.stm as usize)] as i32
}

#[no_mangle]
pub extern "C" fn q_set_param(i: u32, v: i32) { if (i as usize) < eval::NPARAMS { eng().params.set(i as usize, v); } }

#[no_mangle]
pub extern "C" fn q_get_param(i: u32) -> i32 { if (i as usize) < eval::NPARAMS { eng().params.get(i as usize) } else { 0 } }

#[no_mangle]
pub extern "C" fn q_hash_lo() -> u32 { eng().board.hash as u32 }

pub fn perft(b: &mut Board, depth: u32) -> u64 {
    if depth == 0 { return 1; }
    if b.winner() >= 0 { return 0; }
    let mut v = Vec::new();
    b.legal_moves(&mut v);
    if depth == 1 { return v.len() as u64; }
    let mut n = 0;
    for m in v { let u = b.make(m); n += perft(b, depth - 1); b.unmake(u); }
    n
}

#[no_mangle]
pub extern "C" fn q_perft(depth: u32) -> f64 { let mut b = eng().board.clone(); perft(&mut b, depth) as f64 }

// ---------------------------------------------------------------------------------------------------------
// C plan: PUCT-MCTS with the distilled CNN (cnn.rs) inside the browser.
// Evaluation runs either locally (one worker) or, after q_cnn_parallel(1), through the JS import env.cnn_batch,
// which spreads each batch over helper workers that hold their own copy of the network.
struct MctsG { m: Option<mcts::Mcts>, net: Option<std::sync::Arc<cnn::Cnn>>, ext: bool, end: f64, maxv: u32, top: Vec<(u8, u32, f32)> }
struct MctsCell(UnsafeCell<MctsG>);
unsafe impl Sync for MctsCell {}
static MG: MctsCell = MctsCell(UnsafeCell::new(MctsG { m: None, net: None, ext: false, end: 0.0, maxv: 0, top: Vec::new() }));
#[allow(clippy::mut_from_ref)]
fn mg() -> &'static mut MctsG { unsafe { &mut *MG.0.get() } }

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" { fn cnn_batch(recs: *const u8, n: u32, out: *mut f32); }
#[cfg(not(target_arch = "wasm32"))]
unsafe fn cnn_batch(_recs: *const u8, _n: u32, _out: *mut f32) { unreachable!() }

/// 24-byte position record (same layout as the training data): p0 p1 w0 w1 stm 0 0 0 hw(u64) vw(u64).
pub fn board_record(b: &Board) -> [u8; 24] {
    let mut r = [0u8; 24];
    r[..5].copy_from_slice(&[b.pawn[0], b.pawn[1], b.walls_left[0], b.walls_left[1], b.stm]);
    r[8..16].copy_from_slice(&b.hw.to_le_bytes()); r[16..24].copy_from_slice(&b.vw.to_le_bytes());
    r
}
pub fn record_board(r: &[u8]) -> Board {
    Board::from_parts(r[0], r[1], r[2], r[3], r[4], u64::from_le_bytes(r[8..16].try_into().unwrap()), u64::from_le_bytes(r[16..24].try_into().unwrap()))
}

struct JsBatchEval;
impl mcts::Evaluator for JsBatchEval {
    fn eval(&mut self, boards: &[Board]) -> Vec<([f32; 209], f32)> {
        let recs: Vec<u8> = boards.iter().flat_map(|b| board_record(b)).collect();
        let mut out = vec![0f32; boards.len() * 210];
        unsafe { cnn_batch(recs.as_ptr(), boards.len() as u32, out.as_mut_ptr()); }
        (0..boards.len()).map(|i| { let mut p = [0f32; 209]; p.copy_from_slice(&out[i * 210..i * 210 + 209]); (p, out[i * 210 + 209]) }).collect()
    }
}

/// Buffer for passing bytes (network weights, records) from JS.
#[no_mangle]
pub extern "C" fn q_alloc(len: u32) -> *mut u8 { let mut v = vec![0u8; len as usize]; let p = v.as_mut_ptr(); std::mem::forget(v); p }

/// Load a QCN1 network from bytes previously copied to q_alloc(len). Returns 1 on success.
#[no_mangle]
pub extern "C" fn q_cnn_load(ptr: *const u8, len: u32) -> i32 {
    let d = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    match cnn::Cnn::from_bytes(d) { Some(n) => { mg().net = Some(std::sync::Arc::new(n)); 1 } None => 0 }
}

/// 1: evaluate MCTS batches through env.cnn_batch (helper workers); 0: locally.
#[no_mangle]
pub extern "C" fn q_cnn_parallel(on: u32) { mg().ext = on != 0; }

/// Helper-worker entry: evaluate `n` 24-byte records at `recs`, writing n x 210 f32 (209 logits + value) to `out`.
#[no_mangle]
pub extern "C" fn q_cnn_eval_records(recs: *const u8, n: u32, out: *mut f32) -> i32 {
    let net = match &mg().net { Some(n) => n.clone(), None => return 0 };
    let r = unsafe { std::slice::from_raw_parts(recs, n as usize * 24) };
    let o = unsafe { std::slice::from_raw_parts_mut(out, n as usize * 210) };
    let mut sc = net.scratch(); let mut x = vec![0f32; cnn::INPUT_LEN]; let mut p = [0f32; 209];
    for i in 0..n as usize {
        cnn::encode(&record_board(&r[i * 24..i * 24 + 24]), &mut x);
        let v = net.forward(&x, &mut sc, &mut p);
        o[i * 210..i * 210 + 209].copy_from_slice(&p); o[i * 210 + 209] = v;
    }
    1
}

fn mcts_eval_run<F: FnOnce(&mut mcts::Mcts, &mut dyn mcts::Evaluator) -> R, R>(f: F) -> Option<R> {
    let g = mg();
    let m = g.m.get_or_insert_with(mcts::Mcts::new);
    if g.ext { let mut e = JsBatchEval; Some(f(m, &mut e)) }
    else { let net = g.net.clone()?; let mut e = cnn::CnnEval { net, threads: 1 }; Some(f(m, &mut e)) }
}

fn mcts_write(status: i32) {
    let g = mg();
    let io = io();
    let m = match &g.m { Some(m) => m, None => return };
    let (mv, q, vis) = m.result();
    g.top = m.root_stats();
    io[0] = status; io[1] = 0; io[2] = (q * 1000.0) as i32;
    io[3] = vis as i32; io[4] = 0; io[5] = 0; io[6] = 0;
    let k = g.top.len().min(15);
    io[7] = k as i32;
    let pv = m.pv(32);
    if pv.is_empty() { io[8] = 1; io[IO_PV] = mv as i32; } else { io[8] = pv.len() as i32; for (i, &x) in pv.iter().enumerate() { io[IO_PV + i] = x as i32; } }
    for (i, &(m2, n, v)) in g.top.iter().take(15).enumerate() {
        let base = IO_LINES + i * 16;
        io[base] = m2 as i32; io[base + 1] = (v * 1000.0) as i32; io[base + 2] = 1; io[base + 3] = m2 as i32;
        io[base + 4] = n as i32; // visits (outside the PV slots: pvlen is 1)
    }
}

/// Start an MCTS search from the current position (q_set_position). Returns the number of root moves, or -1 without a network.
/// FPU 0.45 is tuned for the c_puct 2.2 the extension passes; the data generator and qcli keep the Mcts::new default.
#[no_mangle]
pub extern "C" fn q_mcts_start(time_ms: f64, max_visits: u32, batch: u32, c_puct: f32) -> i32 {
    let root = eng().board.clone();
    let g = mg();
    if !g.ext && g.net.is_none() { return -1; }
    g.end = now() + time_ms; g.maxv = if max_visits == 0 { u32::MAX } else { max_visits };
    let r = mcts_eval_run(|m, e| { if batch > 0 { m.batch = batch as usize; } if c_puct > 0.0 { m.c_puct = c_puct; } m.fpu = 0.45; m.begin(&root, e) });
    let multi = r.unwrap_or(false);
    let mut legal = Vec::new(); eng().board.clone().legal_moves(&mut legal);
    mcts_write(if multi { 0 } else { 2 });
    legal.len() as i32
}

/// Continue for up to `slice_ms`. Returns 0 while running, 2 when the time/visit budget is used up.
#[no_mangle]
pub extern "C" fn q_mcts_step(slice_ms: f64) -> i32 {
    let g = mg();
    let (end, maxv) = (g.end, g.maxv);
    let until = (now() + slice_ms).min(end);
    mcts_eval_run(|m, e| m.run(e, maxv, until));
    let vis = mg().m.as_ref().map(|m| m.visits).unwrap_or(0);
    let st = if now() >= end || vis >= maxv { 2 } else { 0 };
    mcts_write(st);
    st
}

/// End the current search early (results stay readable).
#[no_mangle]
pub extern "C" fn q_mcts_stop() { mg().end = 0.0; }

/// Keep the MCTS subtree between moves (1) or start every search from scratch (0).
#[no_mangle]
pub extern "C" fn q_mcts_reuse(on: u32) { mg().m.get_or_insert_with(mcts::Mcts::new).reuse = on != 0; }
