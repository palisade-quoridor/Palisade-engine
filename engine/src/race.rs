//! Exact pawn-race solver for positions where NEITHER player has walls left.
//! Retrograde analysis over all (pawn0, pawn1, side-to-move) states (81*81*2 = 13122), jumps included.
//! Value (side-to-move perspective): +(1000-n) = forced win in n plies, -(1000-n) = forced loss in n plies, 0 = draw.

use crate::board::Board;

pub const NSTATES: usize = 81 * 81 * 2;

#[inline]
pub fn idx(p0: usize, p1: usize, stm: usize) -> usize { (p0 * 81 + p1) * 2 + stm }

pub struct RaceTable {
    pub hw: u64,
    pub vw: u64,
    pub vals: Vec<i16>,
}

pub fn solve(hw: u64, vw: u64) -> RaceTable {
    const UNK: i16 = i16::MIN;
    let mut vals = vec![UNK; NSTATES];
    let mut deg = vec![0u8; NSTATES];
    let mut succ_start = vec![0u32; NSTATES + 1];
    let mut succ: Vec<u32> = Vec::with_capacity(NSTATES * 4);
    let mut queue: Vec<u32> = Vec::with_capacity(NSTATES);
    let mut b = Board::from_parts(0, 80, 0, 0, 0, hw, vw);
    for p0 in 0..81usize {
        for p1 in 0..81usize {
            for stm in 0..2usize {
                let i = idx(p0, p1, stm);
                succ_start[i] = succ.len() as u32;
                if p0 == p1 { vals[i] = 0; continue; }
                let g0 = p0 / 9 == 8;
                let g1 = p1 / 9 == 0;
                if g0 || g1 {
                    let stm_won = (stm == 0 && g0) || (stm == 1 && g1);
                    let opp_won = (stm == 0 && g1) || (stm == 1 && g0);
                    vals[i] = if opp_won && !stm_won { -1000 } else if stm_won && !opp_won { 1000 } else { 0 };
                    if vals[i] != 0 { queue.push(i as u32); }
                    continue;
                }
                b.pawn = [p0 as u8, p1 as u8];
                b.stm = stm as u8;
                let mut pm = [0u8; 8];
                let k = b.pawn_moves(stm, &mut pm);
                for &t in &pm[..k] {
                    let (q0, q1) = if stm == 0 { (t as usize, p1) } else { (p0, t as usize) };
                    succ.push(idx(q0, q1, 1 - stm) as u32);
                }
                deg[i] = k as u8;
                if k == 0 { vals[i] = 0; } // no pawn move and no walls: treated as draw
            }
        }
    }
    succ_start[NSTATES] = succ.len() as u32;
    // predecessor lists (CSR)
    let mut pstart = vec![0u32; NSTATES + 1];
    for &s in &succ { pstart[s as usize + 1] += 1; }
    for i in 0..NSTATES { pstart[i + 1] += pstart[i]; }
    let mut fill = pstart.clone();
    let mut preds = vec![0u32; succ.len()];
    for i in 0..NSTATES {
        for j in succ_start[i]..succ_start[i + 1] {
            let t = succ[j as usize] as usize;
            preds[fill[t] as usize] = i as u32;
            fill[t] += 1;
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let t = queue[head] as usize;
        head += 1;
        let vt = vals[t];
        for j in pstart[t]..pstart[t + 1] {
            let s = preds[j as usize] as usize;
            if vals[s] != UNK { continue; }
            if vt < 0 {
                vals[s] = -vt - 1; // win in n+1
                queue.push(s as u32);
            } else if vt > 0 {
                deg[s] -= 1;
                if deg[s] == 0 { vals[s] = -(vt - 1); queue.push(s as u32); }
            }
        }
    }
    for v in vals.iter_mut() { if *v == UNK { *v = 0; } }
    RaceTable { hw, vw, vals }
}

/// Small cache of solved race tables keyed by the wall configuration.
pub struct RaceCache { tables: Vec<RaceTable>, next: usize, pub solves: u32 }

impl Default for RaceCache { fn default() -> Self { RaceCache { tables: Vec::new(), next: 0, solves: 0 } } }

impl RaceCache {
    pub fn lookup(&self, hw: u64, vw: u64) -> Option<&RaceTable> { self.tables.iter().find(|t| t.hw == hw && t.vw == vw) }
    pub fn get(&mut self, hw: u64, vw: u64) -> &RaceTable {
        if let Some(i) = self.tables.iter().position(|t| t.hw == hw && t.vw == vw) { return &self.tables[i]; }
        self.solves += 1;
        let t = solve(hw, vw);
        if self.tables.len() < 12 { self.tables.push(t); let n = self.tables.len() - 1; &self.tables[n] }
        else { let i = self.next; self.next = (self.next + 1) % 12; self.tables[i] = t; &self.tables[i] }
    }
}
