// Rule tests (cargo test --release)
use qengine::board::*;
use qengine::search::*;

fn sq(x: u8, y: u8) -> u8 { y * 9 + x }
fn h(x: u8, y: u8) -> u8 { H_BASE + y * 8 + x }
fn v(x: u8, y: u8) -> u8 { V_BASE + y * 8 + x }
fn pawn_moves(b: &Board) -> Vec<u8> { let mut pm = [0u8; 8]; let n = b.pawn_moves(b.stm as usize, &mut pm); let mut r = pm[..n].to_vec(); r.sort(); r }
fn sorted(mut v: Vec<u8>) -> Vec<u8> { v.sort(); v }

#[test]
fn initial_position_has_131_moves() {
    let mut b = Board::new(10, 10);
    let mut v = Vec::new();
    b.legal_moves(&mut v);
    assert_eq!(v.len(), 131); // 3 pawn moves + 64 H + 64 V
    assert_eq!(pawn_moves(&b), sorted(vec![sq(4, 1), sq(3, 0), sq(5, 0)]));
}

#[test]
fn straight_jump() {
    // P0 at e4, P1 at e5 -> P0 can jump to e6
    let b = Board::from_parts(sq(4, 3), sq(4, 4), 10, 10, 0, 0, 0);
    assert_eq!(pawn_moves(&b), sorted(vec![sq(4, 5), sq(4, 2), sq(3, 3), sq(5, 3)]));
}

#[test]
fn diagonal_when_wall_behind_opponent() {
    // wall behind P1 (between e5 and e6): H wall anchored at (4,4) covers columns e,f between rows 5 and 6
    let mut b = Board::from_parts(sq(4, 3), sq(4, 4), 10, 10, 0, 0, 0);
    b.place_wall_raw(true, 4 * 8 + 4);
    assert_eq!(pawn_moves(&b), sorted(vec![sq(3, 4), sq(5, 4), sq(4, 2), sq(3, 3), sq(5, 3)]));
}

#[test]
fn diagonal_blocked_by_side_wall() {
    // as above, plus a V wall between e5 and f5 -> only the d5 diagonal remains
    let mut b = Board::from_parts(sq(4, 3), sq(4, 4), 10, 10, 0, 0, 0);
    b.place_wall_raw(true, 4 * 8 + 4);
    b.place_wall_raw(false, 4 * 8 + 4); // V at (4,4): between columns e|f, rows 5-6 -> blocks e5<->f5
    // V(4,4) and H(4,4) would cross -> use V at (4,3) instead (rows 4-5)
    b.remove_wall_raw(false, 4 * 8 + 4);
    b.place_wall_raw(false, 3 * 8 + 4);
    assert_eq!(pawn_moves(&b), sorted(vec![sq(3, 4), sq(4, 2), sq(3, 3)]));
}

#[test]
fn diagonal_at_board_edge() {
    // P0 at e8, P1 at e9 (top edge behind P1) -> diagonals d9, f9
    let b = Board::from_parts(sq(4, 7), sq(4, 8), 10, 10, 0, 0, 0);
    assert_eq!(pawn_moves(&b), sorted(vec![sq(3, 8), sq(5, 8), sq(4, 6), sq(3, 7), sq(5, 7)]));
    // side edge: P0 at b5, P1 at a5 -> a4, a6 diagonals
    let b = Board::from_parts(sq(1, 4), sq(0, 4), 10, 10, 0, 0, 0);
    assert_eq!(pawn_moves(&b), sorted(vec![sq(0, 3), sq(0, 5), sq(1, 5), sq(1, 3), sq(2, 4)]));
}

#[test]
fn no_jump_through_wall() {
    // wall between P0 (e4) and P1 (e5): P0 cannot move up at all
    let mut b = Board::from_parts(sq(4, 3), sq(4, 4), 10, 10, 0, 0, 0);
    b.place_wall_raw(true, 3 * 8 + 4);
    assert_eq!(pawn_moves(&b), sorted(vec![sq(4, 2), sq(3, 3), sq(5, 3)]));
}

#[test]
fn wall_overlap_and_cross_illegal() {
    let mut b = Board::new(10, 10);
    b.make(h(3, 3));
    b.stm = 0;
    assert!(!b.is_legal(h(3, 3)), "same wall");
    assert!(!b.is_legal(h(2, 3)), "overlap left");
    assert!(!b.is_legal(h(4, 3)), "overlap right");
    assert!(!b.is_legal(v(3, 3)), "cross");
    assert!(b.is_legal(h(5, 3)), "adjacent (touching) is fine");
    assert!(b.is_legal(v(2, 3)), "parallel neighbour vertical fine");
    let mut b = Board::new(10, 10);
    b.make(v(3, 3));
    b.stm = 0;
    assert!(!b.is_legal(v(3, 2)) && !b.is_legal(v(3, 4)) && !b.is_legal(h(3, 3)));
    assert!(b.is_legal(v(3, 5)) && b.is_legal(h(3, 2)));
}

#[test]
fn full_block_illegal() {
    // build a box around P1 at e9 leaving one gap, then the closing wall must be illegal
    let mut b = Board::from_parts(sq(0, 0), sq(4, 8), 10, 10, 0, 0, 0);
    // H walls below row 9 across columns a..h (anchors x=0,2,4,6 at y=7) leave column i open
    for x in [0u8, 2, 4, 6] { b.place_wall_raw(true, 7 * 8 + x); }
    b.hash = b.compute_hash();
    // P1 must go through i9->i8; a V wall between h and i at rows 8-9 (anchor (7,7)) closes it? It crosses H(6,7)? no: H(6,7) covers g,h ; V(7,7) is between h|i at rows 8,9, anchor (7,7) differs from (6,7) -> legal geometrically
    // closing: H wall at anchor (7,7) would overlap H(6,7) -> illegal anyway; use V(7,7): P1 can still go i9? P1 at e9 cannot reach i9 if V(7,7) blocks h9|i9 -> fully blocked
    assert!(!b.is_legal(v(7, 7)), "would block player 1 completely");
    assert!(b.is_legal(v(6, 6)), "unrelated wall ok");
}

#[test]
fn goal_and_winner() {
    let mut b = Board::from_parts(sq(4, 7), sq(0, 5), 10, 10, 0, 0, 0);
    assert_eq!(b.winner(), -1);
    b.make(sq(4, 8));
    assert_eq!(b.winner(), 0);
    let mut v = Vec::new();
    b.legal_moves(&mut v);
    assert!(v.is_empty(), "no moves after the game ended");
}

#[test]
fn walls_run_out() {
    let mut b = Board::from_parts(sq(4, 0), sq(4, 8), 1, 0, 0, 0, 0);
    let mut v = Vec::new();
    b.legal_moves(&mut v);
    assert!(v.iter().any(|&m| m >= H_BASE));
    b.make(h(0, 0));
    assert_eq!(b.walls_left[0], 0);
    b.legal_moves(&mut v); // P1 has 0 walls
    assert!(v.iter().all(|&m| m < H_BASE));
    b.make(sq(4, 7));
    b.legal_moves(&mut v); // P0 now also 0
    assert!(v.iter().all(|&m| m < H_BASE));
}

#[test]
fn make_unmake_restores_hash() {
    let mut b = Board::new(10, 10);
    let h0 = b.hash;
    let mut v = Vec::new();
    b.legal_moves(&mut v);
    for &m in &v { let u = b.make(m); assert_eq!(b.hash, b.compute_hash()); b.unmake(u); assert_eq!(b.hash, h0); }
}

#[test]
fn race_solver_basic() {
    // no walls left: P0 at e1 (8 steps), P1 at a8 (7 steps), P0 to move -> P1 wins the race
    let mut s = Searcher::new(16);
    s.board = Board::from_parts(sq(4, 0), sq(0, 7), 0, 0, 0, 0, 0);
    let l = s.think(10, 2000.0, 1);
    assert!(l.score <= -MATE_BOUND, "should be a forced loss, got {}", l.score);
    // P0 to move, 7 vs 8: P0 wins
    s.board = Board::from_parts(sq(0, 1), sq(8, 8), 0, 0, 0, 0, 0);
    let l = s.think(10, 2000.0, 1);
    assert!(l.score >= MATE_BOUND, "should be a forced win, got {}", l.score);
}

#[test]
fn finds_immediate_win() {
    let mut s = Searcher::new(16);
    s.board = Board::from_parts(sq(2, 7), sq(6, 1), 3, 3, 0, 0, 0);
    let l = s.think(6, 2000.0, 1);
    assert_eq!(l.mv, sq(2, 8));
    assert!(l.score >= MATE_BOUND);
}

#[test]
fn search_never_returns_illegal_move_random_positions() {
    let mut s = Searcher::new(16);
    let mut rng = 12345u64;
    let mut next = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    for _game in 0..30 {
        let mut b = Board::new(10, 10);
        for _ply in 0..40 {
            if b.winner() >= 0 { break; }
            let mut v = Vec::new();
            b.legal_moves(&mut v);
            let m = v[(next() % v.len() as u64) as usize];
            b.make(m);
            assert!(b.reachable(0) && b.reachable(1));
        }
        if b.winner() >= 0 { continue; }
        s.board = b.clone();
        let l = s.think(3, 300.0, 3);
        assert!(b.is_legal(l.mv), "illegal best move {}", move_to_string(l.mv));
        for line in &s.lines { assert!(b.is_legal(line.mv)); }
    }
}
