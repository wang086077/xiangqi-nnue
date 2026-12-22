#!/usr/bin/env python3
"""
Independent Xiangqi (Chinese Chess) Rules Referee & Game Log Auditor.
Replays JSONL game logs produced by `xiangqi_ai --baseline ... <log.jsonl>`,
independently verifies 100% move legality (horse-leg, elephant-eye, palace,
flying-general, self-check), checkmate/stalemate loss, 3-fold repetition,
and computes exact Pentanomial Elo, 95% CI, LOS, and SPRT LLR.
"""
import json
import math
import sys

START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR"

def parse_start():
    board = [None] * 90
    r = 0
    for row_str in START_FEN.split("/"):
        c = 0
        for ch in row_str:
            if ch.isdigit():
                c += int(ch)
            else:
                board[r * 9 + c] = ch
                c += 1
        r += 1
    return board

def uci_to_sq(s):
    fc = ord(s[0]) - ord('a')
    fr = 9 - (ord(s[1]) - ord('0'))
    tc = ord(s[2]) - ord('a')
    tr = 9 - (ord(s[3]) - ord('0'))
    return fr * 9 + fc, tr * 9 + tc

def is_red(p):
    return p is not None and p.isupper()

def side_of(p):
    if p is None:
        return 0
    return 1 if p.isupper() else -1

def find_king(board, side):
    k = 'K' if side == 1 else 'k'
    for i, p in enumerate(board):
        if p == k:
            return i
    return -1

def pseudo_moves(board, side):
    moves = []
    for sq, p in enumerate(board):
        if side_of(p) != side:
            continue
        r, c = divmod(sq, 9)
        pt = p.lower()
        if pt == 'k':
            rmin, rmax = (7, 9) if side == 1 else (0, 2)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if rmin <= nr <= rmax and 3 <= nc <= 5:
                    nsq = nr * 9 + nc
                    if side_of(board[nsq]) != side:
                        moves.append((sq, nsq))
        elif pt == 'a':
            rmin, rmax = (7, 9) if side == 1 else (0, 2)
            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                nr, nc = r + dr, c + dc
                if rmin <= nr <= rmax and 3 <= nc <= 5:
                    nsq = nr * 9 + nc
                    if side_of(board[nsq]) != side:
                        moves.append((sq, nsq))
        elif pt == 'b':
            rmin, rmax = (5, 9) if side == 1 else (0, 4)
            for dr, dc in ((-2, -2), (-2, 2), (2, -2), (2, 2)):
                nr, nc = r + dr, c + dc
                if rmin <= nr <= rmax and 0 <= nc <= 8:
                    er, ec = r + dr // 2, c + dc // 2
                    if board[er * 9 + ec] is None:
                        nsq = nr * 9 + nc
                        if side_of(board[nsq]) != side:
                            moves.append((sq, nsq))
        elif pt == 'n':
            for (dr, dc), (lr, lc) in (
                ((-2, -1), (-1, 0)), ((-2, 1), (-1, 0)),
                ((2, -1), (1, 0)), ((2, 1), (1, 0)),
                ((-1, -2), (0, -1)), ((1, -2), (0, -1)),
                ((-1, 2), (0, 1)), ((1, 2), (0, 1)),
            ):
                nr, nc = r + dr, c + dc
                if 0 <= nr <= 9 and 0 <= nc <= 8 and board[(r + lr) * 9 + (c + lc)] is None:
                    nsq = nr * 9 + nc
                    if side_of(board[nsq]) != side:
                        moves.append((sq, nsq))
        elif pt == 'r':
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                while 0 <= nr <= 9 and 0 <= nc <= 8:
                    nsq = nr * 9 + nc
                    if board[nsq] is None:
                        moves.append((sq, nsq))
                    else:
                        if side_of(board[nsq]) == -side:
                            moves.append((sq, nsq))
                        break
                    nr += dr
                    nc += dc
        elif pt == 'c':
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                jumped = False
                while 0 <= nr <= 9 and 0 <= nc <= 8:
                    nsq = nr * 9 + nc
                    if not jumped:
                        if board[nsq] is None:
                            moves.append((sq, nsq))
                        else:
                            jumped = True
                    else:
                        if board[nsq] is not None:
                            if side_of(board[nsq]) == -side:
                                moves.append((sq, nsq))
                            break
                    nr += dr
                    nc += dc
        elif pt == 'p':
            dr = -1 if side == 1 else 1
            nr = r + dr
            if 0 <= nr <= 9:
                nsq = nr * 9 + c
                if side_of(board[nsq]) != side:
                    moves.append((sq, nsq))
            crossed = (r <= 4) if side == 1 else (r >= 5)
            if crossed:
                for dc in (-1, 1):
                    nc = c + dc
                    if 0 <= nc <= 8:
                        nsq = r * 9 + nc
                        if side_of(board[nsq]) != side:
                            moves.append((sq, nsq))
    return moves

def in_check(board, side):
    ksq = find_king(board, side)
    if ksq == -1:
        return True
    oksq = find_king(board, -side)
    if oksq != -1 and (ksq % 9) == (oksq % 9):
        c = ksq % 9
        r1, r2 = min(ksq // 9, oksq // 9), max(ksq // 9, oksq // 9)
        blocked = any(board[rr * 9 + c] is not None for rr in range(r1 + 1, r2))
        if not blocked:
            return True
    for _, to in pseudo_moves(board, -side):
        if to == ksq:
            return True
    return False

def is_legal_move(board, side, f, t):
    if (f, t) not in pseudo_moves(board, side):
        return False
    cap = board[t]
    board[t] = board[f]
    board[f] = None
    ok = not in_check(board, side)
    board[f] = board[t]
    board[t] = cap
    return ok

def has_any_legal(board, side):
    for f, t in pseudo_moves(board, side):
        cap = board[t]
        board[t] = board[f]
        board[f] = None
        ok = not in_check(board, side)
        board[f] = board[t]
        board[t] = cap
        if ok:
            return True
    return False

def audit_game(moves, reported_res, reported_reason):
    board = parse_start()
    side = 1
    seen = {}
    for idx, uci in enumerate(moves):
        f, t = uci_to_sq(uci)
        if not is_legal_move(board, side, f, t):
            return False, f"Illegal move #{idx}: {uci}"
        board[t] = board[f]
        board[f] = None
        side = -side
        key = (tuple(board), side)
        seen[key] = seen.get(key, 0) + 1
    # Verify terminal state for checkmate/stalemate (reason==0) and repetition (reason==2)
    if reported_reason == 0:
        if has_any_legal(board, side):
            return False, f"Reported mate/stalemate but side={side} still has legal moves"
        expected = -side
        if reported_res != expected:
            return False, f"Result mismatch on mate: got {reported_res}, expected {expected}"
    elif reported_reason == 2:
        if max(seen.values(), default=0) < 3:
            return False, f"Reported 3-fold repetition but max count={max(seen.values(), default=0)}"
    return True, "OK"

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 referee.py <match_log.jsonl>")
        sys.exit(1)
    path = sys.argv[1]
    pairs = {}
    total_games = 0
    total_moves = 0
    illegal_games = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = rec["pair"]
            if pid in pairs:
                continue
            pairs[pid] = rec
            for gk, rk, mk in (("g1", "r1", "m1"), ("g2", "r2", "m2")):
                ok, msg = audit_game(rec[mk], rec[gk], rec[rk])
                total_games += 1
                total_moves += len(rec[mk])
                if not ok:
                    illegal_games += 1
                    print(f"[AUDIT FAIL] pair={pid} {gk}: {msg}")

    penta = [0, 0, 0, 0, 0]
    w = d = l = 0
    for rec in pairs.values():
        r1, r2 = rec["g1"], rec["g2"]
        s1 = 2 if r1 == 1 else (1 if r1 == 0 else 0)
        s2 = 2 if r2 == -1 else (1 if r2 == 0 else 0)
        penta[s1 + s2] += 1
        if r1 == 1: w += 1
        elif r1 == -1: l += 1
        else: d += 1
        if r2 == -1: w += 1
        elif r2 == 1: l += 1
        else: d += 1

    n = len(pairs)
    vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    mean = sum(c * v for c, v in zip(penta, vals)) / n
    var = sum((c / n) * (v - mean) ** 2 for c, v in zip(penta, vals))
    se = math.sqrt(max(1e-9, var / n))
    z = (mean - 0.5) / se
    los = 0.5 * math.erfc(-z / math.sqrt(2.0)) * 100.0
    s2e = lambda s: -400.0 * math.log10(1.0 / max(0.001, min(0.999, s)) - 1.0)
    elo = s2e(mean)
    elo_lo, elo_hi = s2e(mean - 1.96 * se), s2e(mean + 1.96 * se)
    s0, s1 = 0.5, 1.0 / (1.0 + 10.0 ** (-15.0 / 400.0))
    llr15 = (n / (2.0 * max(1e-9, var))) * ((mean - s0) ** 2 - (mean - s1) ** 2)

    print(f"[Referee Audit] file={path}")
    print(f"  Verified : {total_games} games, {total_moves} plies, illegal_or_mismatch={illegal_games}")
    print(f"  Score    : {w}W-{d}D-{l}L ({mean*100:.2f}%) | Penta={penta}")
    print(f"  Elo      : {elo:+.1f} +/- {0.5*(elo_hi-elo_lo):.1f} (95% CI: [{elo_lo:+.1f}, {elo_hi:+.1f}])")
    print(f"  Stats    : LOS={los:.1f}% | z={z:.2f} | SPRT LLR(0,+15)={llr15:+.2f}")

if __name__ == "__main__":
    main()
