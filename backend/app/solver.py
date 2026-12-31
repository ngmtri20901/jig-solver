from __future__ import annotations

import math
import time
from typing import Literal

import numpy as np

from .features import hex_to_lab
from .matcher import build_cost_matrix
from .models import (
    CandidateItem,
    GridCell,
    LockedCell,
    PieceRecord,
    SearchRequest,
    SearchResultItem,
    SolveResponse,
)

ROTATIONS = (0, 90, 180, 270)
BEAM_WIDTH = 5
MAX_BACKTRACKS = 30
INF = float("inf")


def orig_edge(direction: int, rotation_deg: int) -> int:
    """
    Given a clockwise visual rotation_deg (0, 90, 180, 270), return which original
    edge index (0:Top, 1:Right, 2:Bottom, 3:Left) now faces `direction`.
    """
    return (direction - (rotation_deg // 90)) % 4


def _rotated_edge_types(piece: PieceRecord, rotation_deg: int) -> list[int]:
    edges = {e.edge_index: e.edge_type for e in piece.edges}
    return [edges[orig_edge(d, rotation_deg)] for d in range(4)]


def _parse_locks(
    locked_grid: dict[str, LockedCell], valid_ids: set[int]
) -> dict[tuple[int, int], LockedCell]:
    parsed: dict[tuple[int, int], LockedCell] = {}
    for key, val in locked_grid.items():
        if val.piece_id not in valid_ids:
            continue
        parts = key.split(",")
        if len(parts) != 2:
            continue
        r, c = int(parts[0]), int(parts[1])
        if r >= 0 and c >= 0:
            parsed[(r, c)] = val
    return parsed


def _confidence_from_candidates(
    candidates: list[CandidateItem],
    num_neighbors: int,
    best_max_edge_cost: float,
) -> Literal["high", "medium", "low"]:
    if not candidates:
        return "low"
    top = candidates[0]
    if not math.isfinite(top.score):
        return "low"
    if num_neighbors > 0 and top.score > 3.5 * float(num_neighbors):
        return "low"
    if len(candidates) == 1:
        return "high" if top.is_best_buddy or best_max_edge_cost <= 1.5 else "medium"
    score_1 = top.score
    score_2 = candidates[1].score
    if not math.isfinite(score_2):
        return "high"
    ratio = score_2 / (score_1 + 1e-6)
    if ratio >= 1.30 or (top.is_best_buddy and best_max_edge_cost <= 1.5):
        return "high"
    if ratio >= 1.10:
        return "medium"
    return "low"


def _solve_top_row_beam(
    pieces_by_id: dict[int, PieceRecord],
    top_candidate_ids: list[int],
    locks: dict[tuple[int, int], LockedCell],
    cost_matrix: np.ndarray,
    best_buddies: np.ndarray,
    edge_to_idx: dict[tuple[int, int], int],
) -> tuple[list[tuple[int, int, float, bool]], int]:
    """
    Stage A: Assemble row 0 from left to right using Beam Search (width=5),
    respecting locked cells in row 0 and preferring corner pieces at col 0.
    Returns (sequence of (piece_id, rotation_deg, edge_cost, is_bb), width).
    """
    row0_locks = {c: v for (r, c), v in locks.items() if r == 0}
    max_locked_col = max((c for (_, c) in locks.keys()), default=-1)
    locked_elsewhere = {v.piece_id for (r, _), v in locks.items() if r > 0}
    locked_row0_ids = {v.piece_id for v in row0_locks.values()}

    # Build available (piece_id, rot) orientations with Top == Flat (0)
    available_ids = [
        pid for pid in top_candidate_ids if pid not in locked_elsewhere and pid not in locked_row0_ids
    ]

    # Estimate max possible width
    max_width = max(
        max_locked_col + 1,
        len(available_ids) + len(row0_locks),
    )
    if max_width == 0:
        return [], 0

    def valid_orientations(pid: int, col: int, is_last_forced: bool = False) -> list[int]:
        p = pieces_by_id[pid]
        opts: list[int] = []
        for rot in ROTATIONS:
            et = _rotated_edge_types(p, rot)
            if et[0] != 0:  # Top must be Flat
                continue
            if col > 0 and et[3] == 0:  # Left cannot be Flat after col 0
                continue
            if is_last_forced and et[1] != 0:
                continue
            opts.append(rot)
        return opts

    # Beam state: (total_cost, seq_list, used_set)
    # seq_list elements: (pid, rot, edge_cost, is_bb)
    initial_states: list[tuple[float, list[tuple[int, int, float, bool]], set[int]]] = []

    if 0 in row0_locks:
        lk = row0_locks[0]
        initial_states.append((0.0, [(lk.piece_id, lk.rotation_deg, 0.0, True)], {lk.piece_id}))
    else:
        corners: list[tuple[int, int]] = []
        non_corners: list[tuple[int, int]] = []
        for pid in available_ids:
            for rot in valid_orientations(pid, 0):
                et = _rotated_edge_types(pieces_by_id[pid], rot)
                if et[3] == 0:
                    corners.append((pid, rot))
                else:
                    non_corners.append((pid, rot))
        # Prioritize corners at col 0 if any exist
        starts = corners if corners else non_corners
        for pid, rot in starts[: max(BEAM_WIDTH * 3, 15)]:
            initial_states.append((0.0, [(pid, rot, 0.0, False)], {pid}))

    if not initial_states:
        return [], 0

    beam = initial_states[: max(BEAM_WIDTH * 2, len(initial_states))]
    complete_states: list[tuple[float, list[tuple[int, int, float, bool]], set[int]]] = []

    for col in range(1, max_width):
        next_beam: list[tuple[float, list[tuple[int, int, float, bool]], set[int]]] = []
        for total_cost, seq, used in beam:
            prev_pid, prev_rot, _, _ = seq[-1]
            prev_et = _rotated_edge_types(pieces_by_id[prev_pid], prev_rot)
            prev_right_idx = edge_to_idx[(prev_pid, orig_edge(1, prev_rot))]

            # If previous piece closed the right corner and we already covered all row-0 locks
            if prev_et[1] == 0 and col > max(row0_locks.keys(), default=-1):
                if col >= max_locked_col + 1:
                    complete_states.append((total_cost, seq, used))
                continue

            if col in row0_locks:
                lk = row0_locks[col]
                curr_left_idx = edge_to_idx[(lk.piece_id, orig_edge(3, lk.rotation_deg))]
                c_val = float(cost_matrix[prev_right_idx, curr_left_idx])
                is_bb = bool(best_buddies[prev_right_idx, curr_left_idx])
                edge_penalty = c_val if math.isfinite(c_val) else 100.0
                next_beam.append(
                    (
                        total_cost + edge_penalty,
                        seq + [(lk.piece_id, lk.rotation_deg, c_val, is_bb)],
                        used | {lk.piece_id},
                    )
                )
            else:
                # Expand with unused top-row pieces
                placed_any = False
                for pid in available_ids:
                    if pid in used:
                        continue
                    for rot in valid_orientations(pid, col):
                        curr_left_idx = edge_to_idx[(pid, orig_edge(3, rot))]
                        c_val = float(cost_matrix[prev_right_idx, curr_left_idx])
                        if not math.isfinite(c_val):
                            continue
                        placed_any = True
                        is_bb = bool(best_buddies[prev_right_idx, curr_left_idx])
                        next_beam.append(
                            (
                                total_cost + c_val,
                                seq + [(pid, rot, c_val, is_bb)],
                                used | {pid},
                            )
                        )
                if not placed_any and col >= max(row0_locks.keys(), default=-1) + 1:
                    complete_states.append((total_cost, seq, used))

        if not next_beam:
            break
        next_beam.sort(key=lambda item: item[0])
        beam = next_beam[:BEAM_WIDTH]

    # Choose best sequence that covers all row0 locks
    candidates_final = beam + complete_states
    if not candidates_final:
        return [], 0

    def valid_covers_row0_locks(seq: list[tuple[int, int, float, bool]]) -> bool:
        for c in row0_locks:
            if c >= len(seq):
                return False
        return True

    def is_closed_right(seq: list[tuple[int, int, float, bool]]) -> bool:
        if not seq:
            return False
        last_pid, last_rot, _, _ = seq[-1]
        return _rotated_edge_types(pieces_by_id[last_pid], last_rot)[1] == 0

    def avg_cost(total_c: float, seq: list[tuple[int, int, float, bool]]) -> float:
        return total_c / float(max(len(seq) - 1, 1))

    covering = [item for item in candidates_final if valid_covers_row0_locks(item[1])]
    pool = covering if covering else candidates_final
    closed_pool = [item for item in pool if len(item[1]) >= 2 and is_closed_right(item[1])]
    if closed_pool:
        # Prefer closed corner-to-corner top rows with the best average edge cost
        # (and slightly favor matching Best Buddy sequences / natural length).
        closed_pool.sort(key=lambda item: (avg_cost(item[0], item[1]), -len(item[1])))
        chosen_seq = closed_pool[0][1]
    else:
        pool.sort(key=lambda item: (-len(item[1]), avg_cost(item[0], item[1])))
        chosen_seq = pool[0][1]
    width = max(len(chosen_seq), max_locked_col + 1)
    return chosen_seq, width


def solve_puzzle(
    pieces: list[PieceRecord], locked_grid: dict[str, LockedCell]
) -> SolveResponse:
    """
    Step 5: Global Auto-Assembly Solver.
    - Stage A: Beam Search (width=5) for row 0 top border.
    - Stage B: 2D row-major fill using all placed/locked neighbors simultaneously.
    - Stage C: Bounded backtracking (max 30 steps) on dead ends.
    """
    t0 = time.perf_counter()
    total_pieces = len(pieces)
    if total_pieces == 0:
        return SolveResponse(
            rows=0,
            cols=0,
            cells=[],
            placed_count=0,
            total_pieces=0,
            locked_count=0,
            backtracks_used=0,
            elapsed_ms=0.0,
        )

    pieces_by_id = {p.id: p for p in pieces}
    locks = _parse_locks(locked_grid, set(pieces_by_id.keys()))
    cost_matrix, best_buddies, edge_to_idx = build_cost_matrix(pieces)

    # Identify pieces with at least 1 flat edge
    flat_piece_ids = [
        p.id for p in pieces if any(e.edge_type == 0 for e in p.edges)
    ]

    top_seq: list[tuple[int, int, float, bool]] = []
    width = 0
    if flat_piece_ids or any(r == 0 for (r, _) in locks):
        top_seq, width = _solve_top_row_beam(
            pieces_by_id,
            flat_piece_ids,
            locks,
            cost_matrix,
            best_buddies,
            edge_to_idx,
        )

    max_locked_col = max((c for (_, c) in locks), default=-1)
    max_locked_row = max((r for (r, _) in locks), default=-1)

    if width <= 0:
        width = max(int(round(math.sqrt(total_pieces))), max_locked_col + 1, 1)
        top_seq = []

    width = max(width, max_locked_col + 1, 1)
    rows = max(math.ceil(total_pieces / float(width)), max_locked_row + 1, 1)

    # Fixed grid starts with all locked cells
    placed: dict[tuple[int, int], tuple[int, int]] = {
        pos: (lk.piece_id, lk.rotation_deg) for pos, lk in locks.items()
    }
    used_ids: set[int] = {lk.piece_id for lk in locks.values()}
    cell_meta: dict[tuple[int, int], GridCell] = {}

    # Seed row 0 from beam search result (if any)
    row0_seeded_cols: set[int] = set()
    for col, (pid, rot, edge_cost, is_bb) in enumerate(top_seq):
        if (0, col) in locks:
            lk = locks[(0, col)]
            cell_meta[(0, col)] = GridCell(
                row=0,
                col=col,
                piece_id=lk.piece_id,
                rotation_deg=lk.rotation_deg,
                confidence="high",
                locked=True,
                score=0.0,
                candidates=[
                    CandidateItem(
                        piece_id=lk.piece_id,
                        rotation_deg=lk.rotation_deg,
                        score=0.0,
                        is_best_buddy=True,
                    )
                ],
            )
            row0_seeded_cols.add(col)
            continue
        if pid in used_ids:
            continue
        placed[(0, col)] = (pid, rot)
        used_ids.add(pid)
        row0_seeded_cols.add(col)

    def evaluate_cell(
        r: int, c: int, current_placed: dict[tuple[int, int], tuple[int, int]], current_used: set[int]
    ) -> tuple[list[CandidateItem], dict[tuple[int, int], float], int]:
        """Return (top-5 candidates, max_edge_cost_by_key, neighbor_count)."""
        neighbors: list[tuple[int, int, int, int]] = []  # (dir_self, dir_nb, nr, nc)
        for dir_self, dir_nb, dr, dc in (
            (0, 2, -1, 0),  # Up
            (3, 1, 0, -1),  # Left
            (1, 3, 0, 1),   # Right (if placed/locked)
            (2, 0, 1, 0),   # Down (if placed/locked)
        ):
            nb_pos = (r + dr, c + dc)
            if nb_pos in current_placed:
                neighbors.append((dir_self, dir_nb, nb_pos[0], nb_pos[1]))

        scored: list[tuple[float, int, int, bool, float]] = []
        for pid, p in pieces_by_id.items():
            if pid in current_used:
                continue
            for rot in ROTATIONS:
                et = _rotated_edge_types(p, rot)
                # Disallow flat edges pointing strictly into the interior
                if r > 0 and et[0] == 0:
                    continue
                if c > 0 and et[3] == 0:
                    continue
                if c < width - 1 and et[1] == 0:
                    continue

                if not neighbors:
                    # Unconstrained fallback cell (e.g. top-left without flat edges)
                    scored.append((0.0, pid, rot, False, 0.0))
                    continue

                total_c = 0.0
                valid = True
                any_bb = False
                max_edge_c = 0.0
                for dir_self, dir_nb, nr, nc in neighbors:
                    nb_pid, nb_rot = current_placed[(nr, nc)]
                    e_self = edge_to_idx[(pid, orig_edge(dir_self, rot))]
                    e_nb = edge_to_idx[(nb_pid, orig_edge(dir_nb, nb_rot))]
                    c_val = float(cost_matrix[e_self, e_nb])
                    if not math.isfinite(c_val):
                        valid = False
                        break
                    total_c += c_val
                    if c_val > max_edge_c:
                        max_edge_c = c_val
                    if bool(best_buddies[e_self, e_nb]):
                        any_bb = True

                if valid:
                    scored.append((total_c, pid, rot, any_bb, max_edge_c))

        scored.sort(key=lambda x: x[0])
        top5 = [
            CandidateItem(
                piece_id=pid,
                rotation_deg=rot,
                score=round(score, 4),
                is_best_buddy=any_bb,
            )
            for score, pid, rot, any_bb, _ in scored[:5]
        ]
        max_edge_map = {(pid, rot): max_e for _, pid, rot, _, max_e in scored[:5]}
        return top5, max_edge_map, len(neighbors)

    # Populate top-5 candidates & confidence for seeded row 0 cells
    for col in sorted(row0_seeded_cols):
        if (0, col) in locks:
            continue
        pid, rot = placed[(0, col)]
        # Temporarily remove self to score top 5 alternatives
        placed.pop((0, col))
        used_ids.discard(pid)
        cands, max_edge_map, n_nb = evaluate_cell(0, col, placed, used_ids)
        placed[(0, col)] = (pid, rot)
        used_ids.add(pid)
        if not any(cand.piece_id == pid and cand.rotation_deg == rot for cand in cands):
            cands.insert(0, CandidateItem(piece_id=pid, rotation_deg=rot, score=0.0, is_best_buddy=False))
            cands = cands[:5]
        else:
            cands.sort(key=lambda ca: (0 if (ca.piece_id == pid and ca.rotation_deg == rot) else 1, ca.score))
        conf = _confidence_from_candidates(cands, n_nb, max_edge_map.get((pid, rot), 99.0))
        cell_meta[(0, col)] = GridCell(
            row=0,
            col=col,
            piece_id=pid,
            rotation_deg=rot,
            confidence=conf,
            locked=False,
            score=cands[0].score if cands else None,
            candidates=cands,
        )

    # Stage B + Stage C: Fill remaining grid positions with bounded backtracking
    fill_order: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(width):
            if (r, c) in locks or (r == 0 and c in row0_seeded_cols):
                continue
            fill_order.append((r, c))

    # Track choice history for backtracking: (order_idx, cand_idx, cands, max_edge_map, n_nb)
    history: list[tuple[int, int, list[CandidateItem], dict[tuple[int, int], float], int]] = []
    tried_per_slot: dict[int, int] = {}
    backtracks_used = 0
    idx = 0

    while idx < len(fill_order):
        r, c = fill_order[idx]
        if len(used_ids) >= total_pieces:
            cell_meta[(r, c)] = GridCell(
                row=r,
                col=c,
                piece_id=None,
                rotation_deg=0,
                confidence="low",
                locked=False,
                score=None,
                candidates=[],
            )
            idx += 1
            continue

        cands, max_edge_map, n_nb = evaluate_cell(r, c, placed, used_ids)
        start_choice = tried_per_slot.get(idx, 0)

        if start_choice < len(cands):
            chosen = cands[start_choice]
            placed[(r, c)] = (chosen.piece_id, chosen.rotation_deg)
            used_ids.add(chosen.piece_id)
            conf = _confidence_from_candidates(
                cands[start_choice:], n_nb, max_edge_map.get((chosen.piece_id, chosen.rotation_deg), 99.0)
            )
            cell_meta[(r, c)] = GridCell(
                row=r,
                col=c,
                piece_id=chosen.piece_id,
                rotation_deg=chosen.rotation_deg,
                confidence=conf,
                locked=False,
                score=chosen.score,
                candidates=cands,
            )
            history.append((idx, start_choice, cands, max_edge_map, n_nb))
            idx += 1
            continue

        # Dead end: attempt bounded backtrack to nearest Medium/Low cell with untried candidate (up to #3)
        bt_target = -1
        if backtracks_used < MAX_BACKTRACKS:
            for h_i in range(len(history) - 1, -1, -1):
                h_idx, h_choice, h_cands, _, _ = history[h_i]
                h_pos = fill_order[h_idx]
                h_cell = cell_meta.get(h_pos)
                if h_cell is None or h_cell.locked:
                    continue
                if h_cell.confidence in ("medium", "low") and (h_choice + 1) < min(len(h_cands), 3):
                    bt_target = h_i
                    break

        if bt_target >= 0:
            backtracks_used += 1
            h_idx, h_choice, h_cands, _, _ = history[bt_target]
            # Undo everything from bt_target onward
            for pop_i in range(len(history) - 1, bt_target - 1, -1):
                p_idx, _, _, _, _ = history.pop()
                p_pos = fill_order[p_idx]
                if p_pos in placed and p_pos not in locks:
                    old_pid, _ = placed.pop(p_pos)
                    used_ids.discard(old_pid)
                cell_meta.pop(p_pos, None)
                if p_idx > h_idx:
                    tried_per_slot.pop(p_idx, None)
            tried_per_slot[h_idx] = h_choice + 1
            idx = h_idx
            continue

        # Cannot backtrack further -> leave cell empty with low confidence
        cell_meta[(r, c)] = GridCell(
            row=r,
            col=c,
            piece_id=None,
            rotation_deg=0,
            confidence="low",
            locked=False,
            score=None,
            candidates=[],
        )
        idx += 1

    # Add locked cells metadata for every locked coordinate
    for (r, c), lk in locks.items():
        cell_meta[(r, c)] = GridCell(
            row=r,
            col=c,
            piece_id=lk.piece_id,
            rotation_deg=lk.rotation_deg,
            confidence="high",
            locked=True,
            score=0.0,
            candidates=[
                CandidateItem(
                    piece_id=lk.piece_id,
                    rotation_deg=lk.rotation_deg,
                    score=0.0,
                    is_best_buddy=True,
                )
            ],
        )

    # Build final row-major cell list
    cells: list[GridCell] = []
    placed_count = 0
    for r in range(rows):
        for c in range(width):
            cell = cell_meta.get((r, c))
            if cell is None:
                cell = GridCell(
                    row=r,
                    col=c,
                    piece_id=None,
                    rotation_deg=0,
                    confidence="low",
                    locked=False,
                    score=None,
                    candidates=[],
                )
            if cell.piece_id is not None:
                placed_count += 1
            cells.append(cell)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SolveResponse(
        rows=rows,
        cols=width,
        cells=cells,
        placed_count=placed_count,
        total_pieces=total_pieces,
        locked_count=len(locks),
        backtracks_used=backtracks_used,
        elapsed_ms=round(elapsed_ms, 1),
    )


def search_pieces_manual(
    pieces: list[PieceRecord],
    locked_grid: dict[str, LockedCell],
    req: SearchRequest,
) -> list[SearchResultItem]:
    """Tab 4: Search pieces matching a 4-edge pattern (rotating 0/90/180/270) sorted by color proximity."""
    locked_ids = {lk.piece_id for lk in locked_grid.values()} if req.exclude_locked else set()
    target_lab: np.ndarray | None = None
    if req.target_hex:
        try:
            target_lab = np.asarray(hex_to_lab(req.target_hex), dtype=np.float64)
        except ValueError:
            target_lab = None

    pattern = (req.top, req.right, req.bottom, req.left)
    results: list[SearchResultItem] = []

    for piece in pieces:
        if piece.id in locked_ids:
            continue
        color_dist: float | None = None
        if target_lab is not None:
            p_lab = np.asarray(piece.mean_lab, dtype=np.float64)
            color_dist = round(float(np.linalg.norm(p_lab - target_lab)), 2)

        for rot in ROTATIONS:
            et = _rotated_edge_types(piece, rot)
            matches = True
            for want, got in zip(pattern, et):
                if want is not None and want != got:
                    matches = False
                    break
            if matches:
                results.append(
                    SearchResultItem(
                        piece_id=piece.id,
                        rotation_deg=rot,
                        edge_types=et,
                        color_distance=color_dist,
                    )
                )
                break  # Show each matching piece once at its first matching rotation

    if target_lab is not None:
        results.sort(key=lambda r: (r.color_distance if r.color_distance is not None else INF, r.piece_id))
    else:
        results.sort(key=lambda r: r.piece_id)

    return results
