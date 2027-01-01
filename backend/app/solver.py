from __future__ import annotations

import math
import time
from typing import Literal

import numpy as np

from .features import hex_to_lab
from .matcher import build_cost_matrix
from .models import (
    BoardContextState,
    BoardFrontierEdge,
    CandidateItem,
    ClusterRecord,
    GridCell,
    LockedCell,
    PieceRecord,
    SearchRequest,
    SearchResultItem,
    SolveResponse,
)

ROTATIONS = (0, 90, 180, 270)
BEAM_WIDTH = 10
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


def _rotated_edge_internal(piece: PieceRecord, rotation_deg: int) -> list[bool]:
    edges = {e.edge_index: bool(e.is_internal) for e in piece.edges}
    return [edges[orig_edge(d, rotation_deg)] for d in range(4)]


def _rotate_offset(dr: int, dc: int, g_rot: int) -> tuple[int, int]:
    """Rotate grid offset (dr, dc) clockwise by g_rot (0, 90, 180, 270) in (row-down, col-right)."""
    if g_rot == 0:
        return (dr, dc)
    if g_rot == 90:
        return (dc, -dr)
    if g_rot == 180:
        return (-dr, -dc)
    return (-dc, dr)


def _rotated_cluster_members(
    cluster: ClusterRecord, g_rot: int
) -> list[tuple[int, int, int, int]]:
    """
    Return cluster members rotated clockwise by g_rot and shifted so the
    lexicographically smallest (nr, nc) is (0, 0).
    Each entry: (nr, nc, piece_id, final_rotation_deg).
    """
    raw = [
        (*_rotate_offset(m.dr, m.dc, g_rot), m.piece_id, (m.rotation_deg + g_rot) % 360)
        for m in cluster.members
    ]
    raw.sort(key=lambda x: (x[0], x[1]))
    anchor_r, anchor_c = raw[0][0], raw[0][1]
    return [(r - anchor_r, c - anchor_c, pid, rot) for r, c, pid, rot in raw]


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


def _propagate_cluster_locks(
    locks: dict[tuple[int, int], LockedCell],
    clusters: list[ClusterRecord],
) -> tuple[dict[tuple[int, int], LockedCell], set[int]]:
    """
    For any cluster that has at least one locked member, compute the global
    rotation and lock all sibling members relative to that anchor.
    Returns (effective_locks, anchored_cluster_ids).
    """
    effective = dict(locks)
    anchored_ids: set[int] = set()
    used_pids = {lk.piece_id for lk in effective.values()}

    for cl in clusters:
        anchor_info: tuple[int, int, int, int] | None = None  # (r0, c0, m_dr, m_dc) + g_rot
        g_rot = 0
        for m in cl.members:
            found = next(
                ((pos, lk) for pos, lk in locks.items() if lk.piece_id == m.piece_id),
                None,
            )
            if found is not None:
                (r0, c0), lk = found
                g_rot = (lk.rotation_deg - m.rotation_deg) % 360
                anchor_info = (r0, c0, m.dr, m.dc)
                break
        if anchor_info is None:
            continue
        anchored_ids.add(cl.id)
        r0, c0, m_dr, m_dc = anchor_info
        a_dr, a_dc = _rotate_offset(m_dr, m_dc, g_rot)
        for m in cl.members:
            if m.piece_id in used_pids:
                continue
            r_off, c_off = _rotate_offset(m.dr, m.dc, g_rot)
            tr = r0 + (r_off - a_dr)
            tc = c0 + (c_off - a_dc)
            if tr < 0 or tc < 0 or (tr, tc) in effective:
                continue
            effective[(tr, tc)] = LockedCell(
                piece_id=m.piece_id,
                rotation_deg=(m.rotation_deg + g_rot) % 360,
            )
            used_pids.add(m.piece_id)

    return effective, anchored_ids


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


# Atomic beam unit: (width_k, tuple of (dr, dc, pid, rot))
BeamUnit = tuple[int, tuple[tuple[int, int, int, int], ...]]


def _build_top_row_units(
    pieces_by_id: dict[int, PieceRecord],
    available_ids: list[int],
    free_clusters: list[ClusterRecord],
    border_only_mode: bool,
) -> list[tuple[BeamUnit, set[int]]]:
    """Build atomic units (single border pieces + free 1xk border clusters) for Stage A Beam Search."""
    cluster_member_ids = {m.piece_id for cl in free_clusters for m in cl.members}
    units: list[tuple[BeamUnit, set[int]]] = []

    # 1. Unclustered single border pieces
    for pid in available_ids:
        if pid in cluster_member_ids:
            continue
        p = pieces_by_id[pid]
        for rot in ROTATIONS:
            et = _rotated_edge_types(p, rot)
            ei = _rotated_edge_internal(p, rot)
            if not ei[0] and et[0] == 0:
                units.append(((1, ((0, 0, pid, rot),)), {pid}))

    # 2. Free-floating clusters that have a flat contiguous top border row
    for cl in free_clusters:
        cl_pids = {m.piece_id for m in cl.members}
        for g_rot in ROTATIONS:
            members = _rotated_cluster_members(cl, g_rot)
            min_r = min(m[0] for m in members)
            shifted = [(r - min_r, c, pid, rot) for r, c, pid, rot in members]
            row0_members = sorted([m for m in shifted if m[0] == 0], key=lambda x: x[1])
            if not row0_members:
                continue
            if border_only_mode and len(row0_members) != len(shifted):
                continue
            # Row 0 must start at c=0 and be contiguous 0..k-1
            k = len(row0_members)
            if [m[1] for m in row0_members] != list(range(k)):
                continue
            # Every row-0 member must have an outer flat Top edge
            # (in border_only_mode, allow a promoted 1xk cluster if at least one member has an outer flat Top edge)
            flat_hits = 0
            valid = True
            for _, c, pid, rot in row0_members:
                et = _rotated_edge_types(pieces_by_id[pid], rot)
                ei = _rotated_edge_internal(pieces_by_id[pid], rot)
                if not ei[0] and et[0] == 0:
                    flat_hits += 1
                elif not border_only_mode:
                    valid = False
                    break
                if not border_only_mode and c > 0 and not ei[3] and et[3] == 0:
                    valid = False
                    break
                if not border_only_mode and c < k - 1 and not ei[1] and et[1] == 0:
                    valid = False
                    break
            if border_only_mode and flat_hits < (len(row0_members) if k == 1 else 1):
                valid = False
            if valid:
                units.append(((k, tuple(shifted)), cl_pids))

    return units


def _solve_top_row_beam(
    pieces_by_id: dict[int, PieceRecord],
    top_candidate_ids: list[int],
    free_clusters: list[ClusterRecord],
    locks: dict[tuple[int, int], LockedCell],
    cost_matrix: np.ndarray,
    best_buddies: np.ndarray,
    edge_to_idx: dict[tuple[int, int], int],
    max_cols_override: int | None = None,
    border_only_mode: bool = False,
    beam_width: int = BEAM_WIDTH,
) -> tuple[list[tuple[int, int, int, int, float, bool]], int]:
    """
    Stage A: Assemble row 0 from left to right using Beam Search (width=beam_width),
    treating 1xk border clusters as atomic rigid units.
    Returns (list of (row_off, col, piece_id, rotation_deg, edge_cost, is_bb), width).
    """
    beam_width = max(1, int(beam_width))
    row0_locks = {c: v for (r, c), v in locks.items() if r == 0}
    max_locked_col = max((c for (_, c) in locks.keys()), default=-1)
    locked_elsewhere = {v.piece_id for (r, _), v in locks.items() if r > 0}
    locked_row0_ids = {v.piece_id for v in row0_locks.values()}

    available_ids = [
        pid for pid in top_candidate_ids if pid not in locked_elsewhere and pid not in locked_row0_ids
    ]
    natural_max = max(max_locked_col + 1, len(available_ids) + len(row0_locks))
    if max_cols_override is not None and max_cols_override > 0:
        max_width = max(max_locked_col + 1, max_cols_override)
    else:
        max_width = natural_max
    if max_width == 0:
        return [], 0

    units = _build_top_row_units(pieces_by_id, available_ids, free_clusters, border_only_mode)

    def unit_left_edge(unit: BeamUnit) -> tuple[int, int]:
        _, mems = unit
        m0 = next(m for m in mems if m[0] == 0 and m[1] == 0)
        return (m0[2], orig_edge(3, m0[3]))

    def unit_right_edge(unit: BeamUnit) -> tuple[int, int]:
        k, mems = unit
        mk = next(m for m in mems if m[0] == 0 and m[1] == k - 1)
        return (mk[2], orig_edge(1, mk[3]))

    def unit_right_is_flat(unit: BeamUnit) -> bool:
        pid, eidx = unit_right_edge(unit)
        e = next(x for x in pieces_by_id[pid].edges if x.edge_index == eidx)
        return (not e.is_internal) and e.edge_type == 0

    def unit_left_is_flat(unit: BeamUnit) -> bool:
        pid, eidx = unit_left_edge(unit)
        e = next(x for x in pieces_by_id[pid].edges if x.edge_index == eidx)
        return (not e.is_internal) and e.edge_type == 0

    # Beam state: (total_cost, next_col, seq_placements, used_ids)
    initial_states: list[tuple[float, int, list[tuple[int, int, int, int, float, bool]], set[int]]] = []

    if 0 in row0_locks:
        lk = row0_locks[0]
        initial_states.append((0.0, 1, [(0, 0, lk.piece_id, lk.rotation_deg, 0.0, True)], {lk.piece_id}))
    else:
        corners: list[tuple[BeamUnit, set[int]]] = []
        non_corners: list[tuple[BeamUnit, set[int]]] = []
        for u, upids in units:
            if u[0] > max_width:
                continue
            if any(c in row0_locks for c in range(u[0])):
                continue
            if unit_left_is_flat(u):
                corners.append((u, upids))
            else:
                non_corners.append((u, upids))
        starts = corners if corners else non_corners
        for u, upids in starts[: max(beam_width * 2, 20)]:
            seq = [(dr, dc, pid, rot, 0.0, False) for dr, dc, pid, rot in u[1]]
            initial_states.append((0.0, u[0], seq, set(upids)))

    if not initial_states:
        return [], 0

    beam = initial_states[: max(beam_width * 2, len(initial_states))]
    complete_states: list[tuple[float, int, list[tuple[int, int, int, int, float, bool]], set[int]]] = []

    for _ in range(max_width):
        next_beam: list[tuple[float, int, list[tuple[int, int, int, int, float, bool]], set[int]]] = []
        for total_cost, col, seq, used in beam:
            if col >= max_width:
                complete_states.append((total_cost, col, seq, used))
                continue

            # Find piece sitting at (0, col - 1)
            prev_m = next((m for m in seq if m[0] == 0 and m[1] == col - 1), None)
            if prev_m is None:
                continue
            _, _, prev_pid, prev_rot, _, _ = prev_m
            prev_et = _rotated_edge_types(pieces_by_id[prev_pid], prev_rot)
            prev_ei = _rotated_edge_internal(pieces_by_id[prev_pid], prev_rot)
            prev_right_idx = edge_to_idx[(prev_pid, orig_edge(1, prev_rot))]

            if (
                not border_only_mode
                and (not prev_ei[1])
                and prev_et[1] == 0
                and col > max(row0_locks.keys(), default=-1)
            ):
                if col >= max_locked_col + 1 and (
                    max_cols_override is None or col >= max_cols_override
                ):
                    complete_states.append((total_cost, col, seq, used))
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
                        col + 1,
                        seq + [(0, col, lk.piece_id, lk.rotation_deg, c_val, is_bb)],
                        used | {lk.piece_id},
                    )
                )
            else:
                placed_any = False
                for u, upids in units:
                    k, mems = u
                    if col + k > max_width:
                        continue
                    if upids & used:
                        continue
                    if any((col + c_off) in row0_locks for c_off in range(k)):
                        continue
                    if not border_only_mode and unit_left_is_flat(u):
                        continue
                    curr_left_idx = edge_to_idx[unit_left_edge(u)]
                    c_val = float(cost_matrix[prev_right_idx, curr_left_idx])
                    if not math.isfinite(c_val):
                        continue
                    placed_any = True
                    is_bb = bool(best_buddies[prev_right_idx, curr_left_idx])
                    added = [
                        (dr, col + dc, pid, rot, c_val if (dr == 0 and dc == 0) else 0.0, is_bb if (dr == 0 and dc == 0) else True)
                        for dr, dc, pid, rot in mems
                    ]
                    next_beam.append((total_cost + c_val, col + k, seq + added, used | upids))
                if not placed_any and col >= max(row0_locks.keys(), default=-1) + 1:
                    complete_states.append((total_cost, col, seq, used))

        if not next_beam:
            break
        next_beam.sort(key=lambda item: (item[0] / float(max(item[1] - 1, 1)), -item[1]))
        beam = next_beam[:beam_width]

    candidates_final = beam + complete_states
    if not candidates_final:
        return [], 0

    def covers_row0_locks(seq: list[tuple[int, int, int, int, float, bool]]) -> bool:
        placed_r0_cols = {m[1] for m in seq if m[0] == 0}
        return all(c in placed_r0_cols for c in row0_locks)

    def is_closed_right(col: int, seq: list[tuple[int, int, int, int, float, bool]]) -> bool:
        last_m = next((m for m in seq if m[0] == 0 and m[1] == col - 1), None)
        if last_m is None:
            return False
        _, _, pid, rot, _, _ = last_m
        et = _rotated_edge_types(pieces_by_id[pid], rot)
        ei = _rotated_edge_internal(pieces_by_id[pid], rot)
        return (not ei[1]) and et[1] == 0

    def avg_cost(total_c: float, col: int) -> float:
        return total_c / float(max(col - 1, 1))

    covering = [item for item in candidates_final if covers_row0_locks(item[2])]
    pool = covering if covering else candidates_final

    if border_only_mode:
        pool.sort(key=lambda item: (-item[1], avg_cost(item[0], item[1])))
        _, cur_col, chosen_seq, used_set = pool[0]
        chosen_seq = list(chosen_seq)
        used_set = set(used_set)
        # Append remaining unplaced flat pieces/clusters atomically on row 0
        while cur_col < max_width:
            rem_units = [(u, upids) for u, upids in units if not (upids & used_set) and cur_col + u[0] <= max_width]
            if not rem_units:
                break
            prev_m = next((m for m in chosen_seq if m[0] == 0 and m[1] == cur_col - 1), None)
            best_choice: tuple[float, BeamUnit, set[int], bool] | None = None
            if prev_m is not None:
                prev_right_idx = edge_to_idx[(prev_m[2], orig_edge(1, prev_m[3]))]
                for u, upids in rem_units:
                    curr_left_idx = edge_to_idx[unit_left_edge(u)]
                    c_val = float(cost_matrix[prev_right_idx, curr_left_idx])
                    is_bb = bool(best_buddies[prev_right_idx, curr_left_idx])
                    if best_choice is None or c_val < best_choice[0]:
                        best_choice = (c_val, u, upids, is_bb)
            if best_choice is None:
                u, upids = rem_units[0]
                best_choice = (INF, u, upids, False)
            c_val, u, upids, is_bb = best_choice
            k, mems = u
            for dr, dc, pid, rot in mems:
                chosen_seq.append((dr, cur_col + dc, pid, rot, c_val if (dr == 0 and dc == 0) else 0.0, is_bb if (dr == 0 and dc == 0) else True))
            used_set |= upids
            cur_col += k
        width = max(cur_col, max_locked_col + 1)
        return chosen_seq, width

    closed_pool = [
        item
        for item in pool
        if item[1] >= 2
        and is_closed_right(item[1], item[2])
        and (max_cols_override is None or item[1] >= max_cols_override)
    ]
    if closed_pool:
        closed_pool.sort(key=lambda item: (avg_cost(item[0], item[1]), -item[1]))
        _, width, chosen_seq, _ = closed_pool[0]
    else:
        pool.sort(key=lambda item: (-item[1], avg_cost(item[0], item[1])))
        _, width, chosen_seq, _ = pool[0]
    width = max(width, max_locked_col + 1)
    if max_cols_override is not None and max_cols_override > 0:
        width = max(width, max_cols_override)
    return chosen_seq, width


def _solve_board_hole(
    pieces: list[PieceRecord],
    pieces_by_id: dict[int, PieceRecord],
    locks: dict[tuple[int, int], LockedCell],
    raw_locks_count: int,
    free_clusters: list[ClusterRecord],
    free_cluster_pids: set[int],
    cost_matrix: np.ndarray,
    best_buddies: np.ndarray,
    edge_to_idx: dict[tuple[int, int], int],
    board_context: BoardContextState,
    w_shape: float,
    w_color: float,
    w_ref: float,
    w_frontier: float,
    strict_frontier_types: bool,
    t0: float,
) -> SolveResponse:
    """
    Wavefront (Most-Constrained-First + Best-First Margin) Solver for filling
    holes in an incomplete photographed puzzle board using:
    1. Pairwise piece-to-piece cost (matcher.build_cost_matrix).
    2. Frontier boundary curve + CIELAB color + tab/blank type against occupied board edges.
    3. Lighting-calibrated reference prior (mean LAB + 4-edge directional gradient).
    4. Configurable outer_borders flat-edge constraints.
    """
    rows = board_context.grid_rows
    cols = board_context.grid_cols
    outer = board_context.outer_borders
    total_pieces = len(pieces)

    hole_set: set[tuple[int, int]] = set()
    occupied_set: set[tuple[int, int]] = set()
    ignored_set: set[tuple[int, int]] = set()
    for r in range(rows):
        row_st = board_context.cell_states[r] if r < len(board_context.cell_states) else []
        for c in range(cols):
            st = row_st[c] if c < len(row_st) else "occupied"
            if st == "hole":
                hole_set.add((r, c))
            elif st == "ignored":
                ignored_set.add((r, c))
            else:
                occupied_set.add((r, c))

    # Precompute piece mean LAB and per-edge mean LAB (4x3)
    p_idx_map = {p.id: i for i, p in enumerate(pieces)}
    n_p = len(pieces)
    p_mean_labs = np.array([p.mean_lab for p in pieces], dtype=np.float64)
    p_edge_labs = np.zeros((n_p, 4, 3), dtype=np.float64)
    for i, p in enumerate(pieces):
        for e in p.edges:
            if e.colors:
                p_edge_labs[i, e.edge_index] = np.mean(np.asarray(e.colors, dtype=np.float64), axis=0)
            else:
                p_edge_labs[i, e.edge_index] = p_mean_labs[i]

    # Precompute normalized reference prior cost: (r, c) -> np.ndarray(n_p, 4)
    ref_cost_raw: dict[tuple[int, int], np.ndarray] = {}
    all_ref_vals: list[np.ndarray] = []
    if w_ref > 1e-6 and board_context.cell_priors:
        for pr in board_context.cell_priors:
            pos = (pr.row, pr.col)
            if pos not in hole_set or len(pr.ref_mean_lab) != 3 or len(pr.ref_edge_lab) != 4:
                continue
            r_mean = np.asarray(pr.ref_mean_lab, dtype=np.float64)
            r_edges = np.asarray(pr.ref_edge_lab, dtype=np.float64)  # (4, 3)
            mean_d = np.linalg.norm(p_mean_labs - r_mean[None, :], axis=1)  # (n_p,)
            mat = np.zeros((n_p, 4), dtype=np.float64)
            for ri, rot in enumerate(ROTATIONS):
                edge_sum = np.zeros(n_p, dtype=np.float64)
                for d in range(4):
                    oe = orig_edge(d, rot)
                    edge_sum += np.linalg.norm(p_edge_labs[:, oe, :] - r_edges[d][None, :], axis=1)
                mat[:, ri] = 0.4 * mean_d + 0.6 * (edge_sum * 0.25)
            ref_cost_raw[pos] = mat
            all_ref_vals.append(mat.ravel())

    ref_cost_norm: dict[tuple[int, int], np.ndarray] = {}
    if all_ref_vals:
        concat_ref = np.concatenate(all_ref_vals)
        ref_std = float(np.std(concat_ref))
        if ref_std < 1e-6:
            ref_std = float(np.mean(concat_ref)) if float(np.mean(concat_ref)) > 1e-6 else 1.0
        for pos, mat in ref_cost_raw.items():
            ref_cost_norm[pos] = mat / ref_std

    # Precompute frontier cost: (r, c, d) -> np.ndarray(n_p, 4)
    frontier_by_cell: dict[tuple[int, int], list[BoardFrontierEdge]] = {}
    for fe in board_context.frontier_edges:
        pos = (fe.row, fe.col)
        if pos in hole_set:
            frontier_by_cell.setdefault(pos, []).append(fe)

    w_sum = float(w_shape) + float(w_color)
    ws = float(w_shape) / w_sum if w_sum > 1e-9 else 0.7
    wc = float(w_color) / w_sum if w_sum > 1e-9 else 0.3

    f_raw_shape: dict[tuple[int, int, int], np.ndarray] = {}
    f_raw_color: dict[tuple[int, int, int], np.ndarray] = {}
    f_type_pen: dict[tuple[int, int, int], np.ndarray] = {}
    f_conf: dict[tuple[int, int, int], float] = {}
    shape_samples: list[float] = []
    color_samples: list[float] = []

    for fe in board_context.frontier_edges:
        key = (fe.row, fe.col, fe.direction)
        if (fe.row, fe.col) not in hole_set:
            continue
        has_geom = len(fe.curve) == 50 and len(fe.colors) == 50
        f_curve_rev: np.ndarray | None = None
        f_col_rev: np.ndarray | None = None
        if has_geom:
            fc = np.asarray(fe.curve, dtype=np.float64)[::-1].copy()
            fc[:, 0] = fe.length - fc[:, 0]
            fc[:, 1] = -fc[:, 1]
            f_curve_rev = fc
            f_col_rev = np.asarray(fe.colors, dtype=np.float64)[::-1]

        s_mat = np.full((n_p, 4), np.inf, dtype=np.float64)
        c_mat = np.full((n_p, 4), np.inf, dtype=np.float64)
        t_mat = np.zeros((n_p, 4), dtype=np.float64)

        for pi, p in enumerate(pieces):
            e_by_idx = {e.edge_index: e for e in p.edges}
            for ri, rot in enumerate(ROTATIONS):
                pe = e_by_idx[orig_edge(fe.direction, rot)]
                if pe.is_internal or pe.edge_type == 0:
                    t_mat[pi, ri] = INF
                    continue
                if fe.expected_piece_edge_type != 0 and pe.edge_type != fe.expected_piece_edge_type:
                    t_mat[pi, ri] = INF if strict_frontier_types else 4.0
                if has_geom and f_curve_rev is not None and f_col_rev is not None and math.isfinite(t_mat[pi, ri]):
                    pc = np.asarray(pe.curve, dtype=np.float64)
                    pcol = np.asarray(pe.colors, dtype=np.float64)
                    if pc.shape == f_curve_rev.shape and pcol.shape == f_col_rev.shape:
                        ds = float(np.sqrt(np.mean(np.sum((pc - f_curve_rev) ** 2, axis=1))))
                        dc = float(np.mean(np.linalg.norm(pcol - f_col_rev, axis=1)))
                        s_mat[pi, ri] = ds
                        c_mat[pi, ri] = dc
                        shape_samples.append(ds)
                        color_samples.append(dc)

        f_raw_shape[key] = s_mat
        f_raw_color[key] = c_mat
        f_type_pen[key] = t_mat
        f_conf[key] = float(fe.confidence)

    f_std_s = float(np.std(shape_samples)) if shape_samples else 1.0
    if f_std_s < 1e-6:
        f_std_s = float(np.mean(shape_samples)) if (shape_samples and float(np.mean(shape_samples)) > 1e-6) else 1.0
    f_std_c = float(np.std(color_samples)) if color_samples else 1.0
    if f_std_c < 1e-6:
        f_std_c = float(np.mean(color_samples)) if (color_samples and float(np.mean(color_samples)) > 1e-6) else 1.0

    frontier_cost_mat: dict[tuple[int, int, int], np.ndarray] = {}
    for key in f_type_pen:
        t_mat = f_type_pen[key]
        s_mat = f_raw_shape[key]
        c_mat = f_raw_color[key]
        conf_w = f_conf[key]
        out_m = t_mat.copy()
        geom_ok = np.isfinite(t_mat) & np.isfinite(s_mat) & np.isfinite(c_mat)
        out_m[geom_ok] += conf_w * (ws * (s_mat[geom_ok] / f_std_s) + wc * (c_mat[geom_ok] / f_std_c))
        frontier_cost_mat[key] = out_m

    def outer_flat_ok(r: int, c: int, et: list[int], ei: list[bool]) -> bool:
        if r == 0 and outer.top:
            if ei[0] or et[0] != 0:
                return False
        elif (not ei[0]) and et[0] == 0:
            return False

        if r == rows - 1 and outer.bottom:
            if ei[2] or et[2] != 0:
                return False
        elif (not ei[2]) and et[2] == 0:
            return False

        if c == 0 and outer.left:
            if ei[3] or et[3] != 0:
                return False
        elif (not ei[3]) and et[3] == 0:
            return False

        if c == cols - 1 and outer.right:
            if ei[1] or et[1] != 0:
                return False
        elif (not ei[1]) and et[1] == 0:
            return False
        return True

    def count_outer_edges(r: int, c: int) -> int:
        cnt = 0
        if r == 0 and outer.top:
            cnt += 1
        if r == rows - 1 and outer.bottom:
            cnt += 1
        if c == 0 and outer.left:
            cnt += 1
        if c == cols - 1 and outer.right:
            cnt += 1
        return cnt

    placed: dict[tuple[int, int], tuple[int, int]] = {}
    used_ids: set[int] = set()
    cell_meta: dict[tuple[int, int], GridCell] = {}

    for pos, lk in locks.items():
        r, c = pos
        if 0 <= r < rows and 0 <= c < cols:
            placed[pos] = (lk.piece_id, lk.rotation_deg)
            used_ids.add(lk.piece_id)
            cell_meta[pos] = GridCell(
                row=r,
                col=c,
                piece_id=lk.piece_id,
                rotation_deg=lk.rotation_deg,
                confidence="high",
                locked=True,
                score=0.0,
                cell_status="piece",
                candidates=[
                    CandidateItem(
                        piece_id=lk.piece_id,
                        rotation_deg=lk.rotation_deg,
                        score=0.0,
                        is_best_buddy=True,
                    )
                ],
            )

    PlacementAction = tuple[float, int, int, bool, float, list[tuple[int, int, int, int]]]

    def evaluate_hole(
        r: int, c: int, cur_placed: dict[tuple[int, int], tuple[int, int]], cur_used: set[int]
    ) -> tuple[list[PlacementAction], int]:
        nbs = []
        for d_self, d_nb, dr, dc in ((0, 2, -1, 0), (1, 3, 0, 1), (2, 0, 1, 0), (3, 1, 0, -1)):
            np_pos = (r + dr, c + dc)
            if np_pos in cur_placed:
                nbs.append((d_self, d_nb, np_pos[0], np_pos[1]))
        f_edges = frontier_by_cell.get((r, c), [])
        r_mat = ref_cost_norm.get((r, c))

        actions: list[PlacementAction] = []
        # 1. Single unclustered pieces
        for pid, p in pieces_by_id.items():
            if pid in cur_used or pid in free_cluster_pids:
                continue
            pi = p_idx_map[pid]
            for ri, rot in enumerate(ROTATIONS):
                et = _rotated_edge_types(p, rot)
                ei = _rotated_edge_internal(p, rot)
                if not outer_flat_ok(r, c, et, ei):
                    continue
                total_c = 0.0
                valid = True
                any_bb = False
                max_edge_c = 0.0
                for d_self, d_nb, nr, nc in nbs:
                    nb_pid, nb_rot = cur_placed[(nr, nc)]
                    e_self = edge_to_idx[(pid, orig_edge(d_self, rot))]
                    e_nb = edge_to_idx[(nb_pid, orig_edge(d_nb, nb_rot))]
                    cv = float(cost_matrix[e_self, e_nb])
                    if not math.isfinite(cv):
                        valid = False
                        break
                    total_c += cv
                    if cv > max_edge_c:
                        max_edge_c = cv
                    if bool(best_buddies[e_self, e_nb]):
                        any_bb = True
                if not valid:
                    continue
                for fe in f_edges:
                    fc = float(frontier_cost_mat[(r, c, fe.direction)][pi, ri])
                    if not math.isfinite(fc):
                        valid = False
                        break
                    fc_w = w_frontier * fc
                    total_c += fc_w
                    if fc_w > max_edge_c:
                        max_edge_c = fc_w
                if not valid:
                    continue
                if r_mat is not None:
                    total_c += w_ref * float(r_mat[pi, ri])
                actions.append((total_c, pid, rot, any_bb, max_edge_c, [(r, c, pid, rot)]))

        # 2. Free-floating rigid clusters inside hole_set
        for cl in free_clusters:
            cl_pids = {m.piece_id for m in cl.members}
            if cl_pids & cur_used:
                continue
            for g_rot in ROTATIONS:
                rel_members = _rotated_cluster_members(cl, g_rot)
                abs_members = [(r + dr, c + dc, pid, rot) for dr, dc, pid, rot in rel_members]
                m_pos_set = {(ar, ac) for ar, ac, _, _ in abs_members}
                fits = True
                for ar, ac, _, _ in abs_members:
                    if (ar, ac) not in hole_set or (ar, ac) in cur_placed:
                        fits = False
                        break
                if not fits:
                    continue
                total_c = 0.0
                touching = 0
                any_bb = False
                max_edge_c = 0.0
                valid = True
                for ar, ac, pid, rot in abs_members:
                    p = pieces_by_id[pid]
                    pi = p_idx_map[pid]
                    ri = ROTATIONS.index(rot)
                    et = _rotated_edge_types(p, rot)
                    ei = _rotated_edge_internal(p, rot)
                    if not outer_flat_ok(ar, ac, et, ei):
                        valid = False
                        break
                    for d_self, d_nb, dr, dc in ((0, 2, -1, 0), (1, 3, 0, 1), (2, 0, 1, 0), (3, 1, 0, -1)):
                        nb_pos = (ar + dr, ac + dc)
                        if nb_pos in m_pos_set:
                            continue
                        if nb_pos in cur_placed:
                            nb_pid, nb_rot = cur_placed[nb_pos]
                            e_self = edge_to_idx[(pid, orig_edge(d_self, rot))]
                            e_nb = edge_to_idx[(nb_pid, orig_edge(d_nb, nb_rot))]
                            cv = float(cost_matrix[e_self, e_nb])
                            if not math.isfinite(cv):
                                valid = False
                                break
                            total_c += cv
                            touching += 1
                            if cv > max_edge_c:
                                max_edge_c = cv
                            if bool(best_buddies[e_self, e_nb]):
                                any_bb = True
                    if not valid:
                        break
                    for fe in frontier_by_cell.get((ar, ac), []):
                        fc = float(frontier_cost_mat[(ar, ac, fe.direction)][pi, ri])
                        if not math.isfinite(fc):
                            valid = False
                            break
                        total_c += w_frontier * fc
                        touching += 1
                    if not valid:
                        break
                    rm = ref_cost_norm.get((ar, ac))
                    if rm is not None:
                        total_c += w_ref * float(rm[pi, ri])
                if not valid:
                    continue
                equiv = total_c / float(max(touching, 1)) * float(max(len(nbs) + len(f_edges), 1))
                if touching >= 2:
                    equiv *= 0.92
                anchor_m = next((m for m in abs_members if m[0] == r and m[1] == c), abs_members[0])
                actions.append((equiv, anchor_m[2], anchor_m[3], any_bb, max_edge_c, abs_members))

        actions.sort(key=lambda x: x[0])
        return actions, len(nbs) + len(f_edges)

    # Wavefront filling loop with bounded backtracking
    history: list[tuple[tuple[int, int], int, list[PlacementAction], list[tuple[int, int]], list[int]]] = []
    tried_per_pos: dict[tuple[int, int], int] = {}
    failed_empty: set[tuple[int, int]] = set()
    backtracks_used = 0

    while len(used_ids) < total_pieces:
        open_holes = [pos for pos in hole_set if pos not in placed and pos not in failed_empty]
        if not open_holes:
            break

        # Score constraint degree for every open hole (Most-Constrained-First)
        scored_holes: list[tuple[float, tuple[int, int]]] = []
        for r, c in open_holes:
            n_nb = sum(1 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if (r + dr, c + dc) in placed)
            n_fr = len(frontier_by_cell.get((r, c), []))
            n_out = count_outer_edges(r, c)
            deg = 2.0 * n_nb + 1.5 * n_fr + 1.0 * n_out
            scored_holes.append((deg, (r, c)))
        scored_holes.sort(key=lambda x: (-x[0], x[1][0], x[1][1]))
        top_holes = [pos for _, pos in scored_holes[:12]]

        best_pick: tuple[float, float, tuple[int, int], list[PlacementAction], int] | None = None
        dead_end_pos: tuple[int, int] | None = None
        for pos in top_holes:
            acts, n_constr = evaluate_hole(pos[0], pos[1], placed, used_ids)
            start_ch = tried_per_pos.get(pos, 0)
            if start_ch >= len(acts):
                if dead_end_pos is None:
                    dead_end_pos = pos
                continue
            s1 = acts[start_ch][0]
            s2 = acts[start_ch + 1][0] if (start_ch + 1) < len(acts) else (s1 * 2.0 + 1.0)
            margin = s2 / (abs(s1) + 1e-6)
            if best_pick is None or (margin, -s1) > (best_pick[0], -best_pick[1]):
                best_pick = (margin, s1, pos, acts, n_constr)

        if best_pick is not None:
            _, _, pos, acts, n_constr = best_pick
            ch = tried_per_pos.get(pos, 0)
            score, _, _, any_bb, max_edge_c, abs_members = acts[ch]
            top5 = [
                CandidateItem(piece_id=a[1], rotation_deg=a[2], score=round(a[0], 4), is_best_buddy=a[3])
                for a in acts[ch : ch + 5]
            ]
            conf = _confidence_from_candidates(top5, n_constr, max_edge_c)
            p_coords: list[tuple[int, int]] = []
            p_pids: list[int] = []
            for ar, ac, apid, arot in abs_members:
                placed[(ar, ac)] = (apid, arot)
                used_ids.add(apid)
                p_coords.append((ar, ac))
                p_pids.append(apid)
                is_anchor = (ar == pos[0] and ac == pos[1])
                cell_meta[(ar, ac)] = GridCell(
                    row=ar,
                    col=ac,
                    piece_id=apid,
                    rotation_deg=arot,
                    confidence=conf if is_anchor else "high",
                    locked=False,
                    score=round(score, 4),
                    cell_status="piece",
                    candidates=top5
                    if is_anchor
                    else [
                        CandidateItem(
                            piece_id=apid,
                            rotation_deg=arot,
                            score=round(score, 4),
                            is_best_buddy=any_bb,
                        )
                    ],
                )
            history.append((pos, ch, acts, p_coords, p_pids))
            continue

        # Dead end: bounded backtrack to nearest Medium/Low unlocked decision
        bt_target = -1
        if backtracks_used < MAX_BACKTRACKS:
            for h_i in range(len(history) - 1, -1, -1):
                h_pos, h_ch, h_acts, _, _ = history[h_i]
                h_cell = cell_meta.get(h_pos)
                if h_cell is None or h_cell.locked:
                    continue
                if h_cell.confidence in ("medium", "low") and (h_ch + 1) < min(len(h_acts), 3):
                    bt_target = h_i
                    break
        if bt_target >= 0:
            backtracks_used += 1
            h_pos, h_ch, _, _, _ = history[bt_target]
            for _ in range(len(history) - 1, bt_target - 1, -1):
                p_pos, _, _, p_coords, p_pids = history.pop()
                for pr, pc in p_coords:
                    if (pr, pc) not in locks:
                        placed.pop((pr, pc), None)
                    cell_meta.pop((pr, pc), None)
                for ppid in p_pids:
                    used_ids.discard(ppid)
                if p_pos != h_pos:
                    tried_per_pos.pop(p_pos, None)
            tried_per_pos[h_pos] = h_ch + 1
            failed_empty.clear()
            continue

        if dead_end_pos is not None:
            failed_empty.add(dead_end_pos)
        else:
            break

    cells: list[GridCell] = []
    placed_count = 0
    for r in range(rows):
        for c in range(cols):
            pos = (r, c)
            if pos in cell_meta:
                cell = cell_meta[pos]
                if cell.piece_id is not None:
                    placed_count += 1
                cells.append(cell)
            elif pos in ignored_set:
                cells.append(
                    GridCell(
                        row=r,
                        col=c,
                        piece_id=None,
                        confidence="low",
                        locked=False,
                        cell_status="ignored",
                    )
                )
            elif pos in occupied_set:
                cells.append(
                    GridCell(
                        row=r,
                        col=c,
                        piece_id=None,
                        confidence="high",
                        locked=False,
                        cell_status="occupied",
                    )
                )
            else:
                cells.append(
                    GridCell(
                        row=r,
                        col=c,
                        piece_id=None,
                        confidence="low",
                        locked=False,
                        cell_status="empty",
                    )
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SolveResponse(
        rows=rows,
        cols=cols,
        cells=cells,
        placed_count=placed_count,
        total_pieces=total_pieces,
        locked_count=raw_locks_count,
        backtracks_used=backtracks_used,
        elapsed_ms=round(elapsed_ms, 1),
        mode_used="board_hole",
    )


def solve_puzzle(
    pieces: list[PieceRecord],
    locked_grid: dict[str, LockedCell],
    mode: Literal["auto", "border_only", "grid_2d", "board_hole"] = "auto",
    target_cols: int | None = None,
    clusters: list[ClusterRecord] | None = None,
    w_shape: float = 0.7,
    w_color: float = 0.3,
    length_tol: float = 0.12,
    beam_width: int = BEAM_WIDTH,
    board_context: BoardContextState | None = None,
    w_ref: float = 0.35,
    w_frontier: float = 0.65,
    strict_frontier_types: bool = False,
) -> SolveResponse:
    """
    Step 5: Global Auto-Assembly Solver with unified rigid Cluster support.
    - Propagates locks within anchored clusters.
    - Places free-floating 1xk border clusters atomically in Stage A.
    - Places free-floating arbitrary-shape clusters atomically across all 4 rotations in Stage B/C.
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
            mode_used="grid_2d" if mode == "auto" else mode,
        )

    pieces_by_id = {p.id: p for p in pieces}
    raw_locks = _parse_locks(locked_grid, set(pieces_by_id.keys()))

    valid_clusters: list[ClusterRecord] = []
    for cl in clusters or []:
        if len(cl.members) >= 2 and all(m.piece_id in pieces_by_id for m in cl.members):
            valid_clusters.append(cl)

    locks, anchored_cluster_ids = _propagate_cluster_locks(raw_locks, valid_clusters)
    free_clusters = [cl for cl in valid_clusters if cl.id not in anchored_cluster_ids]
    free_cluster_pids = {m.piece_id for cl in free_clusters for m in cl.members}

    cost_matrix, best_buddies, edge_to_idx = build_cost_matrix(
        pieces,
        w_shape=w_shape,
        w_color=w_color,
        length_tol=length_tol,
    )

    flat_piece_ids = [
        p.id
        for p in pieces
        if any((not e.is_internal) and e.edge_type == 0 for e in p.edges)
    ]

    has_valid_board = (
        board_context is not None
        and board_context.hole_count > 0
        and len(board_context.cell_states) == board_context.grid_rows
    )

    if mode == "auto":
        has_lower_locks = any(r > 0 for (r, _) in locks)
        if has_valid_board:
            mode_used: Literal["border_only", "grid_2d", "board_hole"] = "board_hole"
        elif (
            len(flat_piece_ids) >= 0.85 * float(total_pieces)
            and not has_lower_locks
            and target_cols is None
        ):
            mode_used = "border_only"
        else:
            mode_used = "grid_2d"
    else:
        mode_used = mode

    if mode_used == "board_hole" and has_valid_board and board_context is not None:
        return _solve_board_hole(
            pieces=pieces,
            pieces_by_id=pieces_by_id,
            locks=locks,
            raw_locks_count=len(raw_locks),
            free_clusters=free_clusters,
            free_cluster_pids=free_cluster_pids,
            cost_matrix=cost_matrix,
            best_buddies=best_buddies,
            edge_to_idx=edge_to_idx,
            board_context=board_context,
            w_shape=w_shape,
            w_color=w_color,
            w_ref=w_ref,
            w_frontier=w_frontier,
            strict_frontier_types=strict_frontier_types,
            t0=t0,
        )

    max_locked_col = max((c for (_, c) in locks), default=-1)
    max_locked_row = max((r for (r, _) in locks), default=-1)

    top_seq: list[tuple[int, int, int, int, float, bool]] = []
    width = 0
    if flat_piece_ids or any(r == 0 for (r, _) in locks):
        beam_cap = (
            max(target_cols, max_locked_col + 1)
            if (target_cols is not None and target_cols > 0)
            else (
                max(total_pieces, max_locked_col + 1)
                if mode_used == "border_only"
                else None
            )
        )
        top_seq, width = _solve_top_row_beam(
            pieces_by_id,
            flat_piece_ids,
            free_clusters,
            locks,
            cost_matrix,
            best_buddies,
            edge_to_idx,
            max_cols_override=beam_cap,
            border_only_mode=(mode_used == "border_only"),
            beam_width=beam_width,
        )

    if width <= 0:
        width = max(
            target_cols or 0,
            int(round(math.sqrt(total_pieces))),
            max_locked_col + 1,
            1,
        )
        top_seq = []

    if mode_used == "border_only":
        max_top_col = max((m[1] for m in top_seq), default=-1)
        width = max(max_top_col + 1, max_locked_col + 1, 1)
        rows = 1
    else:
        width = max(target_cols or 0, width, max_locked_col + 1, 1)
        max_top_row = max((m[0] for m in top_seq), default=0)
        rows = max(math.ceil(total_pieces / float(width)), max_locked_row + 1, max_top_row + 1, 1)

    placed: dict[tuple[int, int], tuple[int, int]] = {
        pos: (lk.piece_id, lk.rotation_deg) for pos, lk in locks.items()
    }
    used_ids: set[int] = {lk.piece_id for lk in locks.values()}
    cell_meta: dict[tuple[int, int], GridCell] = {}

    seeded_positions: set[tuple[int, int]] = set()
    for dr, col, pid, rot, edge_cost, is_bb in top_seq:
        if (dr, col) in locks:
            lk = locks[(dr, col)]
            seeded_positions.add((dr, col))
            cell_meta[(dr, col)] = GridCell(
                row=dr,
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
            continue
        if pid in used_ids:
            continue
        placed[(dr, col)] = (pid, rot)
        used_ids.add(pid)
        seeded_positions.add((dr, col))

    # Placement action: (score, anchor_pid, anchor_rot, any_bb, max_edge_c, all_members_list)
    # where all_members_list = [(abs_r, abs_c, pid, rot), ...]
    PlacementAction = tuple[float, int, int, bool, float, list[tuple[int, int, int, int]]]

    def evaluate_cell_actions(
        r: int,
        c: int,
        current_placed: dict[tuple[int, int], tuple[int, int]],
        current_used: set[int],
        include_clusters: bool = True,
    ) -> tuple[list[PlacementAction], int]:
        single_neighbors: list[tuple[int, int, int, int]] = []
        for dir_self, dir_nb, dr, dc in (
            (0, 2, -1, 0),
            (3, 1, 0, -1),
            (1, 3, 0, 1),
            (2, 0, 1, 0),
        ):
            nb_pos = (r + dr, c + dc)
            if nb_pos in current_placed:
                single_neighbors.append((dir_self, dir_nb, nb_pos[0], nb_pos[1]))

        actions: list[PlacementAction] = []

        # 1. Unclustered single pieces
        for pid, p in pieces_by_id.items():
            if pid in current_used:
                continue
            if include_clusters and pid in free_cluster_pids:
                continue
            for rot in ROTATIONS:
                et = _rotated_edge_types(p, rot)
                ei = _rotated_edge_internal(p, rot)
                if mode_used == "border_only" and r == 0 and (ei[0] or et[0] != 0):
                    continue
                if r > 0 and (not ei[0]) and et[0] == 0:
                    continue
                if c > 0 and (not ei[3]) and et[3] == 0:
                    continue
                if c < width - 1 and (not ei[1]) and et[1] == 0:
                    continue
                if not single_neighbors:
                    actions.append((0.0, pid, rot, False, 0.0, [(r, c, pid, rot)]))
                    continue
                total_c = 0.0
                valid = True
                any_bb = False
                max_edge_c = 0.0
                for dir_self, dir_nb, nr, nc in single_neighbors:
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
                    actions.append((total_c, pid, rot, any_bb, max_edge_c, [(r, c, pid, rot)]))

        # 2. Free-floating rigid clusters across all 4 global rotations
        if include_clusters and mode_used != "border_only":
            for cl in free_clusters:
                cl_pids = {m.piece_id for m in cl.members}
                if cl_pids & current_used:
                    continue
                for g_rot in ROTATIONS:
                    rel_members = _rotated_cluster_members(cl, g_rot)
                    abs_members = [(r + dr, c + dc, pid, rot) for dr, dc, pid, rot in rel_members]
                    member_pos_set = {(ar, ac) for ar, ac, _, _ in abs_members}

                    # Bounds & collision check
                    fits = True
                    for ar, ac, _, _ in abs_members:
                        if ar < 0 or ar >= rows or ac < 0 or ac >= width:
                            fits = False
                            break
                        if (ar, ac) in current_placed or (ar, ac) in locks:
                            fits = False
                            break
                    if not fits:
                        continue

                    # Boundary edge constraints + neighbor cost aggregation
                    total_c = 0.0
                    touching = 0
                    any_bb = False
                    max_edge_c = 0.0
                    valid = True
                    for ar, ac, pid, rot in abs_members:
                        p = pieces_by_id[pid]
                        et = _rotated_edge_types(p, rot)
                        ei = _rotated_edge_internal(p, rot)
                        for dir_self, dir_nb, dr, dc in (
                            (0, 2, -1, 0),
                            (1, 3, 0, 1),
                            (2, 0, 1, 0),
                            (3, 1, 0, -1),
                        ):
                            nb_pos = (ar + dr, ac + dc)
                            if nb_pos in member_pos_set:
                                continue
                            # Outer flat edge must not face strictly into the interior
                            if not ei[dir_self] and et[dir_self] == 0:
                                if dir_self == 0 and ar > 0:
                                    valid = False
                                    break
                                if dir_self == 3 and ac > 0:
                                    valid = False
                                    break
                                if dir_self == 1 and ac < width - 1:
                                    valid = False
                                    break
                            if nb_pos in current_placed:
                                nb_pid, nb_rot = current_placed[nb_pos]
                                e_self = edge_to_idx[(pid, orig_edge(dir_self, rot))]
                                e_nb = edge_to_idx[(nb_pid, orig_edge(dir_nb, nb_rot))]
                                c_val = float(cost_matrix[e_self, e_nb])
                                if not math.isfinite(c_val):
                                    valid = False
                                    break
                                total_c += c_val
                                touching += 1
                                if c_val > max_edge_c:
                                    max_edge_c = c_val
                                if bool(best_buddies[e_self, e_nb]):
                                    any_bb = True
                        if not valid:
                            break
                    if not valid:
                        continue

                    if touching == 0:
                        if single_neighbors:
                            continue
                        equiv_score = 0.0
                    else:
                        bonus = 0.92 if touching >= 2 else 1.0
                        equiv_score = (total_c / float(touching)) * float(max(len(single_neighbors), 1)) * bonus

                    anchor_m = next((m for m in abs_members if m[0] == r and m[1] == c), abs_members[0])
                    actions.append((equiv_score, anchor_m[2], anchor_m[3], any_bb, max_edge_c, abs_members))

        actions.sort(key=lambda x: x[0])
        return actions, len(single_neighbors)

    # Populate top-5 candidates & confidence for seeded positions
    for sr, sc in sorted(seeded_positions):
        if (sr, sc) in locks:
            continue
        pid, rot = placed[(sr, sc)]
        placed.pop((sr, sc))
        used_ids.discard(pid)
        actions, n_nb = evaluate_cell_actions(sr, sc, placed, used_ids, include_clusters=False)
        placed[(sr, sc)] = (pid, rot)
        used_ids.add(pid)
        cands = [
            CandidateItem(piece_id=a[1], rotation_deg=a[2], score=round(a[0], 4), is_best_buddy=a[3])
            for a in actions[:5]
        ]
        max_edge_map = {(a[1], a[2]): a[4] for a in actions[:5]}
        if not any(ca.piece_id == pid and ca.rotation_deg == rot for ca in cands):
            cands.insert(0, CandidateItem(piece_id=pid, rotation_deg=rot, score=0.0, is_best_buddy=False))
            cands = cands[:5]
        else:
            cands.sort(key=lambda ca: (0 if (ca.piece_id == pid and ca.rotation_deg == rot) else 1, ca.score))
        conf = _confidence_from_candidates(cands, n_nb, max_edge_map.get((pid, rot), 99.0))
        cell_meta[(sr, sc)] = GridCell(
            row=sr,
            col=sc,
            piece_id=pid,
            rotation_deg=rot,
            confidence=conf,
            locked=False,
            score=cands[0].score if cands else None,
            candidates=cands,
        )

    # Stage B + Stage C: Fill remaining grid positions with atomic cluster placements & bounded backtracking
    fill_order: list[tuple[int, int]] = []
    if mode_used != "border_only":
        for r in range(rows):
            for c in range(width):
                if (r, c) in locks or (r, c) in seeded_positions:
                    continue
                fill_order.append((r, c))

    # History entry: (order_idx, choice_idx, actions, placed_coords_list, placed_pids_list)
    history: list[tuple[int, int, list[PlacementAction], list[tuple[int, int]], list[int]]] = []
    tried_per_slot: dict[int, int] = {}
    backtracks_used = 0
    idx = 0

    while idx < len(fill_order):
        r, c = fill_order[idx]
        if (r, c) in placed:
            idx += 1
            continue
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

        actions, n_nb = evaluate_cell_actions(r, c, placed, used_ids, include_clusters=True)
        start_choice = tried_per_slot.get(idx, 0)

        if start_choice < len(actions):
            score, _, _, any_bb, max_edge_c, abs_members = actions[start_choice]
            top5 = [
                CandidateItem(piece_id=a[1], rotation_deg=a[2], score=round(a[0], 4), is_best_buddy=a[3])
                for a in actions[start_choice : start_choice + 5]
            ]
            conf = _confidence_from_candidates(top5, n_nb, max_edge_c)
            p_coords: list[tuple[int, int]] = []
            p_pids: list[int] = []
            for ar, ac, apid, arot in abs_members:
                placed[(ar, ac)] = (apid, arot)
                used_ids.add(apid)
                p_coords.append((ar, ac))
                p_pids.append(apid)
                is_anchor = (ar == r and ac == c)
                cell_meta[(ar, ac)] = GridCell(
                    row=ar,
                    col=ac,
                    piece_id=apid,
                    rotation_deg=arot,
                    confidence=conf if is_anchor else "high",
                    locked=False,
                    score=round(score, 4),
                    candidates=top5
                    if is_anchor
                    else [
                        CandidateItem(
                            piece_id=apid,
                            rotation_deg=arot,
                            score=round(score, 4),
                            is_best_buddy=any_bb,
                        )
                    ],
                )
            history.append((idx, start_choice, actions, p_coords, p_pids))
            idx += 1
            continue

        # Dead end: bounded backtrack to nearest Medium/Low decision with untried alternative (up to #3)
        bt_target = -1
        if backtracks_used < MAX_BACKTRACKS:
            for h_i in range(len(history) - 1, -1, -1):
                h_idx, h_choice, h_actions, _, _ = history[h_i]
                h_pos = fill_order[h_idx]
                h_cell = cell_meta.get(h_pos)
                if h_cell is None or h_cell.locked:
                    continue
                if h_cell.confidence in ("medium", "low") and (h_choice + 1) < min(len(h_actions), 3):
                    bt_target = h_i
                    break

        if bt_target >= 0:
            backtracks_used += 1
            h_idx, h_choice, _, _, _ = history[bt_target]
            for _ in range(len(history) - 1, bt_target - 1, -1):
                p_idx, _, _, p_coords, p_pids = history.pop()
                for pr, pc in p_coords:
                    if (pr, pc) in placed and (pr, pc) not in locks:
                        placed.pop((pr, pc), None)
                    cell_meta.pop((pr, pc), None)
                for ppid in p_pids:
                    used_ids.discard(ppid)
                if p_idx > h_idx:
                    tried_per_slot.pop(p_idx, None)
            tried_per_slot[h_idx] = h_choice + 1
            idx = h_idx
            continue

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

    # Add locked cells metadata for every effective locked coordinate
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
        locked_count=len(raw_locks),
        backtracks_used=backtracks_used,
        elapsed_ms=round(elapsed_ms, 1),
        mode_used=mode_used,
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
                break

    if target_lab is not None:
        results.sort(key=lambda r: (r.color_distance if r.color_distance is not None else INF, r.piece_id))
    else:
        results.sort(key=lambda r: r.piece_id)

    return results
