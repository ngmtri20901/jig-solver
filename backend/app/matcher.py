from __future__ import annotations

import numpy as np

from .models import PieceRecord


def build_cost_matrix(
    pieces: list[PieceRecord],
    w_shape: float = 0.7,
    w_color: float = 0.3,
    length_tol: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int]]:
    """
    Step 4: Pairwise compatibility matrix Cost[eA, eB] and Best Buddies detection.
    - Hard filter: opposite Tab/Blank types, length difference <= length_tol, different pieces.
    - D_shape: RMSE after reversing eB and rotating 180 deg (x' = L_B - x, y' = -y).
    - D_color: mean CIELAB Delta-E against reversed colors_B.
    - Normalized by std across valid pairs: Cost = w_shape * norm_shape + w_color * norm_color.
    - Best Buddies (mutual argmin) get 0.75x reward multiplier.
    """
    edge_to_idx: dict[tuple[int, int], int] = {}
    edge_records: list[tuple[int, int, float, np.ndarray, np.ndarray, bool]] = []

    for piece in pieces:
        for edge in sorted(piece.edges, key=lambda e: e.edge_index):
            idx = len(edge_records)
            edge_to_idx[(piece.id, edge.edge_index)] = idx
            edge_records.append(
                (
                    piece.id,
                    edge.edge_type,
                    float(edge.length),
                    np.asarray(edge.curve, dtype=np.float64),
                    np.asarray(edge.colors, dtype=np.float64),
                    bool(edge.is_internal),
                )
            )

    n_edges = len(edge_records)
    raw_shape = np.full((n_edges, n_edges), np.inf, dtype=np.float64)
    raw_color = np.full((n_edges, n_edges), np.inf, dtype=np.float64)
    cost_matrix = np.full((n_edges, n_edges), np.inf, dtype=np.float64)
    best_buddies = np.zeros((n_edges, n_edges), dtype=bool)

    if n_edges == 0:
        return cost_matrix, best_buddies, edge_to_idx

    for i in range(n_edges):
        pid_a, type_a, len_a, curve_a, colors_a, internal_a = edge_records[i]
        if internal_a or type_a == 0:
            continue
        for j in range(i + 1, n_edges):
            pid_b, type_b, len_b, curve_b, colors_b, internal_b = edge_records[j]
            if internal_b or pid_a == pid_b:
                continue
            if type_a + type_b != 0:
                continue
            max_len = max(len_a, len_b, 1e-6)
            if abs(len_a - len_b) / max_len > length_tol:
                continue

            # Reverse eB and rotate 180 deg: (x', y') = (L_B - x, -y)
            curve_b_rev = curve_b[::-1].copy()
            curve_b_rev[:, 0] = len_b - curve_b_rev[:, 0]
            curve_b_rev[:, 1] = -curve_b_rev[:, 1]

            sq_dists = np.sum((curve_a - curve_b_rev) ** 2, axis=1)
            d_shape = float(np.sqrt(np.mean(sq_dists)))

            colors_b_rev = colors_b[::-1]
            d_color = float(np.mean(np.linalg.norm(colors_a - colors_b_rev, axis=1)))

            raw_shape[i, j] = d_shape
            raw_shape[j, i] = d_shape
            raw_color[i, j] = d_color
            raw_color[j, i] = d_color

    valid_mask = np.isfinite(raw_shape)
    if np.any(valid_mask):
        valid_shape = raw_shape[valid_mask]
        valid_color = raw_color[valid_mask]

        std_shape = float(np.std(valid_shape))
        if std_shape < 1e-6:
            std_shape = float(np.mean(valid_shape)) if float(np.mean(valid_shape)) > 1e-6 else 1.0

        std_color = float(np.std(valid_color))
        if std_color < 1e-6:
            std_color = float(np.mean(valid_color)) if float(np.mean(valid_color)) > 1e-6 else 1.0

        w_sum = float(w_shape) + float(w_color)
        if w_sum <= 1e-9:
            ws, wc = 0.7, 0.3
        else:
            ws, wc = float(w_shape) / w_sum, float(w_color) / w_sum

        cost_matrix[valid_mask] = (
            ws * (raw_shape[valid_mask] / std_shape)
            + wc * (raw_color[valid_mask] / std_color)
        )

    # Best Buddies detection
    best_for = np.full(n_edges, -1, dtype=np.int32)
    for i in range(n_edges):
        row = cost_matrix[i]
        j_min = int(np.argmin(row))
        if np.isfinite(row[j_min]):
            best_for[i] = j_min

    for i in range(n_edges):
        j = int(best_for[i])
        if j > i and int(best_for[j]) == i:
            best_buddies[i, j] = True
            best_buddies[j, i] = True
            cost_matrix[i, j] *= 0.75
            cost_matrix[j, i] *= 0.75

    return cost_matrix, best_buddies, edge_to_idx
