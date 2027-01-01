from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import main as app_main
from app import mcp_server
from app.board_context import (
    auto_estimate_progress_corners,
    compute_warped_size,
    warp_quad,
)
from app.mcp_backend import LocalDiskBackend
from app.models import (
    BoardAnalyzeRequest,
    BoardCellUpdate,
    BoardCellsPatchRequest,
    BoardFrontierPatchRequest,
    EdgeData,
    OuterBorders,
    PieceRecord,
)
from app.solver import solve_puzzle
from app.storage import SessionStore


def _make_sky_reference(rows: int = 4, cols: int = 5, cell: int = 120) -> np.ndarray:
    """Create a rich textured reference puzzle: colorful sky on top, bridge-like pattern on bottom."""
    h, w = rows * cell, cols * cell
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Sky gradient top half (white-gray -> pale yellow -> warm orange)
    for y in range(h):
        t = y / float(max(h - 1, 1))
        b = int(np.clip(220 * (1 - t) + 50 * t, 0, 255))
        g = int(np.clip(215 * (1 - t) + 150 * t, 0, 255))
        r = int(np.clip(225 * (1 - t) + 240 * t, 0, 255))
        img[y, :] = (b, g, r)
    # Rich geometric texture on bottom 2 rows so SIFT/ORB auto-align locks cleanly
    rng = np.random.default_rng(42)
    for i in range(60):
        x = int(rng.integers(20, w - 20))
        y = int(rng.integers(h // 2 + 10, h - 10))
        rad = int(rng.integers(10, 34))
        col = tuple(int(v) for v in rng.integers(15, 240, size=3))
        cv2.circle(img, (x, y), rad, col, -1)
    # Golden bridge stripes
    for x in range(0, w, 40):
        cv2.line(img, (x, h // 2 + 20), (x + 25, h - 10), (30, 195, 255), 3)
    return img


def _make_incomplete_board(ref_bgr: np.ndarray, rows: int = 4, cols: int = 5, cell: int = 120) -> np.ndarray:
    """Expose brown wooden table in top 2 rows; keep bottom 2 rows assembled with tabs/blanks."""
    h, w = ref_bgr.shape[:2]
    wood_bgr = (42, 72, 118)  # dark warm brown table
    board = np.full((h, w, 3), wood_bgr, dtype=np.uint8)
    # Bottom 2 rows occupied
    split_y = 2 * cell
    board[split_y:, :] = ref_bgr[split_y:, :]

    # Carve alternating tab (+1 protruding up) and blank (-1 indented down) along frontier
    for c in range(cols):
        cx = c * cell + cell // 2
        if c % 2 == 0:
            # Occupied protrudes UP into row 1 -> hole (1,c) expects Blank (-1)
            cv2.circle(board, (cx, split_y - 18), 20, ref_bgr[split_y + 10, cx].tolist(), -1)
        else:
            # Wood indents DOWN into row 2 -> hole (1,c) expects Tab (+1)
            cv2.circle(board, (cx, split_y + 18), 20, wood_bgr, -1)
    return board


def _apply_perspective_tilt(board_bgr: np.ndarray) -> tuple[np.ndarray, list[list[float]]]:
    """Place board on a larger wood table canvas with slight perspective tilt."""
    bh, bw = board_bgr.shape[:2]
    ch, cw = bh + 200, bw + 240
    canvas = np.full((ch, cw, 3), (38, 66, 110), dtype=np.uint8)
    src = np.float32([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]])
    dst = np.float32(
        [
            [150, 95],
            [cw - 140, 80],
            [cw - 80, ch - 85],
            [90, ch - 70],
        ]
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(board_bgr, mat, (cw, ch), borderValue=(38, 66, 110))
    mask = cv2.warpPerspective(
        np.full((bh, bw), 255, dtype=np.uint8), mat, (cw, ch), borderValue=0
    )
    canvas[mask > 0] = warped[mask > 0]
    norm_corners = [[float(x / (cw - 1)), float(y / (ch - 1))] for x, y in dst]
    return canvas, norm_corners


def _make_synthetic_piece(
    pid: int, edge_types: list[int], lab: list[float], tmp_dir: Path
) -> PieceRecord:
    """Create a minimal valid PieceRecord with matching dummy crop PNG."""
    crop_path = tmp_dir / f"piece_{pid}.png"
    rgba = np.full((80, 80, 4), (240, 170, 60, 255), dtype=np.uint8)
    cv2.imwrite(str(crop_path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))

    xs = np.linspace(0.0, 200.0, 50)
    edges = []
    for idx, et in enumerate(edge_types):
        if et == 1:
            ys = 32.0 * np.exp(-((xs - 100.0) / 28.0) ** 2)
        elif et == -1:
            ys = -32.0 * np.exp(-((xs - 100.0) / 28.0) ** 2)
        else:
            ys = np.zeros(50)
        edges.append(
            EdgeData(
                edge_index=idx,
                edge_type=et,
                length=200.0,
                curve=[[round(float(x), 2), round(float(y), 2)] for x, y in zip(xs, ys)],
                colors=[[round(float(v), 2) for v in lab] for _ in range(50)],
            )
        )
    return PieceRecord(
        id=pid,
        batch_id=1,
        crop_url=f"/session_data/pieces/piece_{pid}.png",
        center_x=40.0,
        center_y=40.0,
        center_x_ratio=0.5,
        center_y_ratio=0.5,
        bbox=[0, 0, 80, 80],
        area=6400.0,
        edges=edges,
        mean_lab=lab,
        mean_hex="#f0aa3c",
    )


def test_legacy_state_backward_compatible(tmp_path: Path) -> None:
    legacy = {
        "next_batch_id": 1,
        "next_piece_id": 1,
        "next_cluster_id": 1,
        "batches": [],
        "pieces": [],
        "clusters": [],
        "locked_grid": {},
        "last_solve": None,
        "reference_board_url": "/session_data/reference_board.jpg?v=123",
    }
    (tmp_path / "state.json").write_text(json.dumps(legacy), encoding="utf-8")
    store = SessionStore(base_dir=tmp_path)
    st = store.get_state()
    assert st.board_context.grid_rows == 25
    assert st.board_context.grid_cols == 40
    assert st.board_context.outer_borders.top is True
    assert st.board_context.reference_url == "/session_data/reference_board.jpg?v=123"


def test_board_context_analyze_auto_align_and_solve(tmp_path: Path) -> None:
    rows, cols = 4, 5
    ref_bgr = _make_sky_reference(rows, cols, cell=120)
    board_flat = _make_incomplete_board(ref_bgr, rows, cols, cell=120)
    tilted_photo, true_corners = _apply_perspective_tilt(board_flat)

    # Check warp_quad + auto_estimate_progress_corners
    out_w, out_h, cell_px = compute_warped_size(rows, cols)
    ref_warped = warp_quad(ref_bgr, [[0, 0], [1, 0], [1, 1], [0, 1]], out_w, out_h)
    est_corners = auto_estimate_progress_corners(tilted_photo, ref_warped)
    assert est_corners is not None, "Auto-align should match textured bottom half"
    err = np.max(np.abs(np.array(est_corners) - np.array(true_corners)))
    assert err < 0.06, f"Corner estimation error too high: {err}"

    store = SessionStore(base_dir=tmp_path)
    store.set_reference_board(ref_bgr)
    bc = store.set_progress_board(tilted_photo)
    assert bc.progress_url is not None

    # Create 10 synthetic loose pieces matching top 2 rows (rows 0..1, cols 0..4)
    pieces_dir = store.pieces_dir
    for r in range(2):
        for c in range(cols):
            pid = r * cols + c + 1
            et_top = 0 if r == 0 else -1
            et_bottom = 1 if r == 0 else (-1 if c % 2 == 0 else 1)
            et_left = 0 if c == 0 else -1
            et_right = 0 if c == cols - 1 else 1
            # Approximate sky LAB color at that cell
            y_mid = int((r + 0.5) * 120)
            x_mid = int((c + 0.5) * 120)
            bgr_px = ref_bgr[y_mid, x_mid].astype(np.float32) / 255.0
            lab_px = cv2.cvtColor(bgr_px.reshape(1, 1, 3), cv2.COLOR_BGR2Lab)[0, 0].tolist()
            store.pieces[pid] = _make_synthetic_piece(pid, [et_top, et_right, et_bottom, et_left], lab_px, pieces_dir)
    store.next_piece_id = rows * cols + 1
    with store._lock, store._file_lock.acquire():
        store._save_locked()

    # Analyze using tapped brown wood sample inside row 0, col 2
    ctx = store.analyze_board(
        BoardAnalyzeRequest(
            grid_rows=rows,
            grid_cols=cols,
            reference_corners=[[0, 0], [1, 0], [1, 1], [0, 1]],
            progress_corners=true_corners,
            outer_borders=OuterBorders(top=True, right=True, bottom=True, left=True),
            table_bg_samples=[[0.5, 0.25]],
            bg_delta_e=18.0,
        )
    )
    assert ctx.hole_count == 10
    assert ctx.occupied_count == 10
    assert len(ctx.frontier_edges) == 5
    assert len(ctx.cell_priors) == 10

    # Verify alternating tab/blank detection along row 1 <-> row 2 frontier
    by_col = {fe.col: fe.expected_piece_edge_type for fe in ctx.frontier_edges if fe.row == 1}
    assert by_col[0] == -1
    assert by_col[1] == 1
    assert by_col[2] == -1
    assert by_col[3] == 1
    assert by_col[4] == -1

    # Patch a cell and frontier edge manually
    ctx = store.patch_board_cells(
        BoardCellsPatchRequest(updates=[BoardCellUpdate(row=0, col=0, state="ignored")])
    )
    assert ctx.cell_states[0][0] == "ignored"
    ctx = store.patch_board_cells(
        BoardCellsPatchRequest(updates=[BoardCellUpdate(row=0, col=0, state="hole")])
    )
    assert ctx.cell_states[0][0] == "hole"
    ctx = store.patch_board_frontier(
        BoardFrontierPatchRequest(row=1, col=0, direction=2, expected_piece_edge_type=-1)
    )
    assert any(fe.manual_override for fe in ctx.frontier_edges)

    # Solve with mode="board_hole"
    st = store.get_state()
    res = solve_puzzle(
        st.pieces,
        st.locked_grid,
        mode="board_hole",
        board_context=st.board_context,
    )
    assert res.mode_used == "board_hole"
    assert res.rows == rows and res.cols == cols
    assert res.placed_count >= 9
    occ_cells = [c for c in res.cells if c.cell_status == "occupied"]
    assert len(occ_cells) == 10
    assert all(c.piece_id is None for c in occ_cells)

    # MCP integration checks
    backend = LocalDiskBackend(base_dir=tmp_path)
    prev = mcp_server._backend
    mcp_server.set_backend(backend)
    try:
        m_res = mcp_server.run_solver(mode="board_hole", w_ref=0.4, w_frontier=0.7)
        assert m_res["mode_used"] == "board_hole"

        bc_out = mcp_server.get_board_context()
        assert len(bc_out) == 2
        assert bc_out[0].data[:2] == b"\xff\xd8"
        assert len(bc_out[0].data) < 350_000
        bc_meta = json.loads(bc_out[1])
        assert bc_meta["hole_count"] == 10

        bv_out = mcp_server.render_board_view()
        assert bv_out[0].data[:2] == b"\xff\xd8"

        cp_out = mcp_server.render_candidate_previews(row=1, col=1)
        assert cp_out[0].data[:2] == b"\xff\xd8"

        fe_upd = mcp_server.update_board_frontier_edge(1, 0, 2, -1)
        assert fe_upd["updated"] is True
    finally:
        mcp_server.set_backend(prev)


def test_board_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SKYSOLVER_AUTH_USER", "")
    monkeypatch.setenv("SKYSOLVER_AUTH_PASSWORD", "")
    old_store = app_main.store
    app_main.store = SessionStore(base_dir=tmp_path)
    try:
        client = TestClient(app_main.app)
        ref_bgr = _make_sky_reference(4, 5, cell=100)
        board_flat = _make_incomplete_board(ref_bgr, 4, 5, cell=100)
        ok_r, buf_r = cv2.imencode(".jpg", ref_bgr)
        ok_p, buf_p = cv2.imencode(".jpg", board_flat)
        assert ok_r and ok_p

        r1 = client.post(
            "/api/reference-board",
            files={"file": ("ref.jpg", buf_r.tobytes(), "image/jpeg")},
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/api/board/progress",
            files={"file": ("prog.jpg", buf_p.tobytes(), "image/jpeg")},
        )
        assert r2.status_code == 200
        assert r2.json()["progress_url"] is not None

        r3 = client.post(
            "/api/board/analyze",
            json={
                "grid_rows": 4,
                "grid_cols": 5,
                "reference_corners": [[0, 0], [1, 0], [1, 1], [0, 1]],
                "progress_corners": [[0, 0], [1, 0], [1, 1], [0, 1]],
                "outer_borders": {"top": True, "right": True, "bottom": True, "left": True},
                "table_bg_samples": [[0.5, 0.25]],
                "bg_delta_e": 18.0,
            },
        )
        assert r3.status_code == 200
        data = r3.json()
        assert data["hole_count"] == 10
        assert data["occupied_count"] == 10

        r4 = client.delete("/api/board/progress")
        assert r4.status_code == 200
        assert r4.json()["progress_url"] is None
    finally:
        app_main.store = old_store
