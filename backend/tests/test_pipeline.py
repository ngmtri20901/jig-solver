from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))


def _edge_poly(
    p0: np.ndarray,
    p1: np.ndarray,
    edge_type: int,
    tab_offset: float = 0.0,
    tab_amp: float = 0.24,
    n_pts: int = 80,
) -> np.ndarray:
    """Generate a single edge from p0 to p1 with optional Gaussian tab/blank bulge."""
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    u = vec / length
    # Outward normal for clockwise square in image coords (x right, y down)
    n_out = np.array([u[1], -u[0]], dtype=np.float64)
    ts = np.linspace(0.0, 1.0, n_pts, endpoint=False)
    pts = np.zeros((n_pts, 2), dtype=np.float64)
    for i, t in enumerate(ts):
        bulge = 0.0
        if edge_type != 0:
            center = 0.5 + tab_offset
            bulge = edge_type * (tab_amp * length) * np.exp(-((t - center) / 0.11) ** 2)
        pts[i] = p0 + u * (t * length) + n_out * bulge
    return pts


def _make_synthetic_tray_image(side: int = 120) -> bytes:
    """
    Build a 2x3 synthetic sky-gradient jigsaw puzzle on a dark-blue background.
    Rows: 2, Cols: 3.
    Horizontal internal edges (r, c)-(r, c+1) and vertical edges (r, c)-(r+1, c)
    use complementary tab/blank signs and distinct offsets so true mates are unique.
    """
    canvas_h, canvas_w = 640, 820
    # Dark blue HSV background (~H=110, S=220, V=110)
    bg_bgr = np.array([110, 45, 15], dtype=np.uint8)
    img = np.full((canvas_h, canvas_w, 3), bg_bgr, dtype=np.uint8)

    # Smooth sunset sky gradient (orange top-left -> pale yellow -> white-gray bottom-right)
    def sky_color_at(gx: float, gy: float) -> tuple[int, int, int]:
        # gx in [0, 3*side], gy in [0, 2*side]
        tx = np.clip(gx / (3.0 * side), 0.0, 1.0)
        ty = np.clip(gy / (2.0 * side), 0.0, 1.0)
        r = int(round(245 - 25 * ty + 5 * tx))
        g = int(round(145 + 75 * ty + 18 * tx))
        b = int(round(75 + 140 * ty + 25 * tx))
        return (int(np.clip(b, 0, 255)), int(np.clip(g, 0, 255)), int(np.clip(r, 0, 255)))

    # Edge specs per piece (row, col): (Top, Right, Bottom, Left)
    # Internal mating edges have opposite sign & identical tab_offset
    h_edges = {
        (0, 0): (1, -0.05),
        (0, 1): (-1, 0.06),
        (1, 0): (-1, 0.04),
        (1, 1): (1, -0.06),
    }
    v_edges = {
        (0, 0): (1, 0.05),
        (0, 1): (-1, -0.04),
        (0, 2): (1, -0.03),
    }

    offsets = [
        (110, 120),
        (360, 130),
        (610, 125),
        (115, 390),
        (365, 405),
        (615, 395),
    ]

    for idx, (r, c) in enumerate([(r, c) for r in range(2) for c in range(3)]):
        ox, oy = offsets[idx]
        half = side / 2.0
        tl = np.array([ox - half, oy - half])
        tr = np.array([ox + half, oy - half])
        br = np.array([ox + half, oy + half])
        bl = np.array([ox - half, oy + half])

        top_spec = (0, 0.0) if r == 0 else (-v_edges[(r - 1, c)][0], -v_edges[(r - 1, c)][1])
        right_spec = (0, 0.0) if c == 2 else h_edges[(r, c)]
        bottom_spec = (0, 0.0) if r == 1 else v_edges[(r, c)]
        left_spec = (0, 0.0) if c == 0 else (-h_edges[(r, c - 1)][0], -h_edges[(r, c - 1)][1])

        poly = np.vstack(
            [
                _edge_poly(tl, tr, top_spec[0], top_spec[1]),
                _edge_poly(tr, br, right_spec[0], right_spec[1]),
                _edge_poly(br, bl, bottom_spec[0], bottom_spec[1]),
                _edge_poly(bl, tl, left_spec[0], left_spec[1]),
            ]
        )
        poly_i = np.round(poly).astype(np.int32)

        piece_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        cv2.fillPoly(piece_mask, [poly_i], 255)

        # Fill piece with continuous sky gradient matching its true puzzle position
        ys, xs = np.nonzero(piece_mask > 0)
        gx_arr = c * side + (xs - (ox - half))
        gy_arr = r * side + (ys - (oy - half))
        tx = np.clip(gx_arr / (3.0 * side), 0.0, 1.0)
        ty = np.clip(gy_arr / (2.0 * side), 0.0, 1.0)
        red = np.clip(245 - 25 * ty + 5 * tx, 0, 255).astype(np.uint8)
        green = np.clip(145 + 75 * ty + 18 * tx, 0, 255).astype(np.uint8)
        blue = np.clip(75 + 140 * ty + 25 * tx, 0, 255).astype(np.uint8)
        img[ys, xs, 0] = blue
        img[ys, xs, 1] = green
        img[ys, xs, 2] = red

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_full_pipeline_and_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKYSOLVER_DATA_DIR", str(tmp_path / "session_data"))
    # Import fresh app pointed at tmp_path
    from fastapi.testclient import TestClient

    import app.main as main_mod
    from app.matcher import build_cost_matrix
    from app.storage import SessionStore

    main_mod.store = SessionStore(tmp_path / "session_data")
    client = TestClient(main_mod.app)

    # Health check
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    # Upload synthetic 2x3 sky puzzle
    img_bytes = _make_synthetic_tray_image(side=120)
    res = client.post(
        "/api/batches",
        files={"file": ("tray1.png", img_bytes, "image/png")},
        data={"h_min": "85", "h_max": "140", "s_min": "60", "v_min": "20"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    batch = data["batch"]
    new_pieces = data["new_pieces"]
    assert len(new_pieces) == 6
    assert batch["scale_factor"] > 1.0

    # Verify edge extraction: 4 corners (2 flat edges) and 2 edge-middle pieces (1 flat edge)
    flat_counts = sorted(
        sum(1 for e in p["edges"] if e["edge_type"] == 0) for p in new_pieces
    )
    assert flat_counts == [1, 1, 2, 2, 2, 2], f"Unexpected flat_counts: {flat_counts}"

    # Verify curve & color dimensions
    for p in new_pieces:
        assert len(p["edges"]) == 4
        for e in p["edges"]:
            assert len(e["curve"]) == 50
            assert len(e["colors"]) == 50

    # Persistence check: state.json exists and reloads cleanly
    state_json = tmp_path / "session_data" / "state.json"
    assert state_json.exists()
    reloaded = SessionStore(tmp_path / "session_data")
    assert len(reloaded.pieces) == 6

    # Matcher check: Best Buddies exist for true mating edges
    state = reloaded.get_state()
    cost_mat, best_buddies, _ = build_cost_matrix(state.pieces)
    assert cost_mat.shape == (24, 24)
    assert int(np.sum(best_buddies)) >= 2

    # Run solver
    solve_res = client.post("/api/solve")
    assert solve_res.status_code == 200, solve_res.text
    solved = solve_res.json()
    assert solved["placed_count"] == 6
    assert solved["total_pieces"] == 6
    assert solved["rows"] * solved["cols"] >= 6
    assert solved["elapsed_ms"] < 2000.0
    assert any(len(c["candidates"]) >= 1 for c in solved["cells"] if c["piece_id"] is not None)

    # Lock a cell and re-solve
    first_cell = next(c for c in solved["cells"] if c["piece_id"] is not None)
    lock_res = client.post(
        "/api/grid/lock",
        json={
            "row": first_cell["row"],
            "col": first_cell["col"],
            "piece_id": first_cell["piece_id"],
            "rotation_deg": first_cell["rotation_deg"],
            "locked": True,
        },
    )
    assert lock_res.status_code == 200
    assert f"{first_cell['row']},{first_cell['col']}" in lock_res.json()

    solve2 = client.post("/api/solve")
    assert solve2.status_code == 200
    assert solve2.json()["locked_count"] == 1

    # Manual search for a corner piece (2 flat edges: top=0, left=0)
    search_res = client.post(
        "/api/search",
        json={"top": 0, "left": 0, "target_hex": "#f2b880"},
    )
    assert search_res.status_code == 200
    matches = search_res.json()
    assert len(matches) == 4  # 4 corners match (top=0, left=0) under some rotation

    # Patch a piece edge manually
    pid = new_pieces[0]["id"]
    orig_types = [e["edge_type"] for e in new_pieces[0]["edges"]]
    patched_types = [0 if orig_types[0] != 0 else 1] + orig_types[1:]
    patch_res = client.patch(f"/api/pieces/{pid}", json={"edge_types": patched_types})
    assert patch_res.status_code == 200
    assert [e["edge_type"] for e in patch_res.json()["edges"]] == patched_types

    # Resegment batch
    reseg_res = client.post(
        f"/api/batches/{batch['id']}/resegment",
        json={"h_min": 85, "h_max": 140, "s_min": 60, "v_min": 20},
    )
    assert reseg_res.status_code == 200
    assert len(reseg_res.json()["new_pieces"]) == 6

    # Delete a piece
    del_pid = reseg_res.json()["new_pieces"][0]["id"]
    del_res = client.delete(f"/api/pieces/{del_pid}")
    assert del_res.status_code == 200
    st_after = client.get("/api/state").json()
    assert len(st_after["pieces"]) == 5
