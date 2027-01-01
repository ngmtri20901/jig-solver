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

    # Upload synthetic 2x3 sky puzzle (default auto_lab mode)
    img_bytes = _make_synthetic_tray_image(side=120)
    res = client.post(
        "/api/batches",
        files={"file": ("tray1.png", img_bytes, "image/png")},
        data={"mode": "auto_lab", "delta_e": "15", "shadow_suppress": "true"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    batch = data["batch"]
    new_pieces = data["new_pieces"]
    assert len(new_pieces) == 6
    assert batch["scale_factor"] > 1.0
    assert batch["mask_url"] is not None
    assert batch["debug_stats"] is not None
    assert batch["debug_stats"]["kept"] == 6
    assert batch["debug_stats"]["raw_contours"] >= 6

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

    # Run solver with explicit grid_2d and target_cols
    solve_res = client.post("/api/solve", json={"mode": "grid_2d", "target_cols": 3})
    assert solve_res.status_code == 200, solve_res.text
    solved = solve_res.json()
    assert solved["placed_count"] == 6
    assert solved["total_pieces"] == 6
    assert solved["cols"] == 3
    assert solved["mode_used"] == "grid_2d"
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

    solve2 = client.post("/api/solve", json={"mode": "grid_2d", "target_cols": 3})
    assert solve2.status_code == 200
    assert solve2.json()["locked_count"] == 1

    # Clear all locks via DELETE /api/grid/locks
    clr_res = client.delete("/api/grid/locks")
    assert clr_res.status_code == 200
    assert clr_res.json() == {}
    assert client.get("/api/state").json()["locked_grid"] == {}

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

    # Resegment batch using sample_lab mode
    reseg_res = client.post(
        f"/api/batches/{batch['id']}/resegment",
        json={
            "mode": "sample_lab",
            "delta_e": 15.0,
            "shadow_suppress": True,
            "bg_samples": [[0.03, 0.03], [0.97, 0.97]],
        },
    )
    assert reseg_res.status_code == 200
    assert len(reseg_res.json()["new_pieces"]) == 6
    assert reseg_res.json()["batch"]["debug_stats"]["mode"] == "sample_lab"

    # Resegment batch using legacy hsv payload compatibility
    reseg_hsv = client.post(
        f"/api/batches/{batch['id']}/resegment",
        json={"h_min": 85, "h_max": 140, "s_min": 60, "v_min": 20},
    )
    assert reseg_hsv.status_code == 200
    assert len(reseg_hsv.json()["new_pieces"]) == 6
    assert reseg_hsv.json()["batch"]["debug_stats"]["mode"] == "hsv"

    # Delete a piece
    del_pid = reseg_hsv.json()["new_pieces"][0]["id"]
    del_res = client.delete(f"/api/pieces/{del_pid}")
    assert del_res.status_code == 200
    st_after = client.get("/api/state").json()
    assert len(st_after["pieces"]) == 5


def test_real_photo_auto_lab_regression() -> None:
    real_img_path = BACKEND_ROOT / "session_data" / "batches" / "batch_3_orig.jpg"
    if not real_img_path.exists():
        pytest.skip("Real sample photo batch_3_orig.jpg not present")

    from app.features import extract_piece_features, measure_core_side
    from app.models import EdgeData, PieceRecord, SegmentParams
    from app.segmentation import segment_batch
    from app.solver import solve_puzzle

    img_bgr = cv2.imread(str(real_img_path), cv2.IMREAD_COLOR)
    assert img_bgr is not None

    res = segment_batch(
        img_bgr,
        SegmentParams(mode="auto_lab", delta_e=15.0, shadow_suppress=True),
    )
    assert res.debug_stats.kept >= 27, f"Unexpected stats: {res.debug_stats}"
    assert res.debug_stats.elapsed_ms < 1000.0
    assert res.fg_mask.shape == img_bgr.shape[:2]
    assert len(res.rejected_merged_contours) >= 1, "Expected touching pair flagged red as Dinh?"

    # Compute tab-free core scale factor
    core_sides = [measure_core_side(it["contour"]) for it in res.pieces_meta]
    sf = 200.0 / max(float(np.median(core_sides)), 1.0)

    # Verify Tangent-Mod-90 orientation, 2-pass core box, and clean shadow-free LAB colors
    flat_pieces = 0
    corner_pieces = 0
    all_edge_L: list[float] = []
    pieces: list[PieceRecord] = []
    for idx, item in enumerate(res.pieces_meta, 1):
        _, edges, mean_lab, mean_hex = extract_piece_features(img_bgr, item["contour"], sf)
        assert len(edges) == 4
        lens = [e["length"] for e in edges]
        types = [e["edge_type"] for e in edges]
        assert min(lens) >= 120.0, f"Piece #{idx} has short edge (bad corner): lens={lens}"
        assert (max(lens) / min(lens)) <= 1.65, f"Piece #{idx} unbalanced edges: lens={lens}"
        flat_count = sum(1 for t in types if t == 0)
        if flat_count >= 1:
            flat_pieces += 1
        if flat_count >= 2:
            corner_pieces += 1
        for e in edges:
            for lab in e["colors"]:
                all_edge_L.append(float(lab[0]))
        pieces.append(
            PieceRecord(
                id=idx,
                batch_id=3,
                crop_url="",
                center_x=item["center_x"],
                center_y=item["center_y"],
                center_x_ratio=item["center_x_ratio"],
                center_y_ratio=item["center_y_ratio"],
                bbox=item["bbox"],
                area=item["area"],
                edges=[EdgeData.model_validate(e) for e in edges],
                mean_lab=mean_lab,
                mean_hex=mean_hex,
            )
        )

    assert flat_pieces == len(res.pieces_meta), (
        f"Expected all {len(res.pieces_meta)} pieces to have >=1 flat edge, got {flat_pieces}"
    )
    assert corner_pieces >= 1, "Expected at least 1 corner piece in batch_3_orig.jpg"

    p5_L = float(np.percentile(np.array(all_edge_L, dtype=np.float64), 5))
    assert p5_L >= 42.0, f"Edge color samples still shadow-contaminated: p5(L)={p5_L:.2f}"

    # Verify border_only mode assembles all 28 border pieces in a single 1 x N row
    sol = solve_puzzle(pieces, {}, mode="border_only")
    assert sol.mode_used == "border_only"
    assert sol.rows == 1
    assert sol.cols == len(pieces)
    assert sol.placed_count == len(pieces)


def test_core_side_consistent_border_vs_interior() -> None:
    """Core body side length stays consistent regardless of 2-tab corner vs 4-tab interior."""
    from app.features import measure_core_side

    side = 120.0
    half = side / 2.0
    tl = np.array([200 - half, 200 - half])
    tr = np.array([200 + half, 200 - half])
    br = np.array([200 + half, 200 + half])
    bl = np.array([200 - half, 200 + half])

    corner_poly = np.vstack(
        [
            _edge_poly(tl, tr, 0),
            _edge_poly(tr, br, 1),
            _edge_poly(br, bl, 1),
            _edge_poly(bl, tl, 0),
        ]
    )
    interior_poly = np.vstack(
        [
            _edge_poly(tl, tr, 1),
            _edge_poly(tr, br, 1),
            _edge_poly(br, bl, 1),
            _edge_poly(bl, tl, 1),
        ]
    )
    c_side = measure_core_side(np.round(corner_poly).astype(np.int32))
    i_side = measure_core_side(np.round(interior_poly).astype(np.int32))
    sf_c = 200.0 / c_side
    sf_i = 200.0 / i_side
    assert abs(sf_c - sf_i) / max(sf_c, sf_i) < 0.08, (
        f"Core scale mismatch: border={sf_c:.4f} (core={c_side:.1f}) vs interior={sf_i:.4f} (core={i_side:.1f})"
    )


def test_manual_l_shape_cluster_solver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Manual 3-piece rigid L-shape cluster stays intact and dissolves cleanly on delete."""
    monkeypatch.setenv("SKYSOLVER_DATA_DIR", str(tmp_path / "session_data"))
    from fastapi.testclient import TestClient

    import app.main as main_mod
    from app.storage import SessionStore

    main_mod.store = SessionStore(tmp_path / "session_data")
    client = TestClient(main_mod.app)

    img_bytes = _make_synthetic_tray_image(side=120)
    res = client.post(
        "/api/batches",
        files={"file": ("tray1.png", img_bytes, "image/png")},
        data={"mode": "auto_lab", "delta_e": "15", "shadow_suppress": "true"},
    )
    assert res.status_code == 200
    pieces = res.json()["new_pieces"]
    assert len(pieces) == 6
    # Pieces sorted in reading order: 1=(0,0), 2=(0,1), 3=(0,2), 4=(1,0), 5=(1,1), 6=(1,2)
    p1, p2, p4 = pieces[0]["id"], pieces[1]["id"], pieces[3]["id"]

    # Create rigid L-shape cluster: (0,0)=p1, (0,1)=p2, (1,0)=p4
    cl_res = client.post(
        "/api/clusters",
        json={
            "name": "L-Shape",
            "members": [
                {"dr": 0, "dc": 0, "piece_id": p1, "rotation_deg": 0},
                {"dr": 0, "dc": 1, "piece_id": p2, "rotation_deg": 0},
                {"dr": 1, "dc": 0, "piece_id": p4, "rotation_deg": 0},
            ],
        },
    )
    assert cl_res.status_code == 200, cl_res.text
    cl_id = cl_res.json()["id"]

    solve_res = client.post("/api/solve", json={"mode": "grid_2d", "target_cols": 3})
    assert solve_res.status_code == 200, solve_res.text
    solved = solve_res.json()
    assert solved["placed_count"] == 6
    pos_map = {c["piece_id"]: (c["row"], c["col"]) for c in solved["cells"] if c["piece_id"] is not None}
    assert pos_map[p1] in pos_map.values()
    # Check rigid Manhattan distance 1 from p1 to both p2 and p4
    d12 = abs(pos_map[p1][0] - pos_map[p2][0]) + abs(pos_map[p1][1] - pos_map[p2][1])
    d14 = abs(pos_map[p1][0] - pos_map[p4][0]) + abs(pos_map[p1][1] - pos_map[p4][1])
    assert d12 == 1 and d14 == 1, f"L-shape broken: p1={pos_map[p1]}, p2={pos_map[p2]}, p4={pos_map[p4]}"

    # Dissolve manual cluster -> pieces remain in pool
    del_res = client.delete(f"/api/clusters/{cl_id}")
    assert del_res.status_code == 200
    st = client.get("/api/state").json()
    assert len(st["clusters"]) == 0
    assert len(st["pieces"]) == 6


def test_real_photo_promote_cluster_to_30_border(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Promote the real touching 1x2 pair in batch_3_orig.jpg -> 30 pieces -> 1x30 border_only."""
    real_img_path = BACKEND_ROOT / "session_data" / "batches" / "batch_3_orig.jpg"
    if not real_img_path.exists():
        pytest.skip("Real sample photo batch_3_orig.jpg not present")

    monkeypatch.setenv("SKYSOLVER_DATA_DIR", str(tmp_path / "session_data"))
    from fastapi.testclient import TestClient

    import app.main as main_mod
    from app.storage import SessionStore

    main_mod.store = SessionStore(tmp_path / "session_data")
    client = TestClient(main_mod.app)

    img_bytes = real_img_path.read_bytes()
    res = client.post(
        "/api/batches",
        files={"file": ("batch3.jpg", img_bytes, "image/jpeg")},
        data={"mode": "auto_lab", "delta_e": "15", "shadow_suppress": "true"},
    )
    assert res.status_code == 200, res.text
    batch = res.json()["batch"]
    assert len(batch["piece_ids"]) == 28
    assert len(batch["merged_blobs"]) >= 1
    blob = batch["merged_blobs"][0]

    prom = client.post(
        f"/api/batches/{batch['id']}/promote-cluster",
        json={"blob_id": blob["blob_id"], "rows": 1, "cols": 2},
    )
    assert prom.status_code == 200, prom.text
    prom_data = prom.json()
    assert len(prom_data["new_pieces"]) == 2
    sub_ids = [p["id"] for p in prom_data["new_pieces"]]
    # Internal seam between the 2 sub-pieces must be marked is_internal=True
    assert any(e["is_internal"] for p in prom_data["new_pieces"] for e in p["edges"])

    solve_res = client.post("/api/solve", json={"mode": "border_only"})
    assert solve_res.status_code == 200, solve_res.text
    solved = solve_res.json()
    assert solved["mode_used"] == "border_only"
    assert solved["rows"] == 1
    assert solved["cols"] == 30
    assert solved["placed_count"] == 30

    pos_map = {c["piece_id"]: (c["row"], c["col"]) for c in solved["cells"] if c["piece_id"] is not None}
    c0, c1 = pos_map[sub_ids[0]], pos_map[sub_ids[1]]
    assert c0[0] == 0 and c1[0] == 0
    assert abs(c0[1] - c1[1]) == 1, f"Promoted 1x2 cluster split apart: {c0} vs {c1}"


def test_auth_session_7_days(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cookie session login protects /api/* and /session_data/* for 7 days."""
    monkeypatch.setenv("SKYSOLVER_AUTH_USER", "admin")
    monkeypatch.setenv("SKYSOLVER_AUTH_PASSWORD", "secret-sky-pass")
    monkeypatch.setenv("SKYSOLVER_SESSION_DAYS", "7")

    from fastapi.testclient import TestClient

    import app.main as main_mod
    from app.storage import SessionStore

    main_mod.store = SessionStore(tmp_path / "session_data")
    client = TestClient(main_mod.app)

    assert client.get("/api/health").status_code == 200
    me_anon = client.get("/api/auth/me").json()
    assert me_anon["auth_enabled"] is True
    assert me_anon["authenticated"] is False

    assert client.get("/api/state").status_code == 401
    assert client.post("/api/auth/login", json={"username": "admin", "password": "wrong"}).status_code == 401

    login_res = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "secret-sky-pass"},
    )
    assert login_res.status_code == 200
    assert login_res.json()["session_days"] == 7
    set_cookie = login_res.headers.get("set-cookie", "")
    assert "skysolver_session=" in set_cookie
    assert "max-age=604800" in set_cookie.lower()

    assert client.get("/api/state").status_code == 200
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/state").status_code == 401
