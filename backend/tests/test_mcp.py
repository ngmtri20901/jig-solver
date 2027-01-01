from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import mcp_server
from app.mcp_backend import LocalDiskBackend
from app.models import LockGridRequest, SegmentParams
from app.storage import SessionStore

REAL_BATCH_IMG = BACKEND_DIR / "session_data" / "batches" / "batch_3_orig.jpg"


def _make_synthetic_batch_bgr() -> np.ndarray:
    """Create a synthetic blue cloth tray containing 4 orange puzzle pieces."""
    img = np.full((600, 900, 3), (170, 90, 40), dtype=np.uint8)
    coords = [(120, 120), (420, 120), (120, 360), (420, 360)]
    for x, y in coords:
        # Rounded orange square with one small tab on the right
        cv2.rectangle(img, (x, y), (x + 120, y + 120), (50, 165, 240), -1)
        cv2.circle(img, (x + 132, y + 60), 20, (50, 165, 240), -1)
    return img


def _assert_valid_jpeg(raw: bytes, max_bytes: int = 350_000) -> np.ndarray:
    assert isinstance(raw, (bytes, bytearray))
    assert raw[:2] == b"\xff\xd8", "Output must be JPEG"
    assert len(raw) <= max_bytes, f"JPEG too large: {len(raw)} bytes"
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None
    return img


def test_session_store_cross_instance_sync(tmp_path: Path) -> None:
    store_a = SessionStore(base_dir=tmp_path)
    store_b = SessionStore(base_dir=tmp_path)

    img = _make_synthetic_batch_bgr()
    batch, pieces = store_a.add_batch(img, SegmentParams(mode="auto_lab"))
    assert batch.id == 1
    assert len(pieces) >= 2

    # store_b should automatically reload updated state.json via mtime_ns check
    st_b = store_b.get_state()
    assert len(st_b.batches) == 1
    assert len(st_b.pieces) == len(pieces)

    # Lock from store_b and verify store_a sees it
    store_b.set_grid_lock(
        LockGridRequest(row=0, col=0, piece_id=pieces[0].id, rotation_deg=0, locked=True)
    )
    st_a = store_a.get_state()
    assert "0,0" in st_a.locked_grid
    assert st_a.locked_grid["0,0"].piece_id == pieces[0].id

    # Reference board persists across stores
    url = store_a.set_reference_board(img)
    assert url.startswith("/session_data/reference_board.jpg")
    assert store_b.get_state().reference_board_url == url
    assert store_b.delete_reference_board() is True
    assert store_a.get_state().reference_board_url is None


def test_mcp_tools_and_visuals_synthetic(tmp_path: Path) -> None:
    backend = LocalDiskBackend(base_dir=tmp_path)
    img = _make_synthetic_batch_bgr()
    backend.store.add_batch(img, SegmentParams(mode="auto_lab"))

    prev = mcp_server._backend
    mcp_server.set_backend(backend)
    try:
        summary = mcp_server.get_pool_summary()
        assert summary["batches"] == 1
        assert summary["total_pieces"] >= 2

        # Contact sheet returns [Image, json]
        cs_out = mcp_server.get_contact_sheet(limit=25)
        assert len(cs_out) == 2
        _assert_valid_jpeg(cs_out[0].data)
        cs_meta = json.loads(cs_out[1])
        assert cs_meta["shown"] == summary["total_pieces"]

        pids = cs_meta["piece_ids"]
        # Update edges & search
        updated = mcp_server.update_piece_edges(pids[0], [0, 1, -1, 0])
        assert updated["edge_types"] == [0, 1, -1, 0]

        found = mcp_server.find_pieces_by_constraints(top=0, right=1, exclude_locked=True)
        assert found["total"] >= 1

        # Run solver with custom weights
        solve_meta = mcp_server.run_solver(
            mode="grid_2d", w_shape=0.8, w_color=0.2, length_tol=0.15, beam_width=6
        )
        assert solve_meta["placed_count"] >= 1

        # Board view & uncertain cells
        bv_out = mcp_server.render_board_view()
        _assert_valid_jpeg(bv_out[0].data)

        uncertain = mcp_server.get_uncertain_cells(confidence=["low", "medium", "high"], limit=5)
        assert uncertain["has_solve"] is True

        # Candidate 2x2 preview
        cp_out = mcp_server.render_candidate_previews(row=0, col=0)
        cp_img = _assert_valid_jpeg(cp_out[0].data)
        assert cp_img.shape[:2] == (960, 960)

        # Lock & unlock
        lk = mcp_server.lock_cell(0, 0, pids[0], 0)
        assert lk["locked_count"] == 1
        ulk = mcp_server.unlock_cell(0, 0)
        assert ulk["locked_count"] == 0

        # Tray locator
        loc_out = mcp_server.locate_pieces_on_tray([pids[0], pids[1]])
        assert len(loc_out) == 2
        _assert_valid_jpeg(loc_out[0].data)
        loc_meta = json.loads(loc_out[1])
        assert len(loc_meta["locations"]) == 2

        # Reference board upload & comparison
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        ref_path = tmp_path / "ref_upload.jpg"
        ref_path.write_bytes(buf.tobytes())
        ref_res = mcp_server.set_reference_board(image_path=str(ref_path))
        assert ref_res["reference_board_url"].startswith("/session_data/reference_board.jpg")
        rb_out = mcp_server.get_reference_board(compare_with_board=True)
        _assert_valid_jpeg(rb_out[0].data)

        # Resources
        assert "total_pieces" in mcp_server.resource_state_summary()
        assert "cells" in mcp_server.resource_grid_current()

        # Delete piece
        del_res = mcp_server.delete_piece(pids[-1])
        assert del_res["deleted"] is True
    finally:
        mcp_server.set_backend(prev)


@pytest.mark.skipif(not REAL_BATCH_IMG.exists(), reason="Real batch_3_orig.jpg not present")
def test_mcp_with_real_batch_photo(tmp_path: Path) -> None:
    img = cv2.imread(str(REAL_BATCH_IMG), cv2.IMREAD_COLOR)
    assert img is not None
    backend = LocalDiskBackend(base_dir=tmp_path)
    batch, pieces = backend.store.add_batch(
        img, SegmentParams(mode="auto_lab", delta_e=15.0, shadow_suppress=True)
    )
    assert len(pieces) >= 20

    prev = mcp_server._backend
    mcp_server.set_backend(backend)
    try:
        cs_out = mcp_server.get_contact_sheet(batch_id=batch.id, limit=25)
        _assert_valid_jpeg(cs_out[0].data)

        if batch.merged_blobs:
            mb_out = mcp_server.get_merged_blobs_preview(batch.id)
            _assert_valid_jpeg(mb_out[0].data)
            b0 = batch.merged_blobs[0]
            promo = mcp_server.promote_merged_blob(
                batch.id, b0.blob_id, b0.suggested_rows, b0.suggested_cols
            )
            assert len(promo["new_piece_ids"]) == b0.suggested_rows * b0.suggested_cols

        res = mcp_server.run_solver(mode="border_only")
        assert res["rows"] == 1
        assert res["placed_count"] >= 20

        bv_out = mcp_server.render_board_view()
        _assert_valid_jpeg(bv_out[0].data)
    finally:
        mcp_server.set_backend(prev)
