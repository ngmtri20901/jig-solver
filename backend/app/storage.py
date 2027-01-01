from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class _InterProcessFileLock:
    """Lightweight cross-process advisory lock using state.lock."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path

    @contextmanager
    def acquire(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+b") as fh:
            if os.name == "nt":
                fh.seek(0)
                if self.lock_path.stat().st_size == 0:
                    fh.write(b"0")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

from .board_context import (
    auto_estimate_progress_corners,
    build_wood_mask,
    classify_grid_cells,
    compute_reference_priors,
    compute_warped_size,
    extract_frontier_edges,
    render_board_mask_overlay,
    warp_quad,
)
from .features import extract_piece_features, extract_rect_cluster_features, measure_core_side
from .models import (
    BatchRecord,
    BoardAnalyzeRequest,
    BoardCellsPatchRequest,
    BoardContextState,
    BoardFrontierPatchRequest,
    ClusterMember,
    ClusterRecord,
    CreateClusterRequest,
    EdgeData,
    HSVParams,
    LockedCell,
    LockGridRequest,
    MergedBlobRecord,
    PieceRecord,
    PromoteClusterRequest,
    PromoteClusterResponse,
    SegmentParams,
    SolveResponse,
    StateResponse,
)
from .segmentation import render_annotated_image, segment_batch


class SessionStore:
    """Thread-safe and cross-process-safe local JSON + PNG persistence under session_data/."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        env_dir = os.environ.get("SKYSOLVER_DATA_DIR")
        self.base_dir = Path(base_dir or env_dir or "session_data").resolve()
        self.batches_dir = self.base_dir / "batches"
        self.pieces_dir = self.base_dir / "pieces"
        self.board_dir = self.base_dir / "board"
        self.state_path = self.base_dir / "state.json"
        self.reference_path = self.base_dir / "reference_board.jpg"
        self.board_ref_orig_path = self.board_dir / "reference_orig.jpg"
        self.board_ref_warped_path = self.board_dir / "reference_warped.jpg"
        self.board_prog_orig_path = self.board_dir / "progress_orig.jpg"
        self.board_prog_warped_path = self.board_dir / "progress_warped.jpg"
        self.board_prog_mask_path = self.board_dir / "progress_mask.png"
        self.board_wood_mask_path = self.board_dir / "wood_mask.png"
        self._file_lock = _InterProcessFileLock(self.base_dir / "state.lock")
        self._lock = threading.Lock()
        self._last_mtime_ns: int = -1

        self.batches: dict[int, BatchRecord] = {}
        self.pieces: dict[int, PieceRecord] = {}
        self.clusters: dict[int, ClusterRecord] = {}
        self.locked_grid: dict[str, LockedCell] = {}
        self.last_solve: SolveResponse | None = None
        self.reference_board_url: str | None = None
        self.board_context: BoardContextState = BoardContextState()
        self.next_batch_id: int = 1
        self.next_piece_id: int = 1
        self.next_cluster_id: int = 1

        self.ensure_dirs()
        self.load()

    def ensure_dirs(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.batches_dir.mkdir(parents=True, exist_ok=True)
        self.pieces_dir.mkdir(parents=True, exist_ok=True)
        self.board_dir.mkdir(parents=True, exist_ok=True)

    def _load_from_disk_locked(self) -> None:
        if not self.state_path.exists():
            self._last_mtime_ns = -1
            return
        try:
            st = self.state_path.stat()
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        self.next_batch_id = int(raw.get("next_batch_id", 1))
        self.next_piece_id = int(raw.get("next_piece_id", 1))
        self.next_cluster_id = int(raw.get("next_cluster_id", 1))
        self.batches = {
            int(b["id"]): BatchRecord.model_validate(b)
            for b in raw.get("batches", [])
        }
        self.pieces = {
            int(p["id"]): PieceRecord.model_validate(p)
            for p in raw.get("pieces", [])
        }
        self.clusters = {
            int(c["id"]): ClusterRecord.model_validate(c)
            for c in raw.get("clusters", [])
        }
        self.locked_grid = {
            k: LockedCell.model_validate(v)
            for k, v in raw.get("locked_grid", {}).items()
        }
        last_s = raw.get("last_solve")
        self.last_solve = SolveResponse.model_validate(last_s) if last_s else None
        self.reference_board_url = raw.get("reference_board_url") or None
        raw_bc = raw.get("board_context")
        self.board_context = (
            BoardContextState.model_validate(raw_bc) if raw_bc else BoardContextState()
        )
        if self.reference_board_url and not self.board_context.reference_url:
            self.board_context.reference_url = self.reference_board_url
        elif self.board_context.reference_url and not self.reference_board_url:
            self.reference_board_url = self.board_context.reference_url
        self._last_mtime_ns = st.st_mtime_ns

    def _sync_from_disk_locked(self) -> None:
        if not self.state_path.exists():
            return
        try:
            mtime_ns = self.state_path.stat().st_mtime_ns
        except OSError:
            return
        if mtime_ns != self._last_mtime_ns:
            self._load_from_disk_locked()

    def load(self) -> None:
        with self._lock, self._file_lock.acquire():
            self._load_from_disk_locked()

    def _save_locked(self) -> None:
        """Atomically persist state.json. Caller must hold self._lock and self._file_lock."""
        self.ensure_dirs()
        payload = {
            "next_batch_id": self.next_batch_id,
            "next_piece_id": self.next_piece_id,
            "next_cluster_id": self.next_cluster_id,
            "batches": [b.model_dump() for b in sorted(self.batches.values(), key=lambda x: x.id)],
            "pieces": [p.model_dump() for p in sorted(self.pieces.values(), key=lambda x: x.id)],
            "clusters": [c.model_dump() for c in sorted(self.clusters.values(), key=lambda x: x.id)],
            "locked_grid": {k: v.model_dump() for k, v in self.locked_grid.items()},
            "last_solve": self.last_solve.model_dump() if self.last_solve else None,
            "reference_board_url": self.reference_board_url,
            "board_context": self.board_context.model_dump(),
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.state_path)
        try:
            self._last_mtime_ns = self.state_path.stat().st_mtime_ns
        except OSError:
            self._last_mtime_ns = -1

    def get_state(self) -> StateResponse:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            return StateResponse(
                batches=sorted(self.batches.values(), key=lambda x: x.id),
                pieces=sorted(self.pieces.values(), key=lambda x: x.id),
                locked_grid=dict(self.locked_grid),
                last_solve=self.last_solve,
                clusters=sorted(self.clusters.values(), key=lambda x: x.id),
                reference_board_url=self.reference_board_url,
                board_context=self.board_context,
            )

    def _get_ref_orig_path_locked(self) -> Path | None:
        if self.board_ref_orig_path.exists():
            return self.board_ref_orig_path
        if self.reference_path.exists():
            return self.reference_path
        return None

    def set_reference_board(self, img_bgr: np.ndarray, max_dim: int = 1800) -> str:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            self.ensure_dirs()
            h, w = img_bgr.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / float(max(h, w))
                img_bgr = cv2.resize(
                    img_bgr,
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imwrite(str(self.reference_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(self.board_ref_orig_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            ts = int(datetime.now(timezone.utc).timestamp() * 1000)
            url = f"/session_data/reference_board.jpg?v={ts}"
            self.reference_board_url = url
            self.board_context.reference_url = url
            self._save_locked()
            return url

    def delete_reference_board(self) -> bool:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            existed = (
                self.reference_path.exists()
                or self.board_ref_orig_path.exists()
                or self.reference_board_url is not None
            )
            self.reference_path.unlink(missing_ok=True)
            self.board_ref_orig_path.unlink(missing_ok=True)
            self.board_ref_warped_path.unlink(missing_ok=True)
            self.reference_board_url = None
            self.board_context.reference_url = None
            self.board_context.cell_priors = []
            self._save_locked()
            return existed

    def set_progress_board(self, img_bgr: np.ndarray, max_dim: int = 2400) -> BoardContextState:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            self.ensure_dirs()
            h, w = img_bgr.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / float(max(h, w))
                img_bgr = cv2.resize(
                    img_bgr,
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imwrite(str(self.board_prog_orig_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            ts = int(datetime.now(timezone.utc).timestamp() * 1000)
            self.board_context.progress_url = f"/session_data/board/progress_orig.jpg?v={ts}"
            # Reset derived artifacts until analyzed
            self.board_context.progress_warped_url = None
            self.board_context.progress_mask_url = None
            self.board_context.cell_states = []
            self.board_context.frontier_edges = []
            self.board_context.cell_priors = []
            self.board_context.hole_count = 0
            self.board_context.occupied_count = 0
            self.board_prog_warped_path.unlink(missing_ok=True)
            self.board_prog_mask_path.unlink(missing_ok=True)
            self.board_wood_mask_path.unlink(missing_ok=True)
            self._save_locked()
            return self.board_context

    def delete_progress_board(self) -> BoardContextState:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            self.board_prog_orig_path.unlink(missing_ok=True)
            self.board_prog_warped_path.unlink(missing_ok=True)
            self.board_prog_mask_path.unlink(missing_ok=True)
            self.board_wood_mask_path.unlink(missing_ok=True)
            self.board_context.progress_url = None
            self.board_context.progress_warped_url = None
            self.board_context.progress_mask_url = None
            self.board_context.table_bg_samples = []
            self.board_context.cell_states = []
            self.board_context.frontier_edges = []
            self.board_context.cell_priors = []
            self.board_context.hole_count = 0
            self.board_context.occupied_count = 0
            self._save_locked()
            return self.board_context

    def auto_align_board(self) -> list[list[float]] | None:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            ref_path = self._get_ref_orig_path_locked()
            if ref_path is None or not self.board_prog_orig_path.exists():
                return None
            ref_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
            prog_bgr = cv2.imread(str(self.board_prog_orig_path), cv2.IMREAD_COLOR)
            if ref_bgr is None or prog_bgr is None:
                return None
            out_w, out_h, _ = compute_warped_size(
                self.board_context.grid_rows, self.board_context.grid_cols
            )
            ref_warped = warp_quad(ref_bgr, self.board_context.reference_corners, out_w, out_h)
            corners = auto_estimate_progress_corners(prog_bgr, ref_warped)
            if corners is not None:
                self.board_context.progress_corners = corners
                self._save_locked()
            return corners

    def analyze_board(self, req: BoardAnalyzeRequest) -> BoardContextState:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            self.ensure_dirs()
            if not self.board_prog_orig_path.exists():
                raise FileNotFoundError("Chưa tải ảnh bàn đang xếp (board_progress)")
            prog_bgr = cv2.imread(str(self.board_prog_orig_path), cv2.IMREAD_COLOR)
            if prog_bgr is None:
                raise ValueError("Không đọc được ảnh bàn đang xếp")

            out_w, out_h, cell_px = compute_warped_size(req.grid_rows, req.grid_cols)
            prog_warped = warp_quad(prog_bgr, req.progress_corners, out_w, out_h)
            cv2.imwrite(str(self.board_prog_warped_path), prog_warped, [cv2.IMWRITE_JPEG_QUALITY, 90])

            ref_warped: np.ndarray | None = None
            ref_path = self._get_ref_orig_path_locked()
            if ref_path is not None:
                ref_bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
                if ref_bgr is not None:
                    ref_warped = warp_quad(ref_bgr, req.reference_corners, out_w, out_h)
                    cv2.imwrite(
                        str(self.board_ref_warped_path), ref_warped, [cv2.IMWRITE_JPEG_QUALITY, 90]
                    )

            wood_mask = build_wood_mask(
                prog_warped, ref_warped, req.table_bg_samples, req.bg_delta_e, cell_px
            )
            cv2.imwrite(str(self.board_wood_mask_path), wood_mask)

            cell_states = classify_grid_cells(
                wood_mask,
                req.grid_rows,
                req.grid_cols,
                cell_px,
                prev_states=self.board_context.cell_states,
                preserve_manual=req.preserve_manual_cells,
            )

            existing_manual = {
                (fe.row, fe.col, fe.direction): fe
                for fe in self.board_context.frontier_edges
                if fe.manual_override
            }
            frontier_edges = extract_frontier_edges(
                prog_warped, wood_mask, cell_states, cell_px, existing_manual=existing_manual
            )
            cell_priors = compute_reference_priors(
                ref_warped,
                prog_warped,
                cell_states,
                cell_px,
                sorted(self.pieces.values(), key=lambda x: x.id),
            )

            overlay = render_board_mask_overlay(prog_warped, cell_states, frontier_edges, cell_px)
            cv2.imwrite(str(self.board_prog_mask_path), overlay)

            hole_count = sum(1 for row in cell_states for st in row if st == "hole")
            occ_count = sum(1 for row in cell_states for st in row if st == "occupied")
            ts = int(datetime.now(timezone.utc).timestamp() * 1000)

            self.board_context.grid_rows = req.grid_rows
            self.board_context.grid_cols = req.grid_cols
            self.board_context.reference_corners = req.reference_corners
            self.board_context.progress_corners = req.progress_corners
            self.board_context.outer_borders = req.outer_borders
            self.board_context.table_bg_samples = req.table_bg_samples[:10]
            self.board_context.bg_delta_e = req.bg_delta_e
            self.board_context.progress_warped_url = f"/session_data/board/progress_warped.jpg?v={ts}"
            self.board_context.progress_mask_url = f"/session_data/board/progress_mask.png?v={ts}"
            self.board_context.cell_states = cell_states
            self.board_context.frontier_edges = frontier_edges
            self.board_context.cell_priors = cell_priors
            self.board_context.hole_count = hole_count
            self.board_context.occupied_count = occ_count
            self._save_locked()
            return self.board_context

    def _recompute_board_derived_locked(self) -> None:
        if not self.board_prog_warped_path.exists():
            return
        prog_warped = cv2.imread(str(self.board_prog_warped_path), cv2.IMREAD_COLOR)
        if prog_warped is None:
            return
        wood_mask = (
            cv2.imread(str(self.board_wood_mask_path), cv2.IMREAD_GRAYSCALE)
            if self.board_wood_mask_path.exists()
            else np.zeros(prog_warped.shape[:2], dtype=np.uint8)
        )
        ref_warped = (
            cv2.imread(str(self.board_ref_warped_path), cv2.IMREAD_COLOR)
            if self.board_ref_warped_path.exists()
            else None
        )
        _, _, cell_px = compute_warped_size(
            self.board_context.grid_rows, self.board_context.grid_cols
        )
        existing_manual = {
            (fe.row, fe.col, fe.direction): fe
            for fe in self.board_context.frontier_edges
            if fe.manual_override
        }
        self.board_context.frontier_edges = extract_frontier_edges(
            prog_warped,
            wood_mask,
            self.board_context.cell_states,
            cell_px,
            existing_manual=existing_manual,
        )
        self.board_context.cell_priors = compute_reference_priors(
            ref_warped,
            prog_warped,
            self.board_context.cell_states,
            cell_px,
            sorted(self.pieces.values(), key=lambda x: x.id),
        )
        overlay = render_board_mask_overlay(
            prog_warped,
            self.board_context.cell_states,
            self.board_context.frontier_edges,
            cell_px,
        )
        cv2.imwrite(str(self.board_prog_mask_path), overlay)
        ts = int(datetime.now(timezone.utc).timestamp() * 1000)
        self.board_context.progress_mask_url = f"/session_data/board/progress_mask.png?v={ts}"
        self.board_context.hole_count = sum(
            1 for row in self.board_context.cell_states for st in row if st == "hole"
        )
        self.board_context.occupied_count = sum(
            1 for row in self.board_context.cell_states for st in row if st == "occupied"
        )

    def patch_board_cells(self, req: BoardCellsPatchRequest) -> BoardContextState:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            rows = self.board_context.grid_rows
            cols = self.board_context.grid_cols
            if len(self.board_context.cell_states) != rows:
                self.board_context.cell_states = [
                    ["occupied" for _ in range(cols)] for _ in range(rows)
                ]
            for upd in req.updates:
                if 0 <= upd.row < rows and 0 <= upd.col < cols:
                    self.board_context.cell_states[upd.row][upd.col] = upd.state
            self._recompute_board_derived_locked()
            self._save_locked()
            return self.board_context

    def patch_board_frontier(self, req: BoardFrontierPatchRequest) -> BoardContextState:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            found = False
            for fe in self.board_context.frontier_edges:
                if fe.row == req.row and fe.col == req.col and fe.direction == req.direction:
                    fe.expected_piece_edge_type = req.expected_piece_edge_type
                    fe.manual_override = True
                    fe.confidence = 1.0
                    found = True
                    break
            if not found:
                raise KeyError(
                    f"Không tìm thấy cạnh biên ({req.row}, {req.col}, dir={req.direction})"
                )
            if self.board_prog_warped_path.exists():
                prog_warped = cv2.imread(str(self.board_prog_warped_path), cv2.IMREAD_COLOR)
                if prog_warped is not None:
                    _, _, cell_px = compute_warped_size(
                        self.board_context.grid_rows, self.board_context.grid_cols
                    )
                    overlay = render_board_mask_overlay(
                        prog_warped,
                        self.board_context.cell_states,
                        self.board_context.frontier_edges,
                        cell_px,
                    )
                    cv2.imwrite(str(self.board_prog_mask_path), overlay)
                    ts = int(datetime.now(timezone.utc).timestamp() * 1000)
                    self.board_context.progress_mask_url = (
                        f"/session_data/board/progress_mask.png?v={ts}"
                    )
            self._save_locked()
            return self.board_context

    def _extract_and_store_batch(
        self, batch_id: int, img_bgr: np.ndarray, segment_params: SegmentParams, save_orig: bool
    ) -> tuple[BatchRecord, list[PieceRecord]]:
        orig_path = self.batches_dir / f"batch_{batch_id}_orig.jpg"
        ann_path = self.batches_dir / f"batch_{batch_id}_annotated.jpg"
        mask_path = self.batches_dir / f"batch_{batch_id}_mask.png"
        if save_orig:
            cv2.imwrite(str(orig_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

        seg_res = segment_batch(img_bgr, segment_params)
        seg_items = seg_res.pieces_meta
        scale_factor = seg_res.scale_factor
        # Override scale_factor using tab-free core body side length so border
        # batches (3 tabs) and interior batches (4 tabs) normalize identically.
        if seg_items:
            core_sides = [measure_core_side(item["contour"]) for item in seg_items]
            median_core = float(np.median(np.array(core_sides, dtype=np.float64)))
            scale_factor = 200.0 / max(median_core, 1.0)
        new_pieces: list[PieceRecord] = []

        cv2.imwrite(str(mask_path), seg_res.fg_mask)
        ts = int(datetime.now(timezone.utc).timestamp() * 1000)

        for item in seg_items:
            pid = self.next_piece_id
            self.next_piece_id += 1
            item["id"] = pid

            crop_rgba, edges_dict, mean_lab, mean_hex = extract_piece_features(
                img_bgr, item["contour"], scale_factor
            )
            crop_filename = f"piece_{pid}.png"
            crop_path = self.pieces_dir / crop_filename
            # OpenCV expects BGRA when writing PNG with alpha
            crop_bgra = cv2.cvtColor(crop_rgba, cv2.COLOR_RGBA2BGRA)
            cv2.imwrite(str(crop_path), crop_bgra)

            edges = [EdgeData.model_validate(ed) for ed in edges_dict]
            rec = PieceRecord(
                id=pid,
                batch_id=batch_id,
                crop_url=f"/session_data/pieces/{crop_filename}?v={ts}",
                center_x=round(float(item["center_x"]), 2),
                center_y=round(float(item["center_y"]), 2),
                center_x_ratio=round(float(item["center_x_ratio"]), 5),
                center_y_ratio=round(float(item["center_y_ratio"]), 5),
                bbox=item["bbox"],
                area=round(float(item["area"]), 2),
                edges=edges,
                mean_lab=mean_lab,
                mean_hex=mean_hex,
            )
            self.pieces[pid] = rec
            new_pieces.append(rec)

        # Persist merged_blobs metadata and contours for one-tap super-piece promotion
        h, w = img_bgr.shape[:2]
        med_area = max(float(seg_res.debug_stats.median_area), 1.0)
        merged_blobs: list[MergedBlobRecord] = []
        blobs_contours_map: dict[str, list[list[int]]] = {}
        merged_blob_ids: list[int] = []
        for idx, cnt in enumerate(seg_res.rejected_merged_contours, 1):
            bx, by, bw, bh = cv2.boundingRect(cnt)
            b_area = float(cv2.contourArea(cnt))
            est = max(2, int(round(b_area / med_area)))
            if bw >= bh * 1.35:
                s_rows, s_cols = 1, est
            elif bh >= bw * 1.35:
                s_rows, s_cols = est, 1
            else:
                s_rows = max(1, int(round(np.sqrt(est))))
                s_cols = max(1, int(round(est / float(s_rows))))
            merged_blobs.append(
                MergedBlobRecord(
                    blob_id=idx,
                    bbox=[int(bx), int(by), int(bw), int(bh)],
                    center_x_ratio=round((bx + bw * 0.5) / float(w), 5),
                    center_y_ratio=round((by + bh * 0.5) / float(h), 5),
                    area=round(b_area, 1),
                    estimated_pieces=est,
                    suggested_rows=min(8, s_rows),
                    suggested_cols=min(8, s_cols),
                )
            )
            blobs_contours_map[str(idx)] = cnt.reshape(-1, 2).tolist()
            merged_blob_ids.append(idx)

        blobs_path = self.batches_dir / f"batch_{batch_id}_blobs.json"
        blobs_path.write_text(json.dumps(blobs_contours_map), encoding="utf-8")

        annotated = render_annotated_image(
            img_bgr,
            seg_items,
            rejected_merged_contours=seg_res.rejected_merged_contours,
            merged_blob_ids=merged_blob_ids,
        )
        cv2.imwrite(str(ann_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])

        batch = BatchRecord(
            id=batch_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            orig_url=f"/session_data/batches/batch_{batch_id}_orig.jpg?v={ts}",
            annotated_url=f"/session_data/batches/batch_{batch_id}_annotated.jpg?v={ts}",
            mask_url=f"/session_data/batches/batch_{batch_id}_mask.png?v={ts}",
            width=w,
            height=h,
            scale_factor=round(float(scale_factor), 5),
            hsv_params=segment_params.hsv,
            segment_params=segment_params,
            debug_stats=seg_res.debug_stats,
            piece_ids=[p.id for p in new_pieces],
            merged_blobs=merged_blobs,
        )
        self.batches[batch_id] = batch
        self._save_locked()
        return batch, new_pieces

    def add_batch(
        self, img_bgr: np.ndarray, segment_params: SegmentParams
    ) -> tuple[BatchRecord, list[PieceRecord]]:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            batch_id = self.next_batch_id
            self.next_batch_id += 1
            return self._extract_and_store_batch(batch_id, img_bgr, segment_params, save_orig=True)

    def resegment_batch(
        self, batch_id: int, segment_params: SegmentParams
    ) -> tuple[BatchRecord, list[PieceRecord]] | None:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            old_batch = self.batches.get(batch_id)
            if old_batch is None:
                return None
            orig_path = self.batches_dir / f"batch_{batch_id}_orig.jpg"
            if not orig_path.exists():
                return None
            img_bgr = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                return None

            # Remove previous pieces of this batch, any clusters referencing them, and locks
            old_ids = set(old_batch.piece_ids)
            self._remove_pieces_from_clusters_locked(old_ids)
            for pid in old_ids:
                self.pieces.pop(pid, None)
                crop_path = self.pieces_dir / f"piece_{pid}.png"
                if crop_path.exists():
                    crop_path.unlink(missing_ok=True)
            self.locked_grid = {
                k: v for k, v in self.locked_grid.items() if v.piece_id not in old_ids
            }
            self.last_solve = None

            return self._extract_and_store_batch(
                batch_id, img_bgr, segment_params, save_orig=False
            )

    def _remove_pieces_from_clusters_locked(self, removed_ids: set[int]) -> None:
        to_delete: list[int] = []
        for cid, cl in self.clusters.items():
            if any(m.piece_id in removed_ids for m in cl.members):
                to_delete.append(cid)
        for cid in to_delete:
            cl = self.clusters.pop(cid)
            for m in cl.members:
                if m.piece_id in self.pieces:
                    self.pieces[m.piece_id].cluster_id = None

    def _rerender_batch_annotated_locked(self, batch: BatchRecord) -> None:
        orig_path = self.batches_dir / f"batch_{batch.id}_orig.jpg"
        ann_path = self.batches_dir / f"batch_{batch.id}_annotated.jpg"
        blobs_path = self.batches_dir / f"batch_{batch.id}_blobs.json"
        if not orig_path.exists():
            return
        img_bgr = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            return
        pieces_meta = []
        for pid in batch.piece_ids:
            p = self.pieces.get(pid)
            if p is None:
                continue
            bx, by, bw, bh = p.bbox
            rect_cnt = np.array(
                [[[bx, by]], [[bx + bw, by]], [[bx + bw, by + bh]], [[bx, by + bh]]],
                dtype=np.int32,
            )
            pieces_meta.append(
                {
                    "id": p.id,
                    "contour": rect_cnt,
                    "bbox": p.bbox,
                    "center_x": p.center_x,
                    "center_y": p.center_y,
                }
            )
        rem_cnts: list[np.ndarray] = []
        rem_ids: list[int] = []
        if blobs_path.exists():
            blobs_map = json.loads(blobs_path.read_text(encoding="utf-8"))
            for mb in batch.merged_blobs:
                pts = blobs_map.get(str(mb.blob_id))
                if pts:
                    rem_cnts.append(np.array(pts, dtype=np.int32).reshape(-1, 1, 2))
                    rem_ids.append(mb.blob_id)
        annotated = render_annotated_image(
            img_bgr, pieces_meta, rejected_merged_contours=rem_cnts, merged_blob_ids=rem_ids
        )
        cv2.imwrite(str(ann_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        ts = int(datetime.now(timezone.utc).timestamp() * 1000)
        batch.annotated_url = f"/session_data/batches/batch_{batch.id}_annotated.jpg?v={ts}"

    def promote_cluster(
        self, batch_id: int, req: PromoteClusterRequest
    ) -> PromoteClusterResponse | None:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            batch = self.batches.get(batch_id)
            if batch is None:
                return None
            blobs_path = self.batches_dir / f"batch_{batch_id}_blobs.json"
            orig_path = self.batches_dir / f"batch_{batch_id}_orig.jpg"
            if not blobs_path.exists() or not orig_path.exists():
                return None
            blobs_map = json.loads(blobs_path.read_text(encoding="utf-8"))
            raw_pts = blobs_map.get(str(req.blob_id))
            if not raw_pts:
                return None
            img_bgr = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                return None

            contour = np.array(raw_pts, dtype=np.int32).reshape(-1, 1, 2)
            sub_items = extract_rect_cluster_features(
                img_bgr, contour, req.rows, req.cols, batch.scale_factor
            )

            cluster_id = self.next_cluster_id
            self.next_cluster_id += 1
            ts = int(datetime.now(timezone.utc).timestamp() * 1000)
            new_pieces: list[PieceRecord] = []
            members: list[ClusterMember] = []

            for sub in sub_items:
                pid = self.next_piece_id
                self.next_piece_id += 1
                crop_filename = f"piece_{pid}.png"
                crop_path = self.pieces_dir / crop_filename
                crop_bgra = cv2.cvtColor(sub["crop_rgba"], cv2.COLOR_RGBA2BGRA)
                cv2.imwrite(str(crop_path), crop_bgra)
                edges = [EdgeData.model_validate(ed) for ed in sub["edges"]]
                rec = PieceRecord(
                    id=pid,
                    batch_id=batch_id,
                    crop_url=f"/session_data/pieces/{crop_filename}?v={ts}",
                    center_x=round(float(sub["center_x"]), 2),
                    center_y=round(float(sub["center_y"]), 2),
                    center_x_ratio=round(float(sub["center_x_ratio"]), 5),
                    center_y_ratio=round(float(sub["center_y_ratio"]), 5),
                    bbox=sub["bbox"],
                    area=round(float(sub["area"]), 2),
                    edges=edges,
                    mean_lab=sub["mean_lab"],
                    mean_hex=sub["mean_hex"],
                    cluster_id=cluster_id,
                )
                self.pieces[pid] = rec
                batch.piece_ids.append(pid)
                new_pieces.append(rec)
                members.append(
                    ClusterMember(dr=sub["dr"], dc=sub["dc"], piece_id=pid, rotation_deg=0)
                )

            cluster_name = (req.name or "").strip() or f"Cụm {req.rows}×{req.cols} (Dinh #{req.blob_id})"
            cluster = ClusterRecord(
                id=cluster_id,
                name=cluster_name,
                source="image_rect",
                members=members,
            )
            self.clusters[cluster_id] = cluster

            # Remove promoted blob from batch metadata
            batch.merged_blobs = [mb for mb in batch.merged_blobs if mb.blob_id != req.blob_id]
            blobs_map.pop(str(req.blob_id), None)
            blobs_path.write_text(json.dumps(blobs_map), encoding="utf-8")
            self._rerender_batch_annotated_locked(batch)
            self.last_solve = None
            self._save_locked()
            return PromoteClusterResponse(batch=batch, cluster=cluster, new_pieces=new_pieces)

    def create_manual_cluster(self, req: CreateClusterRequest) -> ClusterRecord:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            if len(req.members) < 2:
                raise ValueError("Cụm cần ít nhất 2 mảnh")
            seen_pids: set[int] = set()
            seen_pos: set[tuple[int, int]] = set()
            for m in req.members:
                if m.piece_id not in self.pieces:
                    raise KeyError(f"Không tìm thấy mảnh #{m.piece_id}")
                if m.piece_id in seen_pids:
                    raise ValueError(f"Mảnh #{m.piece_id} bị lặp trong cụm")
                if self.pieces[m.piece_id].cluster_id is not None:
                    raise ValueError(f"Mảnh #{m.piece_id} đã thuộc cụm khác")
                if (m.dr, m.dc) in seen_pos:
                    raise ValueError(f"Trùng tọa độ ({m.dr},{m.dc}) trong cụm")
                seen_pids.add(m.piece_id)
                seen_pos.add((m.dr, m.dc))

            min_dr = min(m.dr for m in req.members)
            min_dc = min(m.dc for m in req.members)
            norm_members = [
                ClusterMember(
                    dr=m.dr - min_dr,
                    dc=m.dc - min_dc,
                    piece_id=m.piece_id,
                    rotation_deg=m.rotation_deg,
                )
                for m in req.members
            ]
            cluster_id = self.next_cluster_id
            self.next_cluster_id += 1
            cluster_name = (req.name or "").strip() or f"Cụm C{cluster_id} ({len(norm_members)} mảnh)"
            cluster = ClusterRecord(
                id=cluster_id,
                name=cluster_name,
                source="manual",
                members=norm_members,
            )
            self.clusters[cluster_id] = cluster
            for m in norm_members:
                self.pieces[m.piece_id].cluster_id = cluster_id
            self.last_solve = None
            self._save_locked()
            return cluster

    def delete_cluster(self, cluster_id: int) -> bool:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            cluster = self.clusters.pop(cluster_id, None)
            if cluster is None:
                return False
            if cluster.source == "image_rect":
                rm_ids = {m.piece_id for m in cluster.members}
                for pid in rm_ids:
                    p = self.pieces.pop(pid, None)
                    if p is not None:
                        b = self.batches.get(p.batch_id)
                        if b and pid in b.piece_ids:
                            b.piece_ids = [x for x in b.piece_ids if x != pid]
                    (self.pieces_dir / f"piece_{pid}.png").unlink(missing_ok=True)
                self.locked_grid = {
                    k: v for k, v in self.locked_grid.items() if v.piece_id not in rm_ids
                }
            else:
                for m in cluster.members:
                    if m.piece_id in self.pieces:
                        self.pieces[m.piece_id].cluster_id = None
            self.last_solve = None
            self._save_locked()
            return True

    def delete_batch(self, batch_id: int) -> bool:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            batch = self.batches.pop(batch_id, None)
            if batch is None:
                return False
            old_ids = set(batch.piece_ids)
            self._remove_pieces_from_clusters_locked(old_ids)
            for pid in old_ids:
                self.pieces.pop(pid, None)
                (self.pieces_dir / f"piece_{pid}.png").unlink(missing_ok=True)
            self.locked_grid = {
                k: v for k, v in self.locked_grid.items() if v.piece_id not in old_ids
            }
            (self.batches_dir / f"batch_{batch_id}_orig.jpg").unlink(missing_ok=True)
            (self.batches_dir / f"batch_{batch_id}_annotated.jpg").unlink(missing_ok=True)
            (self.batches_dir / f"batch_{batch_id}_mask.png").unlink(missing_ok=True)
            (self.batches_dir / f"batch_{batch_id}_blobs.json").unlink(missing_ok=True)
            self.last_solve = None
            self._save_locked()
            return True

    def update_piece_edges(self, piece_id: int, edge_types: list[int]) -> PieceRecord | None:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            piece = self.pieces.get(piece_id)
            if piece is None:
                return None
            for edge in piece.edges:
                edge.edge_type = int(edge_types[edge.edge_index])
            self._save_locked()
            return piece

    def delete_piece(self, piece_id: int) -> bool:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            piece = self.pieces.pop(piece_id, None)
            if piece is None:
                return False
            self._remove_pieces_from_clusters_locked({piece_id})
            batch = self.batches.get(piece.batch_id)
            if batch and piece_id in batch.piece_ids:
                batch.piece_ids = [pid for pid in batch.piece_ids if pid != piece_id]
            self.locked_grid = {
                k: v for k, v in self.locked_grid.items() if v.piece_id != piece_id
            }
            (self.pieces_dir / f"piece_{piece_id}.png").unlink(missing_ok=True)
            if self.last_solve is not None:
                for cell in self.last_solve.cells:
                    if cell.piece_id == piece_id:
                        cell.piece_id = None
                        cell.locked = False
                        cell.confidence = "low"
                    cell.candidates = [c for c in cell.candidates if c.piece_id != piece_id]
            self._save_locked()
            return True

    def set_grid_lock(self, req: LockGridRequest) -> dict[str, LockedCell]:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            key = f"{req.row},{req.col}"
            if not req.locked or req.piece_id is None:
                self.locked_grid.pop(key, None)
            else:
                if req.piece_id not in self.pieces:
                    raise KeyError(f"Piece #{req.piece_id} not found")
                # Ensure a piece is not locked in two cells simultaneously
                self.locked_grid = {
                    k: v for k, v in self.locked_grid.items() if v.piece_id != req.piece_id
                }
                self.locked_grid[key] = LockedCell(
                    piece_id=req.piece_id,
                    rotation_deg=req.rotation_deg,
                )
            if self.last_solve is not None:
                for cell in self.last_solve.cells:
                    if cell.row == req.row and cell.col == req.col:
                        if not req.locked or req.piece_id is None:
                            cell.locked = False
                        else:
                            cell.piece_id = req.piece_id
                            cell.rotation_deg = req.rotation_deg
                            cell.locked = True
                            cell.confidence = "high"
                    elif req.locked and req.piece_id is not None and cell.piece_id == req.piece_id:
                        cell.locked = False
                self.last_solve.locked_count = len(self.locked_grid)
            self._save_locked()
            return dict(self.locked_grid)

    def clear_locks(self) -> dict[str, LockedCell]:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            self.locked_grid = {}
            if self.last_solve is not None:
                for cell in self.last_solve.cells:
                    cell.locked = False
                self.last_solve.locked_count = 0
            self._save_locked()
            return {}

    def save_solve(self, result: SolveResponse) -> None:
        with self._lock, self._file_lock.acquire():
            self._sync_from_disk_locked()
            self.last_solve = result
            self._save_locked()
