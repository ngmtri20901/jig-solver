from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .features import extract_piece_features
from .models import (
    BatchRecord,
    EdgeData,
    HSVParams,
    LockedCell,
    LockGridRequest,
    PieceRecord,
    SolveResponse,
    StateResponse,
)
from .segmentation import render_annotated_image, segment_batch


class SessionStore:
    """Thread-safe local JSON + PNG persistence under session_data/."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        env_dir = os.environ.get("SKYSOLVER_DATA_DIR")
        self.base_dir = Path(base_dir or env_dir or "session_data").resolve()
        self.batches_dir = self.base_dir / "batches"
        self.pieces_dir = self.base_dir / "pieces"
        self.state_path = self.base_dir / "state.json"
        self._lock = threading.Lock()

        self.batches: dict[int, BatchRecord] = {}
        self.pieces: dict[int, PieceRecord] = {}
        self.locked_grid: dict[str, LockedCell] = {}
        self.last_solve: SolveResponse | None = None
        self.next_batch_id: int = 1
        self.next_piece_id: int = 1

        self.ensure_dirs()
        self.load()

    def ensure_dirs(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.batches_dir.mkdir(parents=True, exist_ok=True)
        self.pieces_dir.mkdir(parents=True, exist_ok=True)

    def load(self) -> None:
        with self._lock:
            if not self.state_path.exists():
                return
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return
            self.next_batch_id = int(raw.get("next_batch_id", 1))
            self.next_piece_id = int(raw.get("next_piece_id", 1))
            self.batches = {
                int(b["id"]): BatchRecord.model_validate(b)
                for b in raw.get("batches", [])
            }
            self.pieces = {
                int(p["id"]): PieceRecord.model_validate(p)
                for p in raw.get("pieces", [])
            }
            self.locked_grid = {
                k: LockedCell.model_validate(v)
                for k, v in raw.get("locked_grid", {}).items()
            }
            last_s = raw.get("last_solve")
            self.last_solve = SolveResponse.model_validate(last_s) if last_s else None

    def _save_locked(self) -> None:
        """Atomically persist state.json. Caller must hold self._lock."""
        self.ensure_dirs()
        payload = {
            "next_batch_id": self.next_batch_id,
            "next_piece_id": self.next_piece_id,
            "batches": [b.model_dump() for b in sorted(self.batches.values(), key=lambda x: x.id)],
            "pieces": [p.model_dump() for p in sorted(self.pieces.values(), key=lambda x: x.id)],
            "locked_grid": {k: v.model_dump() for k, v in self.locked_grid.items()},
            "last_solve": self.last_solve.model_dump() if self.last_solve else None,
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def get_state(self) -> StateResponse:
        with self._lock:
            return StateResponse(
                batches=sorted(self.batches.values(), key=lambda x: x.id),
                pieces=sorted(self.pieces.values(), key=lambda x: x.id),
                locked_grid=dict(self.locked_grid),
                last_solve=self.last_solve,
            )

    def _extract_and_store_batch(
        self, batch_id: int, img_bgr: np.ndarray, hsv_params: HSVParams, save_orig: bool
    ) -> tuple[BatchRecord, list[PieceRecord]]:
        orig_path = self.batches_dir / f"batch_{batch_id}_orig.jpg"
        ann_path = self.batches_dir / f"batch_{batch_id}_annotated.jpg"
        if save_orig:
            cv2.imwrite(str(orig_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

        seg_items, scale_factor = segment_batch(img_bgr, hsv_params)
        new_pieces: list[PieceRecord] = []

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
                crop_url=f"/session_data/pieces/{crop_filename}",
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

        annotated = render_annotated_image(img_bgr, seg_items)
        cv2.imwrite(str(ann_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])

        h, w = img_bgr.shape[:2]
        ts = int(datetime.now(timezone.utc).timestamp())
        batch = BatchRecord(
            id=batch_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            orig_url=f"/session_data/batches/batch_{batch_id}_orig.jpg?v={ts}",
            annotated_url=f"/session_data/batches/batch_{batch_id}_annotated.jpg?v={ts}",
            width=w,
            height=h,
            scale_factor=round(float(scale_factor), 5),
            hsv_params=hsv_params,
            piece_ids=[p.id for p in new_pieces],
        )
        self.batches[batch_id] = batch
        self._save_locked()
        return batch, new_pieces

    def add_batch(self, img_bgr: np.ndarray, hsv_params: HSVParams) -> tuple[BatchRecord, list[PieceRecord]]:
        with self._lock:
            batch_id = self.next_batch_id
            self.next_batch_id += 1
            return self._extract_and_store_batch(batch_id, img_bgr, hsv_params, save_orig=True)

    def resegment_batch(
        self, batch_id: int, hsv_params: HSVParams
    ) -> tuple[BatchRecord, list[PieceRecord]] | None:
        with self._lock:
            old_batch = self.batches.get(batch_id)
            if old_batch is None:
                return None
            orig_path = self.batches_dir / f"batch_{batch_id}_orig.jpg"
            if not orig_path.exists():
                return None
            img_bgr = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                return None

            # Remove previous pieces of this batch and any locks referencing them
            old_ids = set(old_batch.piece_ids)
            for pid in old_ids:
                self.pieces.pop(pid, None)
                crop_path = self.pieces_dir / f"piece_{pid}.png"
                if crop_path.exists():
                    crop_path.unlink(missing_ok=True)
            self.locked_grid = {
                k: v for k, v in self.locked_grid.items() if v.piece_id not in old_ids
            }
            self.last_solve = None

            return self._extract_and_store_batch(batch_id, img_bgr, hsv_params, save_orig=False)

    def delete_batch(self, batch_id: int) -> bool:
        with self._lock:
            batch = self.batches.pop(batch_id, None)
            if batch is None:
                return False
            old_ids = set(batch.piece_ids)
            for pid in old_ids:
                self.pieces.pop(pid, None)
                (self.pieces_dir / f"piece_{pid}.png").unlink(missing_ok=True)
            self.locked_grid = {
                k: v for k, v in self.locked_grid.items() if v.piece_id not in old_ids
            }
            (self.batches_dir / f"batch_{batch_id}_orig.jpg").unlink(missing_ok=True)
            (self.batches_dir / f"batch_{batch_id}_annotated.jpg").unlink(missing_ok=True)
            self.last_solve = None
            self._save_locked()
            return True

    def update_piece_edges(self, piece_id: int, edge_types: list[int]) -> PieceRecord | None:
        with self._lock:
            piece = self.pieces.get(piece_id)
            if piece is None:
                return None
            for edge in piece.edges:
                edge.edge_type = int(edge_types[edge.edge_index])
            self._save_locked()
            return piece

    def delete_piece(self, piece_id: int) -> bool:
        with self._lock:
            piece = self.pieces.pop(piece_id, None)
            if piece is None:
                return False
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
        with self._lock:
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

    def save_solve(self, result: SolveResponse) -> None:
        with self._lock:
            self.last_solve = result
            self._save_locked()
