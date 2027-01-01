from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import cv2
import httpx
import numpy as np

from .models import (
    BatchRecord,
    BoardContextState,
    BoardFrontierPatchRequest,
    LockedCell,
    LockGridRequest,
    PieceRecord,
    PromoteClusterRequest,
    PromoteClusterResponse,
    SearchRequest,
    SearchResultItem,
    SolveRequest,
    SolveResponse,
    StateResponse,
)
from .solver import search_pieces_manual, solve_puzzle
from .storage import SessionStore


class SkySolverBackend(Protocol):
    def get_state(self) -> StateResponse: ...
    def update_piece_edges(self, piece_id: int, edge_types: list[int]) -> PieceRecord | None: ...
    def delete_piece(self, piece_id: int) -> bool: ...
    def promote_cluster(
        self, batch_id: int, req: PromoteClusterRequest
    ) -> PromoteClusterResponse | None: ...
    def run_solver(self, req: SolveRequest) -> SolveResponse: ...
    def set_grid_lock(self, req: LockGridRequest) -> dict[str, LockedCell]: ...
    def search_pieces(self, req: SearchRequest) -> list[SearchResultItem]: ...
    def load_piece_rgba(self, piece: PieceRecord) -> np.ndarray | None: ...
    def load_batch_bgr(self, batch: BatchRecord) -> np.ndarray | None: ...
    def set_reference_board_bytes(self, image_bytes: bytes) -> str: ...
    def load_reference_board_bgr(self) -> np.ndarray | None: ...
    def load_progress_warped_bgr(self) -> np.ndarray | None: ...
    def load_progress_mask_bgr(self) -> np.ndarray | None: ...
    def patch_board_frontier(self, req: BoardFrontierPatchRequest) -> BoardContextState: ...


class LocalDiskBackend:
    """Direct in-process access to SessionStore (shared cross-process via state.lock)."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.store = SessionStore(base_dir=base_dir)

    def get_state(self) -> StateResponse:
        return self.store.get_state()

    def update_piece_edges(self, piece_id: int, edge_types: list[int]) -> PieceRecord | None:
        return self.store.update_piece_edges(piece_id, edge_types)

    def delete_piece(self, piece_id: int) -> bool:
        return self.store.delete_piece(piece_id)

    def promote_cluster(
        self, batch_id: int, req: PromoteClusterRequest
    ) -> PromoteClusterResponse | None:
        return self.store.promote_cluster(batch_id, req)

    def run_solver(self, req: SolveRequest) -> SolveResponse:
        state = self.store.get_state()
        res = solve_puzzle(
            state.pieces,
            state.locked_grid,
            mode=req.mode,
            target_cols=req.target_cols,
            clusters=state.clusters,
            w_shape=req.w_shape,
            w_color=req.w_color,
            length_tol=req.length_tol,
            beam_width=req.beam_width,
            board_context=state.board_context,
            w_ref=req.w_ref,
            w_frontier=req.w_frontier,
            strict_frontier_types=req.strict_frontier_types,
        )
        self.store.save_solve(res)
        return res

    def set_grid_lock(self, req: LockGridRequest) -> dict[str, LockedCell]:
        return self.store.set_grid_lock(req)

    def search_pieces(self, req: SearchRequest) -> list[SearchResultItem]:
        state = self.store.get_state()
        return search_pieces_manual(state.pieces, state.locked_grid, req)

    def load_piece_rgba(self, piece: PieceRecord) -> np.ndarray | None:
        path = self.store.pieces_dir / f"piece_{piece.id}.png"
        if not path.exists():
            return None
        bgra = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if bgra is None:
            return None
        if bgra.ndim == 2:
            return cv2.cvtColor(bgra, cv2.COLOR_GRAY2RGBA)
        if bgra.shape[2] == 4:
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
        return cv2.cvtColor(bgra, cv2.COLOR_BGR2RGBA)

    def load_batch_bgr(self, batch: BatchRecord) -> np.ndarray | None:
        path = self.store.batches_dir / f"batch_{batch.id}_orig.jpg"
        if not path.exists():
            return None
        return cv2.imread(str(path), cv2.IMREAD_COLOR)

    def set_reference_board_bytes(self, image_bytes: bytes) -> str:
        from .segmentation import decode_and_orient_image

        img_bgr = decode_and_orient_image(image_bytes)
        return self.store.set_reference_board(img_bgr)

    def load_reference_board_bgr(self) -> np.ndarray | None:
        path = self.store.reference_path
        if not path.exists():
            return None
        return cv2.imread(str(path), cv2.IMREAD_COLOR)

    def load_progress_warped_bgr(self) -> np.ndarray | None:
        path = self.store.board_prog_warped_path
        if not path.exists():
            return None
        return cv2.imread(str(path), cv2.IMREAD_COLOR)

    def load_progress_mask_bgr(self) -> np.ndarray | None:
        path = self.store.board_prog_mask_path
        if not path.exists():
            return None
        return cv2.imread(str(path), cv2.IMREAD_COLOR)

    def patch_board_frontier(self, req: BoardFrontierPatchRequest) -> BoardContextState:
        return self.store.patch_board_frontier(req)


class RemoteHttpBackend:
    """HTTP client talking to a deployed SkySolver FastAPI instance (supports 7-day cookie auth)."""

    def __init__(
        self,
        api_url: str,
        username: str | None = None,
        password: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = api_url.rstrip("/")
        self.username = username
        self.password = password
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, follow_redirects=True)
        self._img_cache: dict[str, bytes] = {}
        self._logged_in = False

    def _ensure_login(self, force: bool = False) -> None:
        if not self.username or not self.password:
            return
        if self._logged_in and not force:
            return
        resp = self._client.post(
            "/api/auth/login",
            json={"username": self.username, "password": self.password},
        )
        resp.raise_for_status()
        self._logged_in = True

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        self._ensure_login()
        resp = self._client.request(method, path, **kwargs)
        if resp.status_code == 401 and self.username and self.password:
            self._ensure_login(force=True)
            resp = self._client.request(method, path, **kwargs)
        return resp

    def _fetch_bytes_cached(self, url: str) -> bytes | None:
        if url in self._img_cache:
            return self._img_cache[url]
        resp = self._request("GET", url)
        if resp.status_code != 200:
            return None
        data = resp.content
        if len(self._img_cache) > 256:
            self._img_cache.clear()
        self._img_cache[url] = data
        return data

    def get_state(self) -> StateResponse:
        resp = self._request("GET", "/api/state")
        resp.raise_for_status()
        return StateResponse.model_validate(resp.json())

    def update_piece_edges(self, piece_id: int, edge_types: list[int]) -> PieceRecord | None:
        resp = self._request(
            "PATCH", f"/api/pieces/{piece_id}", json={"edge_types": edge_types}
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return PieceRecord.model_validate(resp.json())

    def delete_piece(self, piece_id: int) -> bool:
        resp = self._request("DELETE", f"/api/pieces/{piece_id}")
        if resp.status_code == 404:
            return False
        resp.raise_for_status()
        return bool(resp.json().get("deleted", False))

    def promote_cluster(
        self, batch_id: int, req: PromoteClusterRequest
    ) -> PromoteClusterResponse | None:
        resp = self._request(
            "POST",
            f"/api/batches/{batch_id}/promote-cluster",
            json=req.model_dump(),
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return PromoteClusterResponse.model_validate(resp.json())

    def run_solver(self, req: SolveRequest) -> SolveResponse:
        resp = self._request("POST", "/api/solve", json=req.model_dump())
        resp.raise_for_status()
        return SolveResponse.model_validate(resp.json())

    def set_grid_lock(self, req: LockGridRequest) -> dict[str, LockedCell]:
        resp = self._request("POST", "/api/grid/lock", json=req.model_dump())
        resp.raise_for_status()
        return {k: LockedCell.model_validate(v) for k, v in resp.json().items()}

    def search_pieces(self, req: SearchRequest) -> list[SearchResultItem]:
        resp = self._request("POST", "/api/search", json=req.model_dump())
        resp.raise_for_status()
        return [SearchResultItem.model_validate(x) for x in resp.json()]

    def load_piece_rgba(self, piece: PieceRecord) -> np.ndarray | None:
        raw = self._fetch_bytes_cached(piece.crop_url)
        if not raw:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgra = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if bgra is None:
            return None
        if bgra.ndim == 2:
            return cv2.cvtColor(bgra, cv2.COLOR_GRAY2RGBA)
        if bgra.shape[2] == 4:
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
        return cv2.cvtColor(bgra, cv2.COLOR_BGR2RGBA)

    def load_batch_bgr(self, batch: BatchRecord) -> np.ndarray | None:
        raw = self._fetch_bytes_cached(batch.orig_url)
        if not raw:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def set_reference_board_bytes(self, image_bytes: bytes) -> str:
        resp = self._request(
            "POST",
            "/api/reference-board",
            files={"file": ("reference.jpg", image_bytes, "image/jpeg")},
        )
        resp.raise_for_status()
        url = str(resp.json()["reference_board_url"])
        self._img_cache.pop(url, None)
        return url

    def load_reference_board_bgr(self) -> np.ndarray | None:
        state = self.get_state()
        if not state.reference_board_url:
            return None
        raw = self._fetch_bytes_cached(state.reference_board_url)
        if not raw:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def load_progress_warped_bgr(self) -> np.ndarray | None:
        state = self.get_state()
        url = state.board_context.progress_warped_url
        if not url:
            return None
        raw = self._fetch_bytes_cached(url)
        if not raw:
            return None
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)

    def load_progress_mask_bgr(self) -> np.ndarray | None:
        state = self.get_state()
        url = state.board_context.progress_mask_url
        if not url:
            return None
        raw = self._fetch_bytes_cached(url)
        if not raw:
            return None
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)

    def patch_board_frontier(self, req: BoardFrontierPatchRequest) -> BoardContextState:
        resp = self._request("PATCH", "/api/board/frontier", json=req.model_dump())
        resp.raise_for_status()
        return BoardContextState.model_validate(resp.json())


def create_backend() -> SkySolverBackend:
    api_url = os.environ.get("SKYSOLVER_API_URL", "").strip()
    if api_url:
        return RemoteHttpBackend(
            api_url=api_url,
            username=os.environ.get("SKYSOLVER_AUTH_USER"),
            password=os.environ.get("SKYSOLVER_AUTH_PASSWORD"),
        )
    return LocalDiskBackend()
