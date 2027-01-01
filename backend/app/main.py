from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .auth import (
    SESSION_COOKIE_NAME,
    create_session_token,
    get_session_days,
    is_auth_enabled,
    is_https_request,
    verify_credentials,
    verify_session_token,
)

from .models import (
    BatchUploadResponse,
    BoardAnalyzeRequest,
    BoardCellsPatchRequest,
    BoardContextState,
    BoardFrontierPatchRequest,
    ClusterRecord,
    CreateClusterRequest,
    HSVParams,
    LockedCell,
    LockGridRequest,
    PiecePatchRequest,
    PieceRecord,
    PromoteClusterRequest,
    PromoteClusterResponse,
    SearchRequest,
    SearchResultItem,
    SegmentParams,
    SolveRequest,
    SolveResponse,
    StateResponse,
)
from .segmentation import decode_and_orient_image
from .solver import search_pieces_manual, solve_puzzle
from .storage import SessionStore

app = FastAPI(title="SkySolver API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = SessionStore()
store.ensure_dirs()
app.mount("/session_data", StaticFiles(directory=str(store.base_dir)), name="session_data")


class LoginRequest(BaseModel):
    username: str
    password: str


_PUBLIC_API_PATHS = {"/api/health", "/api/auth/me", "/api/auth/login", "/api/auth/logout"}


@app.middleware("http")
async def session_auth_middleware(request: Request, call_next):
    if not is_auth_enabled():
        return await call_next(request)
    path = request.url.path
    is_protected = (path == "/api" or path.startswith("/api/")) or (
        path == "/session_data" or path.startswith("/session_data/")
    )
    if not is_protected or path in _PUBLIC_API_PATHS:
        return await call_next(request)
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if verify_session_token(token) is None:
        return JSONResponse(status_code=401, content={"detail": "Vui lòng đăng nhập"})
    return await call_next(request)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/auth/me")
def auth_me(request: Request) -> dict[str, object]:
    enabled = is_auth_enabled()
    if not enabled:
        return {"auth_enabled": False, "authenticated": True, "username": None}
    username = verify_session_token(request.cookies.get(SESSION_COOKIE_NAME))
    return {
        "auth_enabled": True,
        "authenticated": username is not None,
        "username": username,
    }


@app.post("/api/auth/login")
def auth_login(req: LoginRequest, request: Request, response: Response) -> dict[str, object]:
    if not verify_credentials(req.username, req.password):
        raise HTTPException(status_code=401, detail="Sai tài khoản hoặc mật khẩu")
    token, max_age = create_session_token(req.username)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )
    return {
        "authenticated": True,
        "username": req.username,
        "session_days": get_session_days(),
    }


@app.post("/api/auth/logout")
def auth_logout(response: Response) -> dict[str, bool]:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False}


@app.get("/api/state", response_model=StateResponse)
def get_state() -> StateResponse:
    return store.get_state()


@app.post("/api/batches", response_model=BatchUploadResponse)
async def create_batch(
    file: UploadFile = File(...),
    mode: str = Form("auto_lab"),
    delta_e: float = Form(15.0),
    shadow_suppress: bool = Form(True),
    bg_samples_json: str = Form("[]"),
    h_min: int = Form(85),
    h_max: int = Form(140),
    s_min: int = Form(60),
    v_min: int = Form(20),
) -> BatchUploadResponse:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="File ảnh trống")
    try:
        img_bgr = decode_and_orient_image(image_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không đọc được ảnh: {exc}") from exc

    try:
        parsed_samples = json.loads(bg_samples_json) if bg_samples_json else []
        if not isinstance(parsed_samples, list):
            parsed_samples = []
    except json.JSONDecodeError:
        parsed_samples = []

    if mode not in ("auto_lab", "sample_lab", "hsv"):
        mode = "auto_lab"

    hsv_params = HSVParams(h_min=h_min, h_max=h_max, s_min=s_min, v_min=v_min)
    segment_params = SegmentParams(
        mode=mode,  # type: ignore[arg-type]
        delta_e=delta_e,
        shadow_suppress=shadow_suppress,
        bg_samples=parsed_samples,
        hsv=hsv_params,
    )
    batch, new_pieces = store.add_batch(img_bgr, segment_params)
    return BatchUploadResponse(batch=batch, new_pieces=new_pieces)


@app.post("/api/batches/{batch_id}/resegment", response_model=BatchUploadResponse)
def resegment_batch(batch_id: int, segment_params: SegmentParams) -> BatchUploadResponse:
    res = store.resegment_batch(batch_id, segment_params)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy đợt #{batch_id}")
    batch, new_pieces = res
    return BatchUploadResponse(batch=batch, new_pieces=new_pieces)


@app.delete("/api/batches/{batch_id}")
def delete_batch(batch_id: int) -> dict[str, bool]:
    ok = store.delete_batch(batch_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy đợt #{batch_id}")
    return {"deleted": True}


@app.patch("/api/pieces/{piece_id}", response_model=PieceRecord)
def patch_piece(piece_id: int, req: PiecePatchRequest) -> PieceRecord:
    updated = store.update_piece_edges(piece_id, req.edge_types)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy mảnh #{piece_id}")
    return updated


@app.delete("/api/pieces/{piece_id}")
def delete_piece(piece_id: int) -> dict[str, bool]:
    ok = store.delete_piece(piece_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy mảnh #{piece_id}")
    return {"deleted": True}


@app.post("/api/batches/{batch_id}/promote-cluster", response_model=PromoteClusterResponse)
def promote_cluster(batch_id: int, req: PromoteClusterRequest) -> PromoteClusterResponse:
    res = store.promote_cluster(batch_id, req)
    if res is None:
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy cụm dính #{req.blob_id} trong đợt #{batch_id}",
        )
    return res


@app.post("/api/clusters", response_model=ClusterRecord)
def create_cluster(req: CreateClusterRequest) -> ClusterRecord:
    try:
        return store.create_manual_cluster(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/clusters/{cluster_id}")
def delete_cluster(cluster_id: int) -> dict[str, bool]:
    ok = store.delete_cluster(cluster_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy cụm #{cluster_id}")
    return {"deleted": True}


@app.post("/api/reference-board")
async def upload_reference_board(file: UploadFile = File(...)) -> dict[str, str]:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="File ảnh trống")
    try:
        img_bgr = decode_and_orient_image(image_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không đọc được ảnh: {exc}") from exc
    url = store.set_reference_board(img_bgr)
    return {"reference_board_url": url}


@app.delete("/api/reference-board")
def remove_reference_board() -> dict[str, bool]:
    deleted = store.delete_reference_board()
    return {"deleted": deleted}


@app.post("/api/board/progress", response_model=BoardContextState)
async def upload_progress_board(file: UploadFile = File(...)) -> BoardContextState:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="File ảnh trống")
    try:
        img_bgr = decode_and_orient_image(image_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không đọc được ảnh: {exc}") from exc
    return store.set_progress_board(img_bgr)


@app.delete("/api/board/progress", response_model=BoardContextState)
def remove_progress_board() -> BoardContextState:
    return store.delete_progress_board()


@app.post("/api/board/auto-align")
def auto_align_board() -> dict[str, object]:
    corners = store.auto_align_board()
    return {"matched": corners is not None, "corners": corners}


@app.post("/api/board/analyze", response_model=BoardContextState)
def analyze_board(req: BoardAnalyzeRequest) -> BoardContextState:
    try:
        return store.analyze_board(req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/board/cells", response_model=BoardContextState)
def patch_board_cells(req: BoardCellsPatchRequest) -> BoardContextState:
    return store.patch_board_cells(req)


@app.patch("/api/board/frontier", response_model=BoardContextState)
def patch_board_frontier(req: BoardFrontierPatchRequest) -> BoardContextState:
    try:
        return store.patch_board_frontier(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/solve", response_model=SolveResponse)
def run_solver(req: SolveRequest | None = None) -> SolveResponse:
    state = store.get_state()
    r = req or SolveRequest()
    result = solve_puzzle(
        state.pieces,
        state.locked_grid,
        mode=r.mode,
        target_cols=r.target_cols,
        clusters=state.clusters,
        w_shape=r.w_shape,
        w_color=r.w_color,
        length_tol=r.length_tol,
        beam_width=r.beam_width,
        board_context=state.board_context,
        w_ref=r.w_ref,
        w_frontier=r.w_frontier,
        strict_frontier_types=r.strict_frontier_types,
    )
    store.save_solve(result)
    return result


@app.post("/api/grid/lock", response_model=dict[str, LockedCell])
def lock_grid_cell(req: LockGridRequest) -> dict[str, LockedCell]:
    try:
        return store.set_grid_lock(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/grid/locks", response_model=dict[str, LockedCell])
def clear_all_locks() -> dict[str, LockedCell]:
    return store.clear_locks()


@app.post("/api/search", response_model=list[SearchResultItem])
def search_pieces(req: SearchRequest) -> list[SearchResultItem]:
    state = store.get_state()
    return search_pieces_manual(state.pieces, state.locked_grid, req)


# Serve built frontend SPA (single-container deployment)
FRONTEND_DIST_DIR = Path(
    os.environ.get("SKYSOLVER_FRONTEND_DIR")
    or (Path(__file__).resolve().parents[2] / "frontend" / "dist")
).resolve()

if FRONTEND_DIST_DIR.is_dir():
    _assets_dir = FRONTEND_DIST_DIR / "assets"
    if _assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if (
            full_path == "api"
            or full_path.startswith("api/")
            or full_path.startswith("session_data/")
        ):
            raise HTTPException(status_code=404, detail="Not found")
        if full_path:
            candidate = (FRONTEND_DIST_DIR / full_path).resolve()
            if (
                str(candidate).startswith(str(FRONTEND_DIST_DIR) + os.sep)
                and candidate.is_file()
            ):
                return FileResponse(str(candidate))
        index_file = FRONTEND_DIST_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
        raise HTTPException(status_code=404, detail="Not found")
