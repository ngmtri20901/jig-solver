from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .models import (
    BatchUploadResponse,
    HSVParams,
    LockedCell,
    LockGridRequest,
    PiecePatchRequest,
    PieceRecord,
    SearchRequest,
    SearchResultItem,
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


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/state", response_model=StateResponse)
def get_state() -> StateResponse:
    return store.get_state()


@app.post("/api/batches", response_model=BatchUploadResponse)
async def create_batch(
    file: UploadFile = File(...),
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

    hsv_params = HSVParams(h_min=h_min, h_max=h_max, s_min=s_min, v_min=v_min)
    batch, new_pieces = store.add_batch(img_bgr, hsv_params)
    return BatchUploadResponse(batch=batch, new_pieces=new_pieces)


@app.post("/api/batches/{batch_id}/resegment", response_model=BatchUploadResponse)
def resegment_batch(batch_id: int, hsv_params: HSVParams) -> BatchUploadResponse:
    res = store.resegment_batch(batch_id, hsv_params)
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


@app.post("/api/solve", response_model=SolveResponse)
def run_solver() -> SolveResponse:
    state = store.get_state()
    result = solve_puzzle(state.pieces, state.locked_grid)
    store.save_solve(result)
    return result


@app.post("/api/grid/lock", response_model=dict[str, LockedCell])
def lock_grid_cell(req: LockGridRequest) -> dict[str, LockedCell]:
    try:
        return store.set_grid_lock(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/search", response_model=list[SearchResultItem])
def search_pieces(req: SearchRequest) -> list[SearchResultItem]:
    state = store.get_state()
    return search_pieces_manual(state.pieces, state.locked_grid, req)
