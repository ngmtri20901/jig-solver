import { useRef, useState } from 'react'
import {
  Crosshair,
  Lock,
  Maximize2,
  Play,
  RotateCw,
  Unlock,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { clearGridLocks, runSolve, setGridLock } from '../api'
import type {
  BoardContextState,
  GridCell,
  LockedCell,
  PieceRecord,
  SolveMode,
  SolveResponse,
} from '../types'

interface Props {
  pieces: PieceRecord[]
  lockedGrid: Record<string, LockedCell>
  solveResult: SolveResponse | null
  boardContext: BoardContextState
  onStateChanged: () => Promise<void>
  onSolveUpdated: (res: SolveResponse) => void
  onLocatePiece: (piece: PieceRecord) => void
}

function confidenceBorder(conf: GridCell['confidence'], locked: boolean): string {
  if (locked) return 'border-emerald-400 ring-2 ring-emerald-500/40'
  if (conf === 'high') return 'border-emerald-500'
  if (conf === 'medium') return 'border-amber-400'
  return 'border-rose-500'
}

export function AssemblerTab({
  pieces,
  lockedGrid,
  solveResult,
  boardContext,
  onStateChanged,
  onSolveUpdated,
  onLocatePiece,
}: Props) {
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [selectedKey, setSelectedKey] = useState<string | null>(null)
  const [solveMode, setSolveMode] = useState<SolveMode>('auto')
  const [targetColsInput, setTargetColsInput] = useState('')

  // Manual assignment state inside Bottom Sheet
  const [manualPieceId, setManualPieceId] = useState<number | null>(null)
  const [manualRot, setManualRot] = useState<number>(0)

  // Pan & 2-Finger Pinch-to-Zoom state
  const [scale, setScale] = useState(1)
  const [pan, setPan] = useState({ x: 16, y: 16 })
  const viewportRef = useRef<HTMLDivElement>(null)
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map())
  const dragRef = useRef<{
    startX: number
    startY: number
    ox: number
    oy: number
    moved: boolean
  } | null>(null)
  const pinchRef = useRef<{
    startDist: number
    startScale: number
    contentMidX: number
    contentMidY: number
  } | null>(null)
  const gestureMovedRef = useRef(false)

  const pieceMap = new Map(pieces.map((p) => [p.id, p]))
  const lockedPieceIds = new Set(Object.values(lockedGrid).map((l) => l.piece_id))
  const lockedCount = Object.keys(lockedGrid).length

  const cellMap = new Map<string, GridCell>()
  if (solveResult) {
    for (const c of solveResult.cells) {
      cellMap.set(`${c.row},${c.col}`, c)
    }
  }
  const selectedCell = selectedKey ? cellMap.get(selectedKey) ?? null : null
  const selectedPiece =
    selectedCell?.piece_id != null ? pieceMap.get(selectedCell.piece_id) ?? null : null
  const manualPiece = manualPieceId != null ? pieceMap.get(manualPieceId) ?? null : null

  function openCellSheet(cell: GridCell) {
    setSelectedKey(`${cell.row},${cell.col}`)
    if (cell.piece_id != null) {
      setManualPieceId(cell.piece_id)
      setManualRot(cell.rotation_deg)
    } else {
      const firstUnlocked = pieces.find((p) => !lockedPieceIds.has(p.id)) ?? pieces[0]
      setManualPieceId(firstUnlocked ? firstUnlocked.id : null)
      setManualRot(0)
    }
  }

  async function handleRunSolve() {
    if (pieces.length === 0) {
      setErr('Chưa có mảnh nào để chạy Solver.')
      return
    }
    const parsedCols = targetColsInput.trim() ? Number(targetColsInput.trim()) : null
    const targetCols =
      parsedCols !== null && Number.isInteger(parsedCols) && parsedCols > 0 ? parsedCols : null

    setBusy(true)
    setErr(null)
    try {
      const res = await runSolve({ mode: solveMode, target_cols: targetCols })
      onSolveUpdated(res)
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi chạy Solver')
    } finally {
      setBusy(false)
    }
  }

  async function handleClearAllLocks() {
    if (lockedCount === 0) return
    if (!confirm(`Bỏ chốt toàn bộ ${lockedCount} ô đang khóa?`)) return
    setBusy(true)
    setErr(null)
    try {
      await clearGridLocks()
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi bỏ chốt')
    } finally {
      setBusy(false)
    }
  }

  async function handleToggleLock(cell: GridCell) {
    if (cell.piece_id == null) return
    setBusy(true)
    setErr(null)
    try {
      await setGridLock({
        row: cell.row,
        col: cell.col,
        piece_id: cell.piece_id,
        rotation_deg: cell.rotation_deg,
        locked: !cell.locked,
      })
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi chốt ô')
    } finally {
      setBusy(false)
    }
  }

  async function handleSwapCandidate(cell: GridCell, pieceId: number, rotationDeg: number) {
    setBusy(true)
    setErr(null)
    try {
      await setGridLock({
        row: cell.row,
        col: cell.col,
        piece_id: pieceId,
        rotation_deg: rotationDeg,
        locked: true,
      })
      await onStateChanged()
      setSelectedKey(null)
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi đổi ứng viên')
    } finally {
      setBusy(false)
    }
  }

  function handlePointerDown(e: React.PointerEvent<HTMLDivElement>) {
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (pointersRef.current.size === 1) {
      gestureMovedRef.current = false
      dragRef.current = {
        startX: e.clientX,
        startY: e.clientY,
        ox: pan.x,
        oy: pan.y,
        moved: false,
      }
      pinchRef.current = null
    } else if (pointersRef.current.size === 2) {
      const pts = Array.from(pointersRef.current.values())
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y)
      const rect = viewportRef.current?.getBoundingClientRect()
      const midX = (pts[0].x + pts[1].x) / 2 - (rect?.left ?? 0)
      const midY = (pts[0].y + pts[1].y) / 2 - (rect?.top ?? 0)
      pinchRef.current = {
        startDist: Math.max(dist, 1),
        startScale: scale,
        contentMidX: (midX - pan.x) / scale,
        contentMidY: (midY - pan.y) / scale,
      }
      dragRef.current = null
      gestureMovedRef.current = true
    }
  }

  function handlePointerMove(e: React.PointerEvent<HTMLDivElement>) {
    if (!pointersRef.current.has(e.pointerId)) return
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY })

    if (pointersRef.current.size === 2 && pinchRef.current) {
      const pts = Array.from(pointersRef.current.values())
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y)
      const nextScale = Math.max(
        0.35,
        Math.min(3.0, Number((pinchRef.current.startScale * (dist / pinchRef.current.startDist)).toFixed(3)))
      )
      const rect = viewportRef.current?.getBoundingClientRect()
      const midX = (pts[0].x + pts[1].x) / 2 - (rect?.left ?? 0)
      const midY = (pts[0].y + pts[1].y) / 2 - (rect?.top ?? 0)
      setScale(nextScale)
      setPan({
        x: midX - pinchRef.current.contentMidX * nextScale,
        y: midY - pinchRef.current.contentMidY * nextScale,
      })
      gestureMovedRef.current = true
      return
    }

    if (pointersRef.current.size === 1 && dragRef.current) {
      const dx = e.clientX - dragRef.current.startX
      const dy = e.clientY - dragRef.current.startY
      if (Math.hypot(dx, dy) > 6) {
        dragRef.current.moved = true
        gestureMovedRef.current = true
      }
      if (dragRef.current.moved) {
        setPan({ x: dragRef.current.ox + dx, y: dragRef.current.oy + dy })
      }
    }
  }

  function handlePointerUp(e: React.PointerEvent<HTMLDivElement>) {
    pointersRef.current.delete(e.pointerId)
    if (pointersRef.current.size < 2) {
      pinchRef.current = null
    }
    if (pointersRef.current.size === 0) {
      dragRef.current = null
    } else if (pointersRef.current.size === 1) {
      const [remaining] = Array.from(pointersRef.current.values())
      dragRef.current = {
        startX: remaining.x,
        startY: remaining.y,
        ox: pan.x,
        oy: pan.y,
        moved: true,
      }
    }
  }

  return (
    <div className="flex flex-col h-full">
      {/* Sticky Toolbar */}
      <div className="px-3 pt-2.5 pb-2 bg-slate-900 border-b border-slate-800 space-y-2 shrink-0">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-slate-200">
            Đã chốt <span className="text-emerald-400">{lockedCount}</span> /{' '}
            <span>{pieces.length}</span> mảnh
          </span>
          {solveResult && (
            <span className="text-slate-400 font-mono">
              {solveResult.mode_used === 'border_only'
                ? '1D'
                : solveResult.mode_used === 'board_hole'
                ? 'Lấp bàn'
                : '2D'}{' '}
              · {solveResult.rows}×{solveResult.cols} · {solveResult.elapsed_ms.toFixed(0)}ms
            </span>
          )}
        </div>

        {/* Mode selector + optional target cols */}
        <div className="flex items-center gap-1.5">
          <div className="grid grid-cols-4 gap-1 p-0.5 rounded-lg bg-slate-950 border border-slate-800 flex-1">
            {(
              [
                ['auto', 'Tự động'],
                ['board_hole', 'Lấp bàn'],
                ['border_only', 'Viền 1D'],
                ['grid_2d', 'Lưới 2D'],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                onClick={() => setSolveMode(m)}
                className={`py-1 rounded-md text-[10px] font-semibold transition ${
                  solveMode === m
                    ? 'bg-sky-600 text-white'
                    : 'text-slate-400 active:bg-slate-800'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <input
            type="number"
            min={1}
            max={200}
            value={targetColsInput}
            onChange={(e) => setTargetColsInput(e.target.value)}
            placeholder="Số cột"
            className="w-20 px-2 py-1 rounded-lg bg-slate-950 border border-slate-700 text-[11px] text-white placeholder:text-slate-500 text-center"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <button
            onClick={handleRunSolve}
            disabled={busy}
            className="py-2.5 px-2 rounded-xl bg-amber-500 active:bg-amber-600 disabled:opacity-60 text-slate-950 font-bold text-xs flex items-center justify-center gap-1.5"
          >
            <Play className="w-4 h-4 fill-current" />
            {busy ? 'Đang tính...' : 'Chạy Solver'}
          </button>
          <button
            onClick={handleClearAllLocks}
            disabled={busy || lockedCount === 0}
            className="py-2.5 px-2 rounded-xl bg-slate-800 border border-slate-600 active:bg-slate-700 disabled:opacity-40 text-slate-200 font-bold text-xs flex items-center justify-center gap-1.5"
          >
            <Unlock className="w-4 h-4" />
            Bỏ chốt tất cả
          </button>
        </div>
        {err && (
          <div className="px-2.5 py-1.5 rounded-lg bg-rose-950 border border-rose-700 text-rose-200 text-xs">
            {err}
          </div>
        )}
      </div>

      {/* Pan & 2-Finger Pinch-to-Zoom Grid Viewport */}
      <div
        ref={viewportRef}
        className="relative flex-1 overflow-hidden bg-slate-950 touch-none pb-20"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      >
        {!solveResult || solveResult.cells.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center p-6 text-center text-slate-400 text-sm">
            <p className="mb-2">Chưa có bản đồ lắp ghép.</p>
            <p className="text-xs text-slate-500">
              Bấm <strong className="text-amber-400">Chạy Solver</strong> ở trên để tự động ghép toàn bộ mảnh trong kho.
            </p>
          </div>
        ) : (
          <div
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${scale})`,
              transformOrigin: '0 0',
            }}
            className="inline-block"
          >
            <div
              className={`relative grid ${
                solveResult.mode_used === 'board_hole' && boardContext.progress_warped_url
                  ? 'gap-0 p-0'
                  : 'gap-1.5 p-2'
              }`}
              style={{
                gridTemplateColumns: `repeat(${solveResult.cols}, ${
                  solveResult.mode_used === 'board_hole' ? 68 : 88
                }px)`,
              }}
            >
              {solveResult.mode_used === 'board_hole' && boardContext.progress_warped_url && (
                <img
                  src={boardContext.progress_warped_url}
                  alt="Nền bàn đang xếp"
                  className="absolute inset-0 w-full h-full object-fill pointer-events-none opacity-95"
                />
              )}
              {solveResult.cells.map((cell) => {
                const isBoardHole = solveResult.mode_used === 'board_hole'
                const cellDim = isBoardHole ? 'w-[68px] h-[68px]' : 'w-[88px] h-[88px]'
                if (cell.cell_status === 'occupied') {
                  return (
                    <div
                      key={`${cell.row},${cell.col}`}
                      className={`relative ${cellDim} border border-white/10 bg-transparent pointer-events-none`}
                    />
                  )
                }
                if (cell.cell_status === 'ignored') {
                  return (
                    <div
                      key={`${cell.row},${cell.col}`}
                      className={`relative ${cellDim} border border-slate-700/40 bg-slate-950/60 pointer-events-none`}
                    />
                  )
                }
                const piece = cell.piece_id != null ? pieceMap.get(cell.piece_id) : undefined
                return (
                  <button
                    key={`${cell.row},${cell.col}`}
                    onClick={() => {
                      if (gestureMovedRef.current) return
                      openCellSheet(cell)
                    }}
                    className={`relative ${cellDim} ${
                      isBoardHole ? 'rounded-md border' : 'rounded-xl border-2'
                    } ${
                      piece ? 'bg-slate-900/90' : 'bg-cyan-950/35'
                    } overflow-hidden flex items-center justify-center ${confidenceBorder(
                      cell.confidence,
                      cell.locked
                    )}`}
                  >
                    {piece ? (
                      <>
                        <img
                          src={piece.crop_url}
                          alt={`#${piece.id}`}
                          className={`${
                            isBoardHole ? 'w-[58px] h-[58px]' : 'w-[74px] h-[74px]'
                          } object-contain pointer-events-none`}
                          style={{ transform: `rotate(${cell.rotation_deg}deg)` }}
                        />
                        <span className="absolute top-0.5 left-0.5 px-1 py-0.5 rounded bg-slate-950/90 text-[9px] font-bold text-amber-300 leading-none">
                          #{piece.id}
                        </span>
                        {piece.cluster_id != null && (
                          <span className="absolute bottom-0.5 right-0.5 px-1 py-0.5 rounded bg-cyan-900/90 text-[8px] font-bold text-cyan-200 leading-none">
                            C{piece.cluster_id}
                          </span>
                        )}
                      </>
                    ) : (
                      <span className="text-[9px] text-cyan-200/80">
                        {cell.row},{cell.col}
                      </span>
                    )}
                    {cell.locked && (
                      <span className="absolute top-0.5 right-0.5 p-0.5 rounded bg-emerald-600 text-white">
                        <Lock className="w-2.5 h-2.5" />
                      </span>
                    )}
                  </button>
                )
              })}
            </div>
          </div>
        )}

        {/* Floating Zoom Controls (1-hand thumb access) */}
        <div className="fixed right-3 bottom-24 z-20 flex flex-col gap-2">
          <button
            onClick={() => setScale((s) => Math.min(3.0, Number((s + 0.25).toFixed(2))))}
            className="w-10 h-10 rounded-full bg-slate-800/95 border border-slate-600 text-white flex items-center justify-center shadow-lg active:bg-slate-700"
            aria-label="Phóng to"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            onClick={() => setScale((s) => Math.max(0.35, Number((s - 0.25).toFixed(2))))}
            className="w-10 h-10 rounded-full bg-slate-800/95 border border-slate-600 text-white flex items-center justify-center shadow-lg active:bg-slate-700"
            aria-label="Thu nhỏ"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <button
            onClick={() => {
              setScale(1)
              setPan({ x: 16, y: 16 })
            }}
            className="w-10 h-10 rounded-full bg-slate-800/95 border border-slate-600 text-white flex items-center justify-center shadow-lg active:bg-slate-700"
            aria-label="Căn lại"
          >
            <Maximize2 className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Bottom Sheet for Cell Inspection */}
      {selectedCell && (
        <div
          className="fixed inset-0 z-40 bg-black/70 flex items-end"
          onClick={() => setSelectedKey(null)}
        >
          <div
            className="w-full max-w-lg mx-auto bg-slate-900 border-t border-slate-700 rounded-t-3xl p-4 pb-6 space-y-3 max-h-[85vh] overflow-y-auto"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-white">
                  Ô ({selectedCell.row}, {selectedCell.col})
                  {selectedPiece && (
                    <span className="ml-2 text-amber-300">#{selectedPiece.id}</span>
                  )}
                </h3>
                <p className="text-xs text-slate-400">
                  Xoay {selectedCell.rotation_deg}° · Tin cậy:{' '}
                  {selectedCell.confidence === 'high'
                    ? 'Cao (Xanh)'
                    : selectedCell.confidence === 'medium'
                    ? 'Trung bình (Vàng)'
                    : 'Thấp (Đỏ)'}
                </p>
              </div>
              <button
                onClick={() => setSelectedKey(null)}
                className="p-2 rounded-full bg-slate-800 text-slate-300"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Primary Actions */}
            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={() => handleToggleLock(selectedCell)}
                disabled={busy || selectedCell.piece_id == null}
                className={`py-3 rounded-xl font-semibold text-sm flex items-center justify-center gap-1.5 disabled:opacity-50 ${
                  selectedCell.locked
                    ? 'bg-slate-700 text-white active:bg-slate-600'
                    : 'bg-emerald-600 text-white active:bg-emerald-700'
                }`}
              >
                {selectedCell.locked ? (
                  <>
                    <Unlock className="w-4 h-4" /> Bỏ chốt (Unlock)
                  </>
                ) : (
                  <>
                    <Lock className="w-4 h-4" /> Chốt ô này (Lock)
                  </>
                )}
              </button>
              <button
                onClick={() => {
                  if (selectedPiece) {
                    onLocatePiece(selectedPiece)
                  }
                }}
                disabled={!selectedPiece}
                className="py-3 rounded-xl bg-sky-600 active:bg-sky-700 disabled:opacity-50 text-white font-semibold text-sm flex items-center justify-center gap-1.5"
              >
                <Crosshair className="w-4 h-4" />
                Chỉ vị trí trên khay
              </button>
            </div>

            {/* Top 5 Candidates */}
            <div className="space-y-1.5">
              <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
                Top 5 ứng viên (chạm để đổi &amp; chốt)
              </div>
              {selectedCell.candidates.length === 0 ? (
                <div className="text-xs text-slate-500 py-2">
                  Không có ứng viên nào khác cho ô này.
                </div>
              ) : (
                <div className="space-y-1.5">
                  {selectedCell.candidates.map((cand, i) => {
                    const cp = pieceMap.get(cand.piece_id)
                    if (!cp) return null
                    const isCurrent =
                      selectedCell.piece_id === cand.piece_id &&
                      selectedCell.rotation_deg === cand.rotation_deg
                    return (
                      <button
                        key={`${cand.piece_id}-${cand.rotation_deg}`}
                        onClick={() =>
                          handleSwapCandidate(selectedCell, cand.piece_id, cand.rotation_deg)
                        }
                        disabled={busy}
                        className={`w-full p-2 rounded-xl border flex items-center gap-3 text-left transition ${
                          isCurrent
                            ? 'bg-emerald-950/60 border-emerald-500'
                            : 'bg-slate-800/80 border-slate-700 active:bg-slate-700'
                        }`}
                      >
                        <div className="w-12 h-12 rounded-lg bg-slate-950 flex items-center justify-center p-1 shrink-0">
                          <img
                            src={cp.crop_url}
                            alt={`#${cp.id}`}
                            className="max-w-full max-h-full object-contain"
                            style={{ transform: `rotate(${cand.rotation_deg}deg)` }}
                          />
                        </div>
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="font-bold text-sm text-amber-300">
                              #{i + 1} · Mảnh #{cp.id}
                            </span>
                            {cand.is_best_buddy && (
                              <span className="px-1.5 py-0.5 rounded bg-emerald-600/30 border border-emerald-500 text-emerald-300 text-[10px] font-semibold">
                                Best Buddy
                              </span>
                            )}
                          </div>
                          <div className="text-xs text-slate-400 font-mono">
                            Xoay {cand.rotation_deg}° · Cost: {cand.score.toFixed(3)}
                          </div>
                        </div>
                      </button>
                    )
                  })}
                </div>
              )}
            </div>

            {/* Manual Piece Assignment */}
            <div className="pt-2.5 border-t border-slate-800 space-y-2">
              <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
                Gán thủ công mảnh #ID
              </div>
              <div className="flex items-center gap-2">
                <div className="w-12 h-12 rounded-lg bg-slate-950 border border-slate-700 flex items-center justify-center p-1 shrink-0">
                  {manualPiece && (
                    <img
                      src={manualPiece.crop_url}
                      alt={`#${manualPiece.id}`}
                      className="max-w-full max-h-full object-contain"
                      style={{ transform: `rotate(${manualRot}deg)` }}
                    />
                  )}
                </div>
                <select
                  value={manualPieceId ?? ''}
                  onChange={(e) => setManualPieceId(Number(e.target.value))}
                  className="flex-1 px-2.5 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-xs text-white"
                >
                  {pieces.map((p) => (
                    <option key={p.id} value={p.id}>
                      #{p.id} {lockedPieceIds.has(p.id) ? '(Đã chốt)' : ''}
                    </option>
                  ))}
                </select>
                <button
                  onClick={() => setManualRot((r) => (r + 90) % 360)}
                  className="px-2.5 py-2.5 rounded-xl bg-slate-800 border border-slate-600 text-slate-200 text-xs font-semibold flex items-center gap-1 active:bg-slate-700"
                >
                  <RotateCw className="w-3.5 h-3.5" />
                  {manualRot}°
                </button>
              </div>
              <button
                onClick={() => {
                  if (manualPieceId != null) {
                    void handleSwapCandidate(selectedCell, manualPieceId, manualRot)
                  }
                }}
                disabled={busy || manualPieceId == null}
                className="w-full py-2.5 rounded-xl bg-amber-500 active:bg-amber-600 disabled:opacity-50 text-slate-950 font-bold text-xs"
              >
                Gán &amp; Chốt mảnh #{manualPieceId ?? '?'} (xoay {manualRot}°)
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
