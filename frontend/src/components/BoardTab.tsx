import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, RotateCcw, Sparkles, Trash2, Wand2 } from 'lucide-react'
import {
  analyzeBoard,
  autoAlignBoard,
  deleteProgressBoard,
  deleteReferenceBoard,
  patchBoardCells,
  uploadProgressBoard,
  uploadReferenceBoard,
} from '../api'
import type { BoardContextState, OuterBorders } from '../types'
import { ImageSourceButtons } from './ImageSourceButtons'

interface Props {
  boardContext: BoardContextState
  onStateChanged: () => Promise<void>
}

const DEFAULT_CORNERS: number[][] = [
  [0, 0],
  [1, 0],
  [1, 1],
  [0, 1],
]

const CORNER_LABELS = ['1:TL', '2:TR', '3:BR', '4:BL']

function cloneCorners(corners?: number[][]): number[][] {
  if (!corners || corners.length !== 4) {
    return DEFAULT_CORNERS.map((p) => [p[0], p[1]])
  }
  return corners.map((p) => [Number(p[0] ?? 0), Number(p[1] ?? 0)])
}

export function BoardTab({ boardContext, onStateChanged }: Props) {
  const [subTab, setSubTab] = useState<'progress' | 'reference'>('progress')
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)

  const [gridRows, setGridRows] = useState(boardContext.grid_rows || 25)
  const [gridCols, setGridCols] = useState(boardContext.grid_cols || 40)
  const [outerBorders, setOuterBorders] = useState<OuterBorders>(
    boardContext.outer_borders ?? { top: true, right: true, bottom: true, left: true }
  )
  const [refCorners, setRefCorners] = useState<number[][]>(() =>
    cloneCorners(boardContext.reference_corners)
  )
  const [progCorners, setProgCorners] = useState<number[][]>(() =>
    cloneCorners(boardContext.progress_corners)
  )
  const [bgSamples, setBgSamples] = useState<number[][]>(boardContext.table_bg_samples ?? [])
  const [bgDeltaE, setBgDeltaE] = useState(boardContext.bg_delta_e || 16)
  const [stepView, setStepView] = useState<'corners' | 'wood' | 'mask'>('corners')
  const [activeCorner, setActiveCorner] = useState<number>(0)

  useEffect(() => {
    setGridRows(boardContext.grid_rows || 25)
    setGridCols(boardContext.grid_cols || 40)
    if (boardContext.outer_borders) setOuterBorders(boardContext.outer_borders)
    setRefCorners(cloneCorners(boardContext.reference_corners))
    setProgCorners(cloneCorners(boardContext.progress_corners))
    setBgSamples(boardContext.table_bg_samples ?? [])
    setBgDeltaE(boardContext.bg_delta_e || 16)
  }, [
    boardContext.grid_rows,
    boardContext.grid_cols,
    boardContext.outer_borders,
    boardContext.reference_corners,
    boardContext.progress_corners,
    boardContext.table_bg_samples,
    boardContext.bg_delta_e,
  ])

  async function handleRefUpload(file: File) {
    setBusy(true)
    setErr(null)
    setMsg(null)
    try {
      await uploadReferenceBoard(file)
      setMsg('Đã lưu ảnh tranh mẫu hoàn chỉnh.')
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi tải ảnh tranh mẫu')
    } finally {
      setBusy(false)
    }
  }

  async function handleRefDelete() {
    if (!confirm('Xóa ảnh tranh mẫu hiện tại?')) return
    setBusy(true)
    setErr(null)
    try {
      await deleteReferenceBoard()
      setMsg('Đã xóa ảnh tranh mẫu.')
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi xóa ảnh tranh mẫu')
    } finally {
      setBusy(false)
    }
  }

  async function handleProgUpload(file: File) {
    setBusy(true)
    setErr(null)
    setMsg(null)
    try {
      await uploadProgressBoard(file)
      setStepView('corners')
      setMsg('Đã tải ảnh bàn đang xếp. Hãy bấm Tự khớp hoặc chấm 4 góc phối cảnh.')
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi tải ảnh bàn đang xếp')
    } finally {
      setBusy(false)
    }
  }

  async function handleProgDelete() {
    if (!confirm('Xóa ảnh bàn đang xếp hiện tại?')) return
    setBusy(true)
    setErr(null)
    try {
      await deleteProgressBoard()
      setBgSamples([])
      setMsg('Đã xóa ảnh bàn đang xếp.')
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi xóa ảnh bàn đang xếp')
    } finally {
      setBusy(false)
    }
  }

  async function handleAutoAlign() {
    setBusy(true)
    setErr(null)
    setMsg(null)
    try {
      const res = await autoAlignBoard()
      if (res.matched && res.corners) {
        setProgCorners(cloneCorners(res.corners))
        setMsg('Đã tự động căn 4 góc khớp với ảnh tranh mẫu! Kiểm tra rồi bấm Phân tích.')
        await onStateChanged()
      } else {
        setErr('Không tự khớp đủ đặc trưng. Hãy chạm/kéo 4 góc thủ công trên ảnh.')
      }
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi tự căn khung')
    } finally {
      setBusy(false)
    }
  }

  async function handleAnalyze(preserveManual = false) {
    setBusy(true)
    setErr(null)
    setMsg(null)
    try {
      const res = await analyzeBoard({
        grid_rows: gridRows,
        grid_cols: gridCols,
        reference_corners: refCorners,
        progress_corners: progCorners,
        outer_borders: outerBorders,
        table_bg_samples: bgSamples,
        bg_delta_e: bgDeltaE,
        preserve_manual_cells: preserveManual,
      })
      setStepView('mask')
      setMsg(
        `Phân tích xong ${res.grid_rows}×${res.grid_cols}: ${res.occupied_count} đã lắp · ${res.hole_count} ô trống · ${res.frontier_edges.length} cạnh biên.`
      )
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi phân tích bàn đang xếp')
    } finally {
      setBusy(false)
    }
  }

  async function handleCellTap(r: number, c: number) {
    const cur = boardContext.cell_states[r]?.[c] ?? 'occupied'
    const next: 'occupied' | 'hole' | 'ignored' =
      cur === 'hole' ? 'occupied' : cur === 'occupied' ? 'ignored' : 'hole'
    setBusy(true)
    setErr(null)
    try {
      await patchBoardCells([{ row: r, col: c, state: next }])
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi cập nhật ô')
    } finally {
      setBusy(false)
    }
  }

  function handleWoodSampleTap(e: React.MouseEvent<HTMLImageElement>) {
    const rect = e.currentTarget.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return
    const xr = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    const yr = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height))
    setBgSamples((prev) => {
      const next = [...prev]
      if (next.length >= 5) next.shift()
      next.push([Number(xr.toFixed(4)), Number(yr.toFixed(4))])
      return next
    })
  }

  const toggleBorder = (key: keyof OuterBorders) => {
    setOuterBorders((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  return (
    <div className="flex flex-col h-full overflow-y-auto px-3 pt-3 pb-24 space-y-3">
      {/* Sub-tab switch */}
      <div className="grid grid-cols-2 gap-1.5 p-1 rounded-2xl bg-slate-900 border border-slate-800">
        <button
          onClick={() => setSubTab('progress')}
          className={`py-2 rounded-xl text-xs font-bold transition ${
            subTab === 'progress' ? 'bg-sky-600 text-white' : 'text-slate-400 active:bg-slate-800'
          }`}
        >
          Bàn Đang Xếp {boardContext.hole_count > 0 ? `(${boardContext.hole_count} trống)` : ''}
        </button>
        <button
          onClick={() => setSubTab('reference')}
          className={`py-2 rounded-xl text-xs font-bold transition ${
            subTab === 'reference'
              ? 'bg-amber-500 text-slate-950'
              : 'text-slate-400 active:bg-slate-800'
          }`}
        >
          Ảnh Tranh Mẫu {boardContext.reference_url ? '✓' : ''}
        </button>
      </div>

      {msg && (
        <div className="px-3 py-2 rounded-xl bg-emerald-950/70 border border-emerald-700 text-emerald-200 text-xs">
          {msg}
        </div>
      )}
      {err && (
        <div className="px-3 py-2 rounded-xl bg-rose-950/70 border border-rose-700 text-rose-200 text-xs">
          {err}
        </div>
      )}

      {subTab === 'reference' ? (
        <div className="p-3.5 rounded-2xl bg-slate-900 border border-slate-800 space-y-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-white">Ảnh Tranh Mẫu (Reference Box Art)</h2>
              <p className="text-[11px] text-slate-400">
                Dùng để tự động khớp phối cảnh và tính bản đồ màu chuyển sắc cho từng ô bầu trời.
              </p>
            </div>
            {boardContext.reference_url && (
              <button
                onClick={handleRefDelete}
                disabled={busy}
                className="p-2 rounded-lg bg-slate-800 text-rose-300 active:bg-rose-950 shrink-0"
                aria-label="Xóa ảnh mẫu"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            )}
          </div>

          <ImageSourceButtons
            onSelectFile={handleRefUpload}
            disabled={busy}
            variant="secondary"
            cameraLabel="Chụp ảnh mẫu"
            galleryLabel="Chọn từ thư viện"
          />

          {boardContext.reference_url ? (
            <div className="space-y-2">
              <CornerPicker
                imgUrl={boardContext.reference_url}
                corners={refCorners}
                activeCorner={activeCorner}
                onSelectCorner={setActiveCorner}
                onChangeCorners={setRefCorners}
              />
              <button
                type="button"
                onClick={() => setRefCorners(cloneCorners(DEFAULT_CORNERS))}
                className="px-3 py-1.5 rounded-lg bg-slate-800 text-slate-300 text-xs inline-flex items-center gap-1"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Đặt lại toàn ảnh
              </button>
            </div>
          ) : (
            <div className="p-6 rounded-xl border border-dashed border-slate-700 text-center text-xs text-slate-400">
              Chưa có ảnh tranh mẫu. Bạn có thể chụp mặt hộp tranh hoặc chọn ảnh nét từ thư viện.
            </div>
          )}
        </div>
      ) : (
        <div className="space-y-3">
          {/* Upload card */}
          <div className="p-3.5 rounded-2xl bg-slate-900 border border-slate-800 space-y-3">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h2 className="text-sm font-bold text-white">Ảnh Bàn Đang Xếp Dở</h2>
                <p className="text-[11px] text-slate-400">
                  Chụp phần tranh đã ghép kèm vùng trời trống trên bàn gỗ.
                </p>
              </div>
              {boardContext.progress_url && (
                <button
                  onClick={handleProgDelete}
                  disabled={busy}
                  className="p-2 rounded-lg bg-slate-800 text-rose-300 active:bg-rose-950 shrink-0"
                  aria-label="Xóa ảnh bàn"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              )}
            </div>

            <ImageSourceButtons
              onSelectFile={handleProgUpload}
              disabled={busy}
              variant="secondary"
              cameraLabel="Chụp bàn đang xếp"
              galleryLabel="Chọn từ thư viện"
            />
          </div>

          {/* Grid config */}
          <div className="p-3.5 rounded-2xl bg-slate-900 border border-slate-800 space-y-3">
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <label className="block">
                <span className="text-slate-400">Số hàng</span>
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={gridRows}
                  onChange={(e) => setGridRows(Math.max(1, Math.min(100, Number(e.target.value) || 1)))}
                  className="mt-1 w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white font-mono"
                />
              </label>
              <label className="block">
                <span className="text-slate-400">Số cột</span>
                <input
                  type="number"
                  min={1}
                  max={120}
                  value={gridCols}
                  onChange={(e) => setGridCols(Math.max(1, Math.min(120, Number(e.target.value) || 1)))}
                  className="mt-1 w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white font-mono"
                />
              </label>
            </div>

            <div className="space-y-1.5">
              <div className="text-[11px] text-slate-400">
                Viền ngoài thật (tắt cạnh nào nếu bạn chỉ chụp một phần bức tranh):
              </div>
              <div className="grid grid-cols-4 gap-1.5">
                {(
                  [
                    ['top', 'Trên'],
                    ['right', 'Phải'],
                    ['bottom', 'Dưới'],
                    ['left', 'Trái'],
                  ] as const
                ).map(([k, lbl]) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => toggleBorder(k)}
                    className={`py-2 rounded-xl text-xs font-semibold border transition ${
                      outerBorders[k]
                        ? 'bg-emerald-950/70 border-emerald-500 text-emerald-300'
                        : 'bg-slate-950 border-slate-700 text-slate-500'
                    }`}
                  >
                    {lbl} {outerBorders[k] ? '✓' : '✕'}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Interactive Alignment / Wood Sampling / Mask View */}
          {boardContext.progress_url && (
            <div className="p-3 rounded-2xl bg-slate-900 border border-slate-800 space-y-3">
              <div className="grid grid-cols-3 gap-1 p-1 rounded-xl bg-slate-950 border border-slate-800 text-[11px] font-semibold">
                <button
                  onClick={() => setStepView('corners')}
                  className={`py-1.5 rounded-lg ${
                    stepView === 'corners' ? 'bg-amber-500 text-slate-950' : 'text-slate-400'
                  }`}
                >
                  1. 4 Góc
                </button>
                <button
                  onClick={() => setStepView('wood')}
                  className={`py-1.5 rounded-lg ${
                    stepView === 'wood' ? 'bg-cyan-600 text-white' : 'text-slate-400'
                  }`}
                >
                  2. Nền gỗ
                </button>
                <button
                  onClick={() => setStepView('mask')}
                  disabled={!boardContext.progress_mask_url}
                  className={`py-1.5 rounded-lg disabled:opacity-40 ${
                    stepView === 'mask' ? 'bg-emerald-600 text-white' : 'text-slate-400'
                  }`}
                >
                  3. Mặt nạ
                </button>
              </div>

              {stepView === 'corners' && (
                <div className="space-y-2.5">
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={handleAutoAlign}
                      disabled={busy || !boardContext.reference_url}
                      className="flex-1 py-2.5 px-3 rounded-xl bg-sky-600 active:bg-sky-700 disabled:opacity-40 text-white text-xs font-bold flex items-center justify-center gap-1.5"
                    >
                      <Wand2 className="w-4 h-4" />
                      Tự khớp với Tranh Mẫu
                    </button>
                    <button
                      type="button"
                      onClick={() => setProgCorners(cloneCorners(DEFAULT_CORNERS))}
                      className="px-3 py-2.5 rounded-xl bg-slate-800 text-slate-300 text-xs font-semibold flex items-center gap-1"
                    >
                      <RotateCcw className="w-3.5 h-3.5" /> Đặt lại
                    </button>
                  </div>

                  <CornerPicker
                    imgUrl={boardContext.progress_url}
                    corners={progCorners}
                    activeCorner={activeCorner}
                    onSelectCorner={setActiveCorner}
                    onChangeCorners={setProgCorners}
                  />
                </div>
              )}

              {stepView === 'wood' && (
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between text-[11px] text-cyan-200 bg-cyan-950/50 border border-cyan-800/70 px-2.5 py-2 rounded-xl">
                    <span>Chạm 1–5 điểm vùng bàn gỗ trống ({bgSamples.length}/5)</span>
                    {bgSamples.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setBgSamples([])}
                        className="px-2 py-0.5 rounded bg-cyan-900 text-cyan-100"
                      >
                        Xóa điểm
                      </button>
                    )}
                  </div>

                  <div className="relative rounded-xl overflow-hidden bg-slate-950">
                    <img
                      src={boardContext.progress_warped_url || boardContext.progress_url}
                      alt="Chấm nền gỗ"
                      onClick={handleWoodSampleTap}
                      className="w-full block select-none cursor-crosshair"
                    />
                    {bgSamples.map((pt, i) => (
                      <div
                        key={i}
                        style={{ left: `${pt[0] * 100}%`, top: `${pt[1] * 100}%` }}
                        className="absolute -translate-x-1/2 -translate-y-1/2 w-6 h-6 rounded-full border-2 border-cyan-300 bg-cyan-500/30 flex items-center justify-center text-[10px] font-bold text-white pointer-events-none"
                      >
                        {i + 1}
                      </div>
                    ))}
                  </div>

                  <label className="block text-xs">
                    <div className="flex justify-between text-slate-300 mb-1">
                      <span>Ngưỡng tách mặt bàn gỗ (ΔE)</span>
                      <span className="font-mono text-sky-300">{bgDeltaE}</span>
                    </div>
                    <input
                      type="range"
                      min={4}
                      max={40}
                      step={1}
                      value={bgDeltaE}
                      onChange={(e) => setBgDeltaE(Number(e.target.value))}
                      className="w-full accent-sky-400"
                    />
                  </label>
                </div>
              )}

              {stepView === 'mask' && boardContext.progress_mask_url && (
                <div className="space-y-2">
                  <div className="text-[11px] text-slate-300 flex items-center gap-1.5">
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                    Đã lắp <strong className="text-emerald-300">{boardContext.occupied_count}</strong> · Trống{' '}
                    <strong className="text-cyan-300">{boardContext.hole_count}</strong> · Cạnh biên{' '}
                    <strong className="text-amber-300">{boardContext.frontier_edges.length}</strong>
                  </div>
                  <div className="relative rounded-xl overflow-hidden bg-slate-950">
                    <img
                      src={boardContext.progress_mask_url}
                      alt="Mặt nạ bàn ghép"
                      className="w-full block select-none"
                    />
                    {boardContext.cell_states.length > 0 && (
                      <div
                        className="absolute inset-0 grid"
                        style={{
                          gridTemplateColumns: `repeat(${boardContext.grid_cols}, 1fr)`,
                          gridTemplateRows: `repeat(${boardContext.grid_rows}, 1fr)`,
                        }}
                      >
                        {boardContext.cell_states.map((rowArr, r) =>
                          rowArr.map((_, c) => (
                            <button
                              key={`${r}-${c}`}
                              type="button"
                              disabled={busy}
                              onClick={() => void handleCellTap(r, c)}
                              className="w-full h-full border border-white/0 active:bg-white/25"
                              aria-label={`Ô ${r},${c}`}
                            />
                          ))
                        )}
                      </div>
                    )}
                  </div>
                  <p className="text-[11px] text-slate-400">
                    Chạm trực tiếp vào ô trên lưới để xoay vòng: Trống (Cyan) ↔ Đã lắp (Xanh lá) ↔ Bỏ qua.
                  </p>
                </div>
              )}

              <button
                type="button"
                onClick={() => void handleAnalyze(false)}
                disabled={busy}
                className="w-full py-3 rounded-xl bg-emerald-600 active:bg-emerald-700 disabled:opacity-50 text-white font-bold text-sm flex items-center justify-center gap-2"
              >
                <Sparkles className="w-4 h-4" />
                {busy ? 'Đang phân tích...' : 'Phân tích ô trống & viền khớp'}
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function CornerPicker({
  imgUrl,
  corners,
  activeCorner,
  onSelectCorner,
  onChangeCorners,
}: {
  imgUrl: string
  corners: number[][]
  activeCorner: number
  onSelectCorner: (idx: number) => void
  onChangeCorners: (next: number[][]) => void
}) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const draggingRef = useRef<number | null>(null)

  function pointFromClient(clientX: number, clientY: number): [number, number] | null {
    const rect = wrapRef.current?.getBoundingClientRect()
    if (!rect || rect.width <= 0 || rect.height <= 0) return null
    const x = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width))
    const y = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height))
    return [Number(x.toFixed(4)), Number(y.toFixed(4))]
  }

  function setCornerAt(idx: number, pt: [number, number]) {
    const next = corners.map((c, i) => (i === idx ? [pt[0], pt[1]] : [c[0], c[1]]))
    onChangeCorners(next)
  }

  function handleContainerClick(e: React.MouseEvent<HTMLDivElement>) {
    if (draggingRef.current !== null) return
    const pt = pointFromClient(e.clientX, e.clientY)
    if (!pt) return
    setCornerAt(activeCorner, pt)
    onSelectCorner((activeCorner + 1) % 4)
  }

  function handlePointerMove(e: React.PointerEvent<HTMLDivElement>) {
    if (draggingRef.current === null) return
    const pt = pointFromClient(e.clientX, e.clientY)
    if (!pt) return
    setCornerAt(draggingRef.current, pt)
  }

  function handlePointerUp() {
    draggingRef.current = null
  }

  const polygonPoints = corners.map((p) => `${p[0] * 100},${p[1] * 100}`).join(' ')

  return (
    <div className="space-y-2">
      <div className="grid grid-cols-4 gap-1">
        {CORNER_LABELS.map((lbl, idx) => (
          <button
            key={lbl}
            type="button"
            onClick={() => onSelectCorner(idx)}
            className={`py-1.5 rounded-lg text-[11px] font-bold border ${
              activeCorner === idx
                ? 'bg-amber-500 border-amber-400 text-slate-950'
                : 'bg-slate-950 border-slate-700 text-slate-300'
            }`}
          >
            {lbl}
          </button>
        ))}
      </div>

      <div
        ref={wrapRef}
        className="relative rounded-xl overflow-hidden bg-slate-950 touch-none select-none"
        onClick={handleContainerClick}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      >
        <img src={imgUrl} alt="Chọn 4 góc" className="w-full block pointer-events-none" />
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          className="absolute inset-0 w-full h-full pointer-events-none"
        >
          <polygon
            points={polygonPoints}
            fill="rgba(56, 189, 248, 0.16)"
            stroke="#38bdf8"
            strokeWidth="0.6"
          />
        </svg>

        {corners.map((pt, idx) => (
          <button
            key={idx}
            type="button"
            onPointerDown={(e) => {
              e.stopPropagation()
              e.currentTarget.setPointerCapture(e.pointerId)
              draggingRef.current = idx
              onSelectCorner(idx)
            }}
            onClick={(e) => e.stopPropagation()}
            style={{ left: `${pt[0] * 100}%`, top: `${pt[1] * 100}%` }}
            className="absolute -translate-x-1/2 -translate-y-1/2 w-11 h-11 flex items-center justify-center rounded-full touch-none"
            aria-label={`Kéo góc ${idx + 1}`}
          >
            <span
              className={`w-6 h-6 rounded-full border-2 flex items-center justify-center text-[11px] font-bold shadow ${
                activeCorner === idx
                  ? 'bg-amber-500 border-white text-slate-950'
                  : 'bg-sky-600 border-white text-white'
              }`}
            >
              {idx + 1}
            </span>
          </button>
        ))}
      </div>
      <p className="text-[11px] text-slate-400">
        Kéo vòng tròn (vùng chạm 44px) hoặc chọn Góc 1→4 rồi chạm lên ảnh để đặt điểm tránh bị ngón tay che.
      </p>
    </div>
  )
}
