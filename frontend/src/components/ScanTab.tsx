import { useRef, useState } from 'react'
import { Camera, Pipette, RefreshCw, Sliders, Trash2 } from 'lucide-react'
import {
  deleteBatch,
  deleteReferenceBoard,
  promoteCluster,
  resegmentBatch,
  uploadBatch,
  uploadReferenceBoard,
} from '../api'
import type {
  BatchRecord,
  HSVParams,
  MergedBlobRecord,
  SegmentMode,
  SegmentParams,
} from '../types'

interface Props {
  batches: BatchRecord[]
  referenceBoardUrl: string | null
  onStateChanged: () => Promise<void>
}

const DEFAULT_BLUE: HSVParams = { h_min: 85, h_max: 140, s_min: 60, v_min: 20 }
const DEFAULT_GREEN: HSVParams = { h_min: 35, h_max: 85, s_min: 55, v_min: 20 }

const DEFAULT_SEG_PARAMS: SegmentParams = {
  mode: 'auto_lab',
  delta_e: 15,
  shadow_suppress: true,
  bg_samples: [],
  hsv: DEFAULT_BLUE,
}

type ViewMode = 'annotated' | 'mask' | 'orig'

function batchToSegParams(b: BatchRecord): SegmentParams {
  if (b.segment_params) {
    return {
      mode: b.segment_params.mode,
      delta_e: b.segment_params.delta_e,
      shadow_suppress: b.segment_params.shadow_suppress,
      bg_samples: b.segment_params.bg_samples ?? [],
      hsv: b.segment_params.hsv ?? b.hsv_params ?? DEFAULT_BLUE,
    }
  }
  return {
    ...DEFAULT_SEG_PARAMS,
    hsv: b.hsv_params ?? DEFAULT_BLUE,
  }
}

export function ScanTab({ batches, referenceBoardUrl, onStateChanged }: Props) {
  const fileRef = useRef<HTMLInputElement>(null)
  const refFileRef = useRef<HTMLInputElement>(null)
  const [segParams, setSegParams] = useState<SegmentParams>(DEFAULT_SEG_PARAMS)
  const [selectedBatchId, setSelectedBatchId] = useState<number | null>(null)
  const [viewMode, setViewMode] = useState<ViewMode>('annotated')
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [promoteBlob, setPromoteBlob] = useState<MergedBlobRecord | null>(null)
  const [promoRows, setPromoRows] = useState(1)
  const [promoCols, setPromoCols] = useState(2)

  const activeBatch =
    batches.find((b) => b.id === selectedBatchId) ?? batches[batches.length - 1] ?? null

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setBusy(true)
    setErr(null)
    setMsg(null)
    try {
      const uploadParams: SegmentParams =
        segParams.mode === 'sample_lab'
          ? { ...segParams, mode: 'auto_lab', bg_samples: [] }
          : segParams
      const res = await uploadBatch(file, uploadParams)
      setSelectedBatchId(res.batch.id)
      setViewMode('annotated')
      setMsg(
        `Đã tách được ${res.new_pieces.length} mảnh ở Đợt #${res.batch.id} (tỉ lệ ${res.batch.scale_factor.toFixed(2)})`
      )
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi tải ảnh')
    } finally {
      setBusy(false)
    }
  }

  async function handleResegment(overrideParams?: SegmentParams) {
    if (!activeBatch) return
    const nextParams = overrideParams ?? segParams
    setBusy(true)
    setErr(null)
    setMsg(null)
    try {
      const res = await resegmentBatch(activeBatch.id, nextParams)
      setMsg(`Chạy lại Đợt #${res.batch.id}: tách được ${res.new_pieces.length} mảnh`)
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi tách lại')
    } finally {
      setBusy(false)
    }
  }

  async function handleDeleteBatch(id: number) {
    if (!confirm(`Xóa Đợt #${id} và toàn bộ mảnh thuộc đợt này?`)) return
    setBusy(true)
    setErr(null)
    try {
      await deleteBatch(id)
      if (selectedBatchId === id) setSelectedBatchId(null)
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi xóa đợt')
    } finally {
      setBusy(false)
    }
  }

  function handleModeChange(mode: SegmentMode) {
    setSegParams((prev) => ({ ...prev, mode }))
    if (mode === 'sample_lab' && activeBatch) {
      setViewMode('orig')
    }
  }

  function handleImageTap(e: React.MouseEvent<HTMLImageElement>) {
    if (segParams.mode !== 'sample_lab') return
    const rect = e.currentTarget.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return
    const xr = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    const yr = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height))
    setSegParams((prev) => {
      const next = [...prev.bg_samples]
      if (next.length >= 5) next.shift()
      next.push([Number(xr.toFixed(4)), Number(yr.toFixed(4))])
      return { ...prev, bg_samples: next }
    })
  }

  function removeSamplePoint(idx: number, e: React.MouseEvent) {
    e.stopPropagation()
    setSegParams((prev) => ({
      ...prev,
      bg_samples: prev.bg_samples.filter((_, i) => i !== idx),
    }))
  }

  function openPromoteModal(blob: MergedBlobRecord) {
    setPromoteBlob(blob)
    setPromoRows(blob.suggested_rows || 1)
    setPromoCols(blob.suggested_cols || 2)
    setErr(null)
  }

  async function handleConfirmPromote() {
    if (!activeBatch || !promoteBlob) return
    setBusy(true)
    setErr(null)
    setMsg(null)
    try {
      const res = await promoteCluster(activeBatch.id, {
        blob_id: promoteBlob.blob_id,
        rows: promoRows,
        cols: promoCols,
      })
      setMsg(
        `Đã tách cụm Dinh #${promoteBlob.blob_id} thành ${res.new_pieces.length} siêu mảnh (${res.cluster.name})`
      )
      setPromoteBlob(null)
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi tách cụm')
    } finally {
      setBusy(false)
    }
  }

  async function handleReferenceUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setBusy(true)
    setErr(null)
    setMsg(null)
    try {
      await uploadReferenceBoard(file)
      setMsg('Đã lưu ảnh tranh mẫu (Reference Board) cho AI / MCP đối chiếu.')
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi lưu ảnh mẫu')
    } finally {
      setBusy(false)
    }
  }

  async function handleDeleteReference() {
    if (!confirm('Xóa ảnh tranh mẫu hiện tại?')) return
    setBusy(true)
    setErr(null)
    try {
      await deleteReferenceBoard()
      setMsg('Đã xóa ảnh tranh mẫu.')
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi xóa ảnh mẫu')
    } finally {
      setBusy(false)
    }
  }

  const displayedImgUrl = activeBatch
    ? viewMode === 'mask' && activeBatch.mask_url
      ? activeBatch.mask_url
      : viewMode === 'orig'
      ? activeBatch.orig_url
      : activeBatch.annotated_url
    : null

  const debugStats = activeBatch?.debug_stats ?? null

  return (
    <div className="flex flex-col h-full overflow-y-auto px-3 pt-3 pb-24 space-y-3">
      {/* Capture button */}
      <input
        ref={fileRef}
        type="file"
        accept="image/*"
        capture="environment"
        onChange={handleFileChange}
        className="hidden"
      />
      <button
        onClick={() => fileRef.current?.click()}
        disabled={busy}
        className="w-full py-4 px-4 rounded-2xl bg-amber-500 active:bg-amber-600 disabled:opacity-60 text-slate-950 font-bold text-lg flex items-center justify-center gap-2.5 shadow-lg shadow-amber-900/30"
      >
        <Camera className="w-6 h-6" />
        {busy ? 'Đang xử lý ảnh...' : 'Chụp / Tải ảnh đợt mới'}
      </button>

      {msg && (
        <div className="px-3 py-2 rounded-xl bg-emerald-950/70 border border-emerald-700 text-emerald-200 text-sm">
          {msg}
        </div>
      )}
      {err && (
        <div className="px-3 py-2 rounded-xl bg-rose-950/70 border border-rose-700 text-rose-200 text-sm">
          {err}
        </div>
      )}

      {/* Reference Board Card (for AI/MCP visual comparison) */}
      <input
        ref={refFileRef}
        type="file"
        accept="image/*"
        capture="environment"
        onChange={handleReferenceUpload}
        className="hidden"
      />
      <div className="p-3 rounded-2xl bg-slate-900 border border-slate-800 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-xs font-semibold text-slate-200">
              Ảnh tranh mẫu đang lắp (Reference cho AI/MCP)
            </div>
            <div className="text-[11px] text-slate-400">
              Chụp toàn bộ tranh để AI đối chiếu chuyển sắc & khoảng trống qua MCP
            </div>
          </div>
          {referenceBoardUrl && (
            <button
              onClick={handleDeleteReference}
              disabled={busy}
              className="p-2 rounded-lg bg-slate-800 text-rose-300 active:bg-rose-950 shrink-0"
              aria-label="Xóa ảnh mẫu"
              title="Xóa ảnh mẫu"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          )}
        </div>
        {referenceBoardUrl && (
          <img
            src={referenceBoardUrl}
            alt="Ảnh tranh mẫu"
            className="w-full max-h-40 object-cover rounded-xl border border-slate-700"
          />
        )}
        <button
          onClick={() => refFileRef.current?.click()}
          disabled={busy}
          className="w-full py-2.5 px-3 rounded-xl bg-slate-800 active:bg-slate-700 border border-slate-700 text-slate-100 text-xs font-semibold flex items-center justify-center gap-2 disabled:opacity-60"
        >
          <Camera className="w-4 h-4 text-sky-400" />
          {referenceBoardUrl ? 'Chụp lại / Thay ảnh mẫu' : 'Chụp / Đặt làm ảnh mẫu'}
        </button>
      </div>

      {/* Segmentation Controls */}
      <div className="p-3.5 rounded-2xl bg-slate-900 border border-slate-800 space-y-3">
        <div className="flex items-center gap-1.5 text-sm font-semibold text-slate-200">
          <Sliders className="w-4 h-4 text-sky-400" />
          Chế độ tách nền
        </div>

        {/* 3-mode selector */}
        <div className="grid grid-cols-3 gap-1.5 p-1 rounded-xl bg-slate-950 border border-slate-800">
          <button
            onClick={() => handleModeChange('auto_lab')}
            className={`py-2 rounded-lg text-xs font-semibold transition ${
              segParams.mode === 'auto_lab'
                ? 'bg-sky-600 text-white shadow'
                : 'text-slate-400 active:bg-slate-800'
            }`}
          >
            Tự động Lab
          </button>
          <button
            onClick={() => handleModeChange('sample_lab')}
            className={`py-2 rounded-lg text-xs font-semibold transition flex items-center justify-center gap-1 ${
              segParams.mode === 'sample_lab'
                ? 'bg-cyan-600 text-white shadow'
                : 'text-slate-400 active:bg-slate-800'
            }`}
          >
            <Pipette className="w-3.5 h-3.5" />
            Chấm nền
          </button>
          <button
            onClick={() => handleModeChange('hsv')}
            className={`py-2 rounded-lg text-xs font-semibold transition ${
              segParams.mode === 'hsv'
                ? 'bg-indigo-600 text-white shadow'
                : 'text-slate-400 active:bg-slate-800'
            }`}
          >
            HSV
          </button>
        </div>

        {/* Auto-Lab / Sample-Lab controls */}
        {(segParams.mode === 'auto_lab' || segParams.mode === 'sample_lab') && (
          <div className="space-y-2.5 text-xs">
            <label className="block">
              <div className="flex justify-between mb-1 text-slate-300">
                <span>Độ nhạy tách nền (ΔE)</span>
                <span className="font-mono text-sky-300">{segParams.delta_e}</span>
              </div>
              <input
                type="range"
                min={4}
                max={40}
                step={1}
                value={segParams.delta_e}
                onChange={(e) =>
                  setSegParams((p) => ({ ...p, delta_e: Number(e.target.value) }))
                }
                className="w-full accent-sky-400"
              />
              <div className="flex justify-between text-[10px] text-slate-500 mt-0.5">
                <span>Bắt mạnh (dễ nhiễu)</span>
                <span>Lọc sạch (mạnh tay)</span>
              </div>
            </label>

            <label className="flex items-center justify-between py-1 text-slate-300">
              <span>Khử bóng đổ tối quanh mảnh</span>
              <input
                type="checkbox"
                checked={segParams.shadow_suppress}
                onChange={(e) =>
                  setSegParams((p) => ({ ...p, shadow_suppress: e.target.checked }))
                }
                className="w-4 h-4 accent-sky-400"
              />
            </label>

            {segParams.mode === 'sample_lab' && (
              <div className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-xl bg-cyan-950/50 border border-cyan-800/70">
                <span className="text-[11px] text-cyan-200">
                  Chạm 1–5 điểm vào vải nền trên ảnh ({segParams.bg_samples.length}/5 điểm)
                </span>
                {segParams.bg_samples.length > 0 && (
                  <button
                    onClick={() => setSegParams((p) => ({ ...p, bg_samples: [] }))}
                    className="shrink-0 px-2 py-1 rounded-lg bg-cyan-900/80 text-cyan-100 text-[11px] font-medium active:bg-cyan-800"
                  >
                    Xóa điểm
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        {/* Classic HSV controls */}
        {segParams.mode === 'hsv' && (
          <div className="space-y-2.5 text-xs">
            <div className="flex gap-1.5">
              <button
                onClick={() => setSegParams((p) => ({ ...p, hsv: DEFAULT_BLUE }))}
                className="px-2.5 py-1 rounded-lg text-xs font-medium bg-blue-900/70 border border-blue-600 text-blue-200 active:bg-blue-800"
              >
                Nền xanh dương
              </button>
              <button
                onClick={() => setSegParams((p) => ({ ...p, hsv: DEFAULT_GREEN }))}
                className="px-2.5 py-1 rounded-lg text-xs font-medium bg-emerald-900/70 border border-emerald-600 text-emerald-200 active:bg-emerald-800"
              >
                Nền xanh lá
              </button>
            </div>

            <label className="block">
              <div className="flex justify-between mb-1 text-slate-300">
                <span>Hue Min</span>
                <span className="font-mono text-sky-300">{segParams.hsv.h_min}</span>
              </div>
              <input
                type="range"
                min={0}
                max={179}
                value={segParams.hsv.h_min}
                onChange={(e) =>
                  setSegParams((p) => ({
                    ...p,
                    hsv: { ...p.hsv, h_min: Number(e.target.value) },
                  }))
                }
                className="w-full accent-sky-400"
              />
            </label>

            <label className="block">
              <div className="flex justify-between mb-1 text-slate-300">
                <span>Hue Max</span>
                <span className="font-mono text-sky-300">{segParams.hsv.h_max}</span>
              </div>
              <input
                type="range"
                min={0}
                max={179}
                value={segParams.hsv.h_max}
                onChange={(e) =>
                  setSegParams((p) => ({
                    ...p,
                    hsv: { ...p.hsv, h_max: Number(e.target.value) },
                  }))
                }
                className="w-full accent-sky-400"
              />
            </label>

            <label className="block">
              <div className="flex justify-between mb-1 text-slate-300">
                <span>Saturation Min</span>
                <span className="font-mono text-sky-300">{segParams.hsv.s_min}</span>
              </div>
              <input
                type="range"
                min={0}
                max={255}
                value={segParams.hsv.s_min}
                onChange={(e) =>
                  setSegParams((p) => ({
                    ...p,
                    hsv: { ...p.hsv, s_min: Number(e.target.value) },
                  }))
                }
                className="w-full accent-sky-400"
              />
            </label>
          </div>
        )}

        {activeBatch && (
          <button
            onClick={() => handleResegment()}
            disabled={busy}
            className="w-full py-2.5 rounded-xl bg-sky-600 active:bg-sky-700 disabled:opacity-50 text-white font-semibold text-sm flex items-center justify-center gap-2"
          >
            <RefreshCw className={`w-4 h-4 ${busy ? 'animate-spin' : ''}`} />
            Chạy lại tách mảnh (Đợt #{activeBatch.id})
          </button>
        )}
      </div>

      {/* Batch List */}
      <div className="space-y-2">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400 px-1">
          Các đợt đã chụp ({batches.length})
        </h2>
        {batches.length === 0 ? (
          <div className="p-6 rounded-2xl bg-slate-900/60 border border-dashed border-slate-700 text-center text-sm text-slate-400">
            Chưa có đợt nào. Trải 20–30 mảnh lên vải nền rồi bấm nút chụp ở trên.
          </div>
        ) : (
          <div className="flex gap-2 overflow-x-auto pb-1">
            {batches.map((b) => {
              const selected = activeBatch?.id === b.id
              return (
                <button
                  key={b.id}
                  onClick={() => {
                    setSelectedBatchId(b.id)
                    setSegParams(batchToSegParams(b))
                  }}
                  className={`shrink-0 px-3.5 py-2 rounded-xl border text-left transition ${
                    selected
                      ? 'bg-sky-950/80 border-sky-400 text-white'
                      : 'bg-slate-900 border-slate-800 text-slate-300'
                  }`}
                >
                  <div className="font-bold text-sm">Đợt #{b.id}</div>
                  <div className="text-[11px] text-slate-400">
                    {b.piece_ids.length} mảnh · ×{b.scale_factor.toFixed(2)}
                  </div>
                </button>
              )
            })}
          </div>
        )}
      </div>

      {/* Selected Batch Viewer */}
      {activeBatch && displayedImgUrl && (
        <div className="rounded-2xl bg-slate-900 border border-slate-800 overflow-hidden">
          <div className="flex items-center justify-between px-3 py-2 border-b border-slate-800">
            <div>
              <div className="font-semibold text-sm text-white">
                Đợt #{activeBatch.id} — {activeBatch.piece_ids.length} mảnh
              </div>
              <div className="text-[11px] text-slate-400">
                Scale chuẩn: {activeBatch.scale_factor.toFixed(3)} · {activeBatch.width}×
                {activeBatch.height}px
              </div>
            </div>
            <button
              onClick={() => handleDeleteBatch(activeBatch.id)}
              disabled={busy}
              className="p-2 rounded-lg bg-rose-950/70 text-rose-300 active:bg-rose-900"
              aria-label="Xóa đợt"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          </div>

          {/* 3-tab View Switcher */}
          <div className="grid grid-cols-3 gap-1 p-1.5 bg-slate-950/80 border-b border-slate-800">
            <button
              onClick={() => setViewMode('annotated')}
              className={`py-1.5 rounded-lg text-[11px] font-semibold transition ${
                viewMode === 'annotated'
                  ? 'bg-slate-800 text-amber-300'
                  : 'text-slate-400 active:bg-slate-900'
              }`}
            >
              Đánh số (#ID)
            </button>
            <button
              onClick={() => setViewMode('mask')}
              disabled={!activeBatch.mask_url}
              className={`py-1.5 rounded-lg text-[11px] font-semibold transition disabled:opacity-40 ${
                viewMode === 'mask'
                  ? 'bg-slate-800 text-sky-300'
                  : 'text-slate-400 active:bg-slate-900'
              }`}
            >
              Mặt nạ (Mask)
            </button>
            <button
              onClick={() => setViewMode('orig')}
              className={`py-1.5 rounded-lg text-[11px] font-semibold transition ${
                viewMode === 'orig'
                  ? 'bg-slate-800 text-white'
                  : 'text-slate-400 active:bg-slate-900'
              }`}
            >
              Ảnh gốc
            </button>
          </div>

          {/* Interactive Image Container */}
          <div className="relative bg-slate-950">
            <img
              src={displayedImgUrl}
              alt={`Ảnh đợt ${activeBatch.id}`}
              onClick={handleImageTap}
              className={`w-full h-auto block ${
                segParams.mode === 'sample_lab' ? 'cursor-crosshair' : ''
              }`}
            />
            {segParams.mode === 'sample_lab' &&
              segParams.bg_samples.map(([xr, yr], idx) => (
                <button
                  key={`${xr}-${yr}-${idx}`}
                  onClick={(e) => removeSamplePoint(idx, e)}
                  style={{
                    left: `${xr * 100}%`,
                    top: `${yr * 100}%`,
                  }}
                  title="Chạm để xóa điểm mẫu nền"
                  className="absolute -translate-x-1/2 -translate-y-1/2 w-6 h-6 rounded-full border-2 border-white bg-cyan-500/80 text-slate-950 text-[10px] font-bold flex items-center justify-center shadow-lg"
                >
                  {idx + 1}
                </button>
              ))}
          </div>

          {/* Debug Stats Bar */}
          {debugStats && (
            <div
              className={`px-3 py-2 text-[11px] border-t leading-relaxed ${
                debugStats.kept === 0
                  ? 'bg-rose-950/60 border-rose-800 text-rose-200'
                  : 'bg-slate-950/90 border-slate-800 text-slate-300'
              }`}
            >
              <span className="font-mono font-semibold text-white">
                {debugStats.raw_contours} thô
              </span>{' '}
              → Loại:{' '}
              <span className="text-slate-400">
                {debugStats.rejected_too_small} nhỏ · {debugStats.rejected_border} viền ·{' '}
                {debugStats.rejected_shape} sai hình ·{' '}
                <span className={debugStats.rejected_too_large > 0 ? 'text-rose-300 font-semibold' : ''}>
                  {debugStats.rejected_too_large} dính/lớn
                </span>
              </span>{' '}
              → Giữ{' '}
              <span className="font-mono font-bold text-emerald-300">
                {debugStats.kept}
              </span>{' '}
              <span className="text-slate-500">({debugStats.elapsed_ms.toFixed(0)} ms)</span>
            </div>
          )}

          {/* Merged Blobs / Promote Super-Piece Panel */}
          {activeBatch.merged_blobs && activeBatch.merged_blobs.length > 0 && (
            <div className="px-3 py-2.5 bg-rose-950/35 border-t border-rose-800/70 space-y-2">
              <div className="text-xs font-semibold text-rose-200">
                Cụm dính phát hiện được ({activeBatch.merged_blobs.length}) — tách thành siêu mảnh cứng
              </div>
              <div className="flex flex-wrap gap-2">
                {activeBatch.merged_blobs.map((mb) => (
                  <button
                    key={mb.blob_id}
                    onClick={() => openPromoteModal(mb)}
                    className="px-3 py-1.5 rounded-xl bg-rose-900/70 border border-rose-500 text-rose-100 text-xs font-semibold active:bg-rose-800"
                  >
                    Dinh #{mb.blob_id} (~{mb.estimated_pieces} mảnh) → Tách {mb.suggested_rows}×
                    {mb.suggested_cols}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Promote Rectangular Cluster Modal */}
      {promoteBlob && activeBatch && (
        <div
          className="fixed inset-0 z-50 bg-black/75 flex items-end"
          onClick={() => setPromoteBlob(null)}
        >
          <div
            className="w-full max-w-lg mx-auto bg-slate-900 border-t border-slate-700 rounded-t-3xl p-4 pb-6 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-white">
                  Tách cụm dính #{promoteBlob.blob_id} (Đợt #{activeBatch.id})
                </h3>
                <p className="text-xs text-slate-400">
                  Chọn đúng số Hàng × Cột của cụm chữ nhật đang ghép sẵn trên drap
                </p>
              </div>
              <button
                onClick={() => setPromoteBlob(null)}
                className="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300 text-xs"
              >
                Đóng
              </button>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  [1, 2],
                  [2, 1],
                  [1, 3],
                  [3, 1],
                  [2, 2],
                  [2, 3],
                  [3, 2],
                ] as const
              ).map(([rr, cc]) => (
                <button
                  key={`${rr}x${cc}`}
                  onClick={() => {
                    setPromoRows(rr)
                    setPromoCols(cc)
                  }}
                  className={`px-3 py-1.5 rounded-lg border text-xs font-bold ${
                    promoRows === rr && promoCols === cc
                      ? 'bg-amber-500 border-amber-400 text-slate-950'
                      : 'bg-slate-800 border-slate-700 text-slate-200'
                  }`}
                >
                  {rr}×{cc}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <label className="block">
                <span className="text-slate-400">Số hàng (R)</span>
                <input
                  type="number"
                  min={1}
                  max={8}
                  value={promoRows}
                  onChange={(e) => setPromoRows(Math.max(1, Math.min(8, Number(e.target.value))))}
                  className="mt-1 w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white"
                />
              </label>
              <label className="block">
                <span className="text-slate-400">Số cột (C)</span>
                <input
                  type="number"
                  min={1}
                  max={8}
                  value={promoCols}
                  onChange={(e) => setPromoCols(Math.max(1, Math.min(8, Number(e.target.value))))}
                  className="mt-1 w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white"
                />
              </label>
            </div>

            <button
              onClick={handleConfirmPromote}
              disabled={busy}
              className="w-full py-3 rounded-xl bg-emerald-600 active:bg-emerald-700 disabled:opacity-50 text-white font-bold text-sm"
            >
              {busy
                ? 'Đang tách siêu mảnh...'
                : `Xác nhận tách thành ${promoRows}×${promoCols} (${promoRows * promoCols} mảnh)`}
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
