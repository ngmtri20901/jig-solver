import { useRef, useState } from 'react'
import { Camera, RefreshCw, Sliders, Trash2 } from 'lucide-react'
import { deleteBatch, resegmentBatch, uploadBatch } from '../api'
import type { BatchRecord, HSVParams } from '../types'

interface Props {
  batches: BatchRecord[]
  onStateChanged: () => Promise<void>
}

const DEFAULT_BLUE: HSVParams = { h_min: 85, h_max: 140, s_min: 60, v_min: 20 }
const DEFAULT_GREEN: HSVParams = { h_min: 35, h_max: 85, s_min: 55, v_min: 20 }

export function ScanTab({ batches, onStateChanged }: Props) {
  const fileRef = useRef<HTMLInputElement>(null)
  const [hsv, setHsv] = useState<HSVParams>(DEFAULT_BLUE)
  const [selectedBatchId, setSelectedBatchId] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)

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
      const res = await uploadBatch(file, hsv)
      setSelectedBatchId(res.batch.id)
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

  async function handleResegment() {
    if (!activeBatch) return
    setBusy(true)
    setErr(null)
    setMsg(null)
    try {
      const res = await resegmentBatch(activeBatch.id, hsv)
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

      {/* HSV Controls */}
      <div className="p-3.5 rounded-2xl bg-slate-900 border border-slate-800 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 text-sm font-semibold text-slate-200">
            <Sliders className="w-4 h-4 text-sky-400" />
            Ngưỡng lọc nền HSV
          </div>
          <div className="flex gap-1.5">
            <button
              onClick={() => setHsv(DEFAULT_BLUE)}
              className="px-2.5 py-1 rounded-lg text-xs font-medium bg-blue-900/70 border border-blue-600 text-blue-200 active:bg-blue-800"
            >
              Nền xanh dương
            </button>
            <button
              onClick={() => setHsv(DEFAULT_GREEN)}
              className="px-2.5 py-1 rounded-lg text-xs font-medium bg-emerald-900/70 border border-emerald-600 text-emerald-200 active:bg-emerald-800"
            >
              Nền xanh lá
            </button>
          </div>
        </div>

        <div className="space-y-2.5 text-xs">
          <label className="block">
            <div className="flex justify-between mb-1 text-slate-300">
              <span>Hue Min</span>
              <span className="font-mono text-sky-300">{hsv.h_min}</span>
            </div>
            <input
              type="range"
              min={0}
              max={179}
              value={hsv.h_min}
              onChange={(e) => setHsv((p) => ({ ...p, h_min: Number(e.target.value) }))}
              className="w-full accent-sky-400"
            />
          </label>

          <label className="block">
            <div className="flex justify-between mb-1 text-slate-300">
              <span>Hue Max</span>
              <span className="font-mono text-sky-300">{hsv.h_max}</span>
            </div>
            <input
              type="range"
              min={0}
              max={179}
              value={hsv.h_max}
              onChange={(e) => setHsv((p) => ({ ...p, h_max: Number(e.target.value) }))}
              className="w-full accent-sky-400"
            />
          </label>

          <label className="block">
            <div className="flex justify-between mb-1 text-slate-300">
              <span>Saturation Min</span>
              <span className="font-mono text-sky-300">{hsv.s_min}</span>
            </div>
            <input
              type="range"
              min={0}
              max={255}
              value={hsv.s_min}
              onChange={(e) => setHsv((p) => ({ ...p, s_min: Number(e.target.value) }))}
              className="w-full accent-sky-400"
            />
          </label>
        </div>

        {activeBatch && (
          <button
            onClick={handleResegment}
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
            Chưa có đợt nào. Trải 20–30 mảnh lên nền xanh dương/lá rồi bấm nút chụp ở trên.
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
                    setHsv(b.hsv_params)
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

      {/* Selected Batch Annotated Image */}
      {activeBatch && (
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
          <img
            src={activeBatch.annotated_url}
            alt={`Ảnh đánh số đợt ${activeBatch.id}`}
            className="w-full h-auto block bg-slate-950"
          />
        </div>
      )}
    </div>
  )
}
