import { useState } from 'react'
import { Crosshair, Trash2, X } from 'lucide-react'
import { deletePiece, patchPieceEdges } from '../api'
import type { BatchRecord, PieceRecord } from '../types'
import { edgeLabel, edgeSymbol } from '../types'

interface Props {
  pieces: PieceRecord[]
  batches: BatchRecord[]
  onStateChanged: () => Promise<void>
  onLocatePiece: (piece: PieceRecord) => void
}

const EDGE_NAMES = ['Trên', 'Phải', 'Dưới', 'Trái'] as const

function cycleEdgeType(curr: number): number {
  if (curr === 0) return 1
  if (curr === 1) return -1
  return 0
}

export function InspectorTab({ pieces, batches, onStateChanged, onLocatePiece }: Props) {
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [draftEdges, setDraftEdges] = useState<number[]>([0, 0, 0, 0])
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const selected = pieces.find((p) => p.id === selectedId) ?? null
  const batchMap = new Map(batches.map((b) => [b.id, b]))

  function openPiece(p: PieceRecord) {
    setSelectedId(p.id)
    const ordered = [...p.edges]
      .sort((a, b) => a.edge_index - b.edge_index)
      .map((e) => e.edge_type)
    setDraftEdges(ordered)
    setErr(null)
  }

  async function handleSaveEdges() {
    if (!selected) return
    setBusy(true)
    setErr(null)
    try {
      await patchPieceEdges(selected.id, draftEdges)
      await onStateChanged()
      setSelectedId(null)
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi lưu cạnh')
    } finally {
      setBusy(false)
    }
  }

  async function handleDeletePiece() {
    if (!selected) return
    if (!confirm(`Xóa mảnh nhiễu #${selected.id}?`)) return
    setBusy(true)
    setErr(null)
    try {
      await deletePiece(selected.id)
      await onStateChanged()
      setSelectedId(null)
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi xóa mảnh')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-col h-full overflow-y-auto px-3 pt-3 pb-24">
      <div className="flex items-center justify-between mb-2.5 px-1">
        <h2 className="text-sm font-semibold text-slate-200">
          Kho mảnh ({pieces.length} mảnh)
        </h2>
        <span className="text-[11px] text-slate-400">
          | Thẳng · + Lồi · - Lõm
        </span>
      </div>

      {pieces.length === 0 ? (
        <div className="p-6 rounded-2xl bg-slate-900/60 border border-dashed border-slate-700 text-center text-sm text-slate-400">
          Kho mảnh đang trống. Hãy qua tab Quét Khay để chụp ảnh.
        </div>
      ) : (
        <div className="grid grid-cols-3 gap-2">
          {pieces.map((p) => {
            const ordered = [...p.edges].sort((a, b) => a.edge_index - b.edge_index)
            return (
              <button
                key={p.id}
                onClick={() => openPiece(p)}
                className="p-2 rounded-xl bg-slate-900 border border-slate-800 active:border-sky-400 flex flex-col items-center gap-1.5"
              >
                <div className="w-full flex items-center justify-between">
                  <span className="text-xs font-bold text-amber-300">#{p.id}</span>
                  <span
                    className="w-3 h-3 rounded-full border border-slate-600"
                    style={{ backgroundColor: p.mean_hex }}
                  />
                </div>
                <div className="w-full aspect-square flex items-center justify-center bg-slate-950/80 rounded-lg overflow-hidden p-1">
                  <img
                    src={p.crop_url}
                    alt={`#${p.id}`}
                    className="max-w-full max-h-full object-contain"
                  />
                </div>
                <div className="w-full grid grid-cols-4 gap-0.5 text-[10px] font-mono">
                  {ordered.map((e) => (
                    <span
                      key={e.edge_index}
                      className={`text-center rounded py-0.5 font-bold ${
                        e.edge_type === 0
                          ? 'bg-sky-900/70 text-sky-200'
                          : e.edge_type === 1
                          ? 'bg-emerald-900/70 text-emerald-200'
                          : 'bg-violet-900/70 text-violet-200'
                      }`}
                      title={`${EDGE_NAMES[e.edge_index]}: ${edgeLabel(e.edge_type)}`}
                    >
                      {edgeSymbol(e.edge_type)}
                    </span>
                  ))}
                </div>
              </button>
            )
          })}
        </div>
      )}

      {/* Piece Edit Bottom Sheet */}
      {selected && (
        <div
          className="fixed inset-0 z-40 bg-black/70 flex items-end"
          onClick={() => setSelectedId(null)}
        >
          <div
            className="w-full max-w-lg mx-auto bg-slate-900 border-t border-slate-700 rounded-t-3xl p-4 pb-6 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-white">
                  Mảnh #{selected.id}{' '}
                  <span className="text-xs font-normal text-slate-400">
                    (Đợt #{selected.batch_id})
                  </span>
                </h3>
                <p className="text-xs text-slate-400">
                  Chạm nút cạnh để xoay vòng: Thẳng (|) → Lồi (+) → Lõm (-)
                </p>
              </div>
              <button
                onClick={() => setSelectedId(null)}
                className="p-2 rounded-full bg-slate-800 text-slate-300"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {err && (
              <div className="text-xs px-3 py-2 rounded-lg bg-rose-950 border border-rose-700 text-rose-200">
                {err}
              </div>
            )}

            <div className="grid grid-cols-3 grid-rows-3 gap-2 items-center justify-items-center py-1">
              <div />
              <button
                onClick={() =>
                  setDraftEdges((prev) => [cycleEdgeType(prev[0]), prev[1], prev[2], prev[3]])
                }
                className="w-full py-2 rounded-xl bg-slate-800 border border-slate-600 text-xs font-bold text-sky-200 active:bg-slate-700"
              >
                Trên: {edgeSymbol(draftEdges[0])} {edgeLabel(draftEdges[0])}
              </button>
              <div />

              <button
                onClick={() =>
                  setDraftEdges((prev) => [prev[0], prev[1], prev[2], cycleEdgeType(prev[3])])
                }
                className="w-full py-2 rounded-xl bg-slate-800 border border-slate-600 text-xs font-bold text-sky-200 active:bg-slate-700"
              >
                Trái: {edgeSymbol(draftEdges[3])}
                <div className="text-[10px] font-normal">{edgeLabel(draftEdges[3])}</div>
              </button>

              <div className="w-24 h-24 rounded-xl bg-slate-950 border border-slate-800 flex items-center justify-center p-1">
                <img
                  src={selected.crop_url}
                  alt={`#${selected.id}`}
                  className="max-w-full max-h-full object-contain"
                />
              </div>

              <button
                onClick={() =>
                  setDraftEdges((prev) => [prev[0], cycleEdgeType(prev[1]), prev[2], prev[3]])
                }
                className="w-full py-2 rounded-xl bg-slate-800 border border-slate-600 text-xs font-bold text-sky-200 active:bg-slate-700"
              >
                Phải: {edgeSymbol(draftEdges[1])}
                <div className="text-[10px] font-normal">{edgeLabel(draftEdges[1])}</div>
              </button>

              <div />
              <button
                onClick={() =>
                  setDraftEdges((prev) => [prev[0], prev[1], cycleEdgeType(prev[2]), prev[3]])
                }
                className="w-full py-2 rounded-xl bg-slate-800 border border-slate-600 text-xs font-bold text-sky-200 active:bg-slate-700"
              >
                Dưới: {edgeSymbol(draftEdges[2])} {edgeLabel(draftEdges[2])}
              </button>
              <div />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={handleSaveEdges}
                disabled={busy}
                className="py-3 rounded-xl bg-emerald-600 active:bg-emerald-700 disabled:opacity-50 text-white font-semibold text-sm"
              >
                Lưu thay đổi
              </button>
              {batchMap.has(selected.batch_id) && (
                <button
                  onClick={() => {
                    onLocatePiece(selected)
                    setSelectedId(null)
                  }}
                  className="py-3 rounded-xl bg-sky-700 active:bg-sky-800 text-white font-semibold text-sm flex items-center justify-center gap-1.5"
                >
                  <Crosshair className="w-4 h-4" />
                  Chỉ trên khay
                </button>
              )}
            </div>

            <button
              onClick={handleDeletePiece}
              disabled={busy}
              className="w-full py-2.5 rounded-xl bg-rose-950/80 border border-rose-700 text-rose-200 font-semibold text-sm flex items-center justify-center gap-1.5 active:bg-rose-900"
            >
              <Trash2 className="w-4 h-4" />
              Xóa mảnh nhiễu
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
