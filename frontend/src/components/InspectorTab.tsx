import { useState } from 'react'
import { Crosshair, Layers, Lock, Plus, RotateCw, Trash2, X } from 'lucide-react'
import { createCluster, deleteCluster, deletePiece, patchPieceEdges } from '../api'
import type { BatchRecord, ClusterMember, ClusterRecord, LockedCell, PieceRecord } from '../types'
import { edgeLabel, edgeSymbol } from '../types'

interface Props {
  pieces: PieceRecord[]
  batches: BatchRecord[]
  clusters: ClusterRecord[]
  lockedGrid: Record<string, LockedCell>
  onStateChanged: () => Promise<void>
  onLocatePiece: (piece: PieceRecord) => void
}

const EDGE_NAMES = ['Trên', 'Phải', 'Dưới', 'Trái'] as const

function cycleEdgeType(curr: number): number {
  if (curr === 0) return 1
  if (curr === 1) return -1
  return 0
}

export function InspectorTab({
  pieces,
  batches,
  clusters,
  lockedGrid,
  onStateChanged,
  onLocatePiece,
}: Props) {
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [draftEdges, setDraftEdges] = useState<number[]>([0, 0, 0, 0])
  const [hideLocked, setHideLocked] = useState(false)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  // Manual Cluster Builder Modal state
  const [showBuilder, setShowBuilder] = useState(false)
  const [gridDim, setGridDim] = useState(3)
  const [builderCells, setBuilderCells] = useState<Record<string, { piece_id: number; rotation_deg: number }>>({})
  const [activeSlot, setActiveSlot] = useState<string>('0,0')
  const [clusterName, setClusterName] = useState('')

  const selected = pieces.find((p) => p.id === selectedId) ?? null
  const batchMap = new Map(batches.map((b) => [b.id, b]))
  const pieceMap = new Map(pieces.map((p) => [p.id, p]))
  const lockedIds = new Set(Object.values(lockedGrid).map((l) => l.piece_id))
  const visiblePieces = hideLocked ? pieces.filter((p) => !lockedIds.has(p.id)) : pieces
  const unclusteredPieces = pieces.filter((p) => p.cluster_id == null)
  const usedInBuilder = new Set(Object.values(builderCells).map((v) => v.piece_id))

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

  async function handleSaveCluster() {
    const members: ClusterMember[] = Object.entries(builderCells).map(([key, val]) => {
      const [dr, dc] = key.split(',').map(Number)
      return { dr, dc, piece_id: val.piece_id, rotation_deg: val.rotation_deg }
    })
    if (members.length < 2) {
      setErr('Chọn ít nhất 2 mảnh để tạo cụm.')
      return
    }
    setBusy(true)
    setErr(null)
    try {
      await createCluster({
        name: clusterName.trim() || undefined,
        members,
      })
      setShowBuilder(false)
      setBuilderCells({})
      setClusterName('')
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi tạo cụm')
    } finally {
      setBusy(false)
    }
  }

  async function handleDeleteCluster(cl: ClusterRecord) {
    const msg =
      cl.source === 'image_rect'
        ? `Xóa cụm "${cl.name}" và các siêu mảnh con?`
        : `Tách cụm "${cl.name}" (giữ lại các mảnh lẻ)?`
    if (!confirm(msg)) return
    setBusy(true)
    setErr(null)
    try {
      await deleteCluster(cl.id)
      await onStateChanged()
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Lỗi xóa cụm')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-col h-full overflow-y-auto px-3 pt-3 pb-24 space-y-2.5">
      {/* Clusters Bar */}
      <div className="p-2.5 rounded-2xl bg-slate-900 border border-slate-800 space-y-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-cyan-300">
            <Layers className="w-4 h-4" />
            Cụm ghép sẵn ({clusters.length})
          </div>
          <button
            onClick={() => {
              setBuilderCells({})
              setActiveSlot('0,0')
              setClusterName('')
              setErr(null)
              setShowBuilder(true)
            }}
            className="px-2.5 py-1 rounded-lg bg-cyan-700 active:bg-cyan-800 text-white text-[11px] font-semibold flex items-center gap-1"
          >
            <Plus className="w-3.5 h-3.5" />
            Tạo cụm
          </button>
        </div>
        {clusters.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {clusters.map((cl) => (
              <span
                key={cl.id}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-cyan-950/70 border border-cyan-700/80 text-cyan-100 text-[11px]"
              >
                <span className="font-bold text-cyan-300">C{cl.id}</span>
                <span>{cl.members.length} mảnh</span>
                <button
                  onClick={() => handleDeleteCluster(cl)}
                  className="text-rose-300 active:text-rose-200"
                  aria-label="Xóa cụm"
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      <div className="flex items-center justify-between px-1">
        <h2 className="text-sm font-semibold text-slate-200">
          Kho mảnh ({visiblePieces.length}/{pieces.length})
        </h2>
        <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
          <input
            type="checkbox"
            checked={hideLocked}
            onChange={(e) => setHideLocked(e.target.checked)}
            className="accent-emerald-400"
          />
          Ẩn đã chốt
        </label>
      </div>

      {visiblePieces.length === 0 ? (
        <div className="p-6 rounded-2xl bg-slate-900/60 border border-dashed border-slate-700 text-center text-sm text-slate-400">
          {pieces.length === 0
            ? 'Kho mảnh đang trống. Hãy qua tab Quét Khay để chụp ảnh.'
            : 'Tất cả mảnh đều đang được chốt.'}
        </div>
      ) : (
        <div className="grid grid-cols-3 gap-2">
          {visiblePieces.map((p) => {
            const ordered = [...p.edges].sort((a, b) => a.edge_index - b.edge_index)
            const isLocked = lockedIds.has(p.id)
            return (
              <button
                key={p.id}
                onClick={() => openPiece(p)}
                className={`p-2 rounded-xl bg-slate-900 border active:border-sky-400 flex flex-col items-center gap-1.5 ${
                  isLocked ? 'border-emerald-600/80' : 'border-slate-800'
                }`}
              >
                <div className="w-full flex items-center justify-between">
                  <span className="text-xs font-bold text-amber-300 flex items-center gap-1">
                    #{p.id}
                    {p.cluster_id != null && (
                      <span className="px-1 py-0.2 rounded bg-cyan-900/90 text-cyan-200 text-[9px] font-bold">
                        C{p.cluster_id}
                      </span>
                    )}
                    {isLocked && <Lock className="w-3 h-3 text-emerald-400" />}
                  </span>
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
      {/* Manual Cluster Builder Modal */}
      {showBuilder && (
        <div
          className="fixed inset-0 z-50 bg-black/80 flex items-end"
          onClick={() => setShowBuilder(false)}
        >
          <div
            className="w-full max-w-lg mx-auto bg-slate-900 border-t border-slate-700 rounded-t-3xl p-4 pb-6 space-y-3 max-h-[88vh] overflow-y-auto"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-white">Tạo cụm ghép sẵn tự do</h3>
                <p className="text-xs text-slate-400">
                  Xếp tương đối các mảnh đã ghép (chữ L, T, 1×2...) — chưa cần biết tọa độ trên tranh lớn
                </p>
              </div>
              <button
                onClick={() => setShowBuilder(false)}
                className="p-2 rounded-full bg-slate-800 text-slate-300"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {err && (
              <div className="text-xs px-3 py-2 rounded-lg bg-rose-950 border border-rose-700 text-rose-200">
                {err}
              </div>
            )}

            <div className="flex items-center gap-2">
              <input
                type="text"
                value={clusterName}
                onChange={(e) => setClusterName(e.target.value)}
                placeholder="Tên cụm (tùy chọn)"
                className="flex-1 px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-xs text-white"
              />
              <div className="flex gap-1">
                {[3, 4, 5].map((d) => (
                  <button
                    key={d}
                    onClick={() => setGridDim(d)}
                    className={`px-2 py-1.5 rounded-lg text-[11px] font-bold ${
                      gridDim === d ? 'bg-cyan-600 text-white' : 'bg-slate-800 text-slate-400'
                    }`}
                  >
                    {d}×{d}
                  </button>
                ))}
              </div>
            </div>

            <div
              className="grid gap-1.5 mx-auto"
              style={{
                gridTemplateColumns: `repeat(${gridDim}, minmax(0, 1fr))`,
                maxWidth: `${gridDim * 64}px`,
              }}
            >
              {Array.from({ length: gridDim * gridDim }).map((_, idx) => {
                const dr = Math.floor(idx / gridDim)
                const dc = idx % gridDim
                const key = `${dr},${dc}`
                const entry = builderCells[key]
                const p = entry ? pieceMap.get(entry.piece_id) : undefined
                const isActive = activeSlot === key
                return (
                  <button
                    key={key}
                    onClick={() => setActiveSlot(key)}
                    className={`relative aspect-square rounded-lg border-2 bg-slate-950 flex items-center justify-center p-0.5 ${
                      isActive
                        ? 'border-cyan-400'
                        : entry
                        ? 'border-emerald-600'
                        : 'border-slate-800'
                    }`}
                  >
                    {p && entry ? (
                      <>
                        <img
                          src={p.crop_url}
                          alt={`#${p.id}`}
                          className="max-w-full max-h-full object-contain"
                          style={{ transform: `rotate(${entry.rotation_deg}deg)` }}
                        />
                        <span className="absolute top-0.5 left-0.5 px-1 rounded bg-slate-950/90 text-[9px] font-bold text-amber-300">
                          #{p.id}
                        </span>
                      </>
                    ) : (
                      <span className="text-[10px] text-slate-600">+</span>
                    )}
                  </button>
                )
              })}
            </div>

            {/* Active slot editor */}
            <div className="p-2.5 rounded-xl bg-slate-950 border border-slate-800 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">
                  Ô đang chọn: <strong className="text-cyan-300">({activeSlot})</strong>
                </span>
                {builderCells[activeSlot] && (
                  <div className="flex gap-1.5">
                    <button
                      onClick={() =>
                        setBuilderCells((prev) => ({
                          ...prev,
                          [activeSlot]: {
                            ...prev[activeSlot],
                            rotation_deg: (prev[activeSlot].rotation_deg + 90) % 360,
                          },
                        }))
                      }
                      className="px-2 py-1 rounded-lg bg-slate-800 text-slate-200 text-[11px] flex items-center gap-1"
                    >
                      <RotateCw className="w-3 h-3" />
                      {builderCells[activeSlot].rotation_deg}°
                    </button>
                    <button
                      onClick={() =>
                        setBuilderCells((prev) => {
                          const next = { ...prev }
                          delete next[activeSlot]
                          return next
                        })
                      }
                      className="px-2 py-1 rounded-lg bg-rose-950 text-rose-200 text-[11px]"
                    >
                      Gỡ
                    </button>
                  </div>
                )}
              </div>
              <select
                value={builderCells[activeSlot]?.piece_id ?? ''}
                onChange={(e) => {
                  const val = e.target.value
                  if (!val) return
                  const pid = Number(val)
                  setBuilderCells((prev) => ({
                    ...prev,
                    [activeSlot]: { piece_id: pid, rotation_deg: prev[activeSlot]?.rotation_deg ?? 0 },
                  }))
                }}
                className="w-full px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-xs text-white"
              >
                <option value="">-- Chọn mảnh #ID chưa thuộc cụm --</option>
                {unclusteredPieces.map((p) => (
                  <option
                    key={p.id}
                    value={p.id}
                    disabled={usedInBuilder.has(p.id) && builderCells[activeSlot]?.piece_id !== p.id}
                  >
                    #{p.id} {usedInBuilder.has(p.id) ? '(đang dùng)' : ''}
                  </option>
                ))}
              </select>
            </div>

            <button
              onClick={handleSaveCluster}
              disabled={busy || Object.keys(builderCells).length < 2}
              className="w-full py-3 rounded-xl bg-emerald-600 active:bg-emerald-700 disabled:opacity-50 text-white font-bold text-sm"
            >
              Lưu cụm ({Object.keys(builderCells).length} mảnh)
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
