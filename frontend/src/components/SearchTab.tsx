import { useState } from 'react'
import { Crosshair, Search } from 'lucide-react'
import { searchPieces } from '../api'
import type { PieceRecord, SearchResultItem } from '../types'
import { edgeLabel, edgeSymbol } from '../types'

interface Props {
  pieces: PieceRecord[]
  onLocatePiece: (piece: PieceRecord) => void
}

const SKY_SWATCHES = [
  { label: 'Cam', hex: '#e88b45' },
  { label: 'Vàng nhạt', hex: '#f4d58d' },
  { label: 'Trắng xám', hex: '#e5e7eb' },
  { label: 'Xanh nhạt', hex: '#bfdbfe' },
]

function cycleFilter(curr: number | null): number | null {
  if (curr === null) return 1 // ? -> +
  if (curr === 1) return -1 // + -> -
  if (curr === -1) return 0 // - -> |
  return null // | -> ?
}

export function SearchTab({ pieces, onLocatePiece }: Props) {
  const [top, setTop] = useState<number | null>(null)
  const [right, setRight] = useState<number | null>(null)
  const [bottom, setBottom] = useState<number | null>(null)
  const [left, setLeft] = useState<number | null>(null)
  const [useColor, setUseColor] = useState(false)
  const [targetHex, setTargetHex] = useState('#f4d58d')
  const [excludeLocked, setExcludeLocked] = useState(false)
  const [results, setResults] = useState<SearchResultItem[] | null>(null)
  const [busy, setBusy] = useState(false)

  const pieceMap = new Map(pieces.map((p) => [p.id, p]))

  async function handleSearch() {
    setBusy(true)
    try {
      const res = await searchPieces({
        top,
        right,
        bottom,
        left,
        target_hex: useColor ? targetHex : null,
        exclude_locked: excludeLocked,
      })
      setResults(res)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-col h-full overflow-y-auto px-3 pt-3 pb-24 space-y-3">
      <div className="p-4 rounded-2xl bg-slate-900 border border-slate-800 space-y-3">
        <div className="text-xs text-slate-400 text-center">
          Chạm 4 cạnh để xoay vòng: <strong className="text-slate-200">? → + → - → |</strong>
        </div>

        {/* Cross-shaped 4-edge selector */}
        <div className="grid grid-cols-3 grid-rows-3 gap-2 max-w-[260px] mx-auto items-center justify-items-center">
          <div />
          <button
            onClick={() => setTop(cycleFilter)}
            className="w-20 h-14 rounded-xl bg-slate-800 border border-slate-600 flex flex-col items-center justify-center active:bg-slate-700"
          >
            <span className="text-lg font-mono font-bold text-amber-300 leading-none">
              {edgeSymbol(top)}
            </span>
            <span className="text-[10px] text-slate-400 mt-0.5">{edgeLabel(top)}</span>
          </button>
          <div />

          <button
            onClick={() => setLeft(cycleFilter)}
            className="w-20 h-14 rounded-xl bg-slate-800 border border-slate-600 flex flex-col items-center justify-center active:bg-slate-700"
          >
            <span className="text-lg font-mono font-bold text-amber-300 leading-none">
              {edgeSymbol(left)}
            </span>
            <span className="text-[10px] text-slate-400 mt-0.5">{edgeLabel(left)}</span>
          </button>

          <div className="w-16 h-16 rounded-xl bg-slate-950 border border-slate-700 flex items-center justify-center text-[11px] text-slate-500">
            Mảnh
          </div>

          <button
            onClick={() => setRight(cycleFilter)}
            className="w-20 h-14 rounded-xl bg-slate-800 border border-slate-600 flex flex-col items-center justify-center active:bg-slate-700"
          >
            <span className="text-lg font-mono font-bold text-amber-300 leading-none">
              {edgeSymbol(right)}
            </span>
            <span className="text-[10px] text-slate-400 mt-0.5">{edgeLabel(right)}</span>
          </button>

          <div />
          <button
            onClick={() => setBottom(cycleFilter)}
            className="w-20 h-14 rounded-xl bg-slate-800 border border-slate-600 flex flex-col items-center justify-center active:bg-slate-700"
          >
            <span className="text-lg font-mono font-bold text-amber-300 leading-none">
              {edgeSymbol(bottom)}
            </span>
            <span className="text-[10px] text-slate-400 mt-0.5">{edgeLabel(bottom)}</span>
          </button>
          <div />
        </div>

        {/* Color sorting */}
        <div className="space-y-2 pt-1 border-t border-slate-800">
          <div className="flex items-center justify-between text-xs">
            <label className="flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={useColor}
                onChange={(e) => setUseColor(e.target.checked)}
                className="accent-amber-400"
              />
              Sắp xếp theo độ gần màu
            </label>
            <label className="flex items-center gap-1.5 text-slate-400">
              <input
                type="checkbox"
                checked={excludeLocked}
                onChange={(e) => setExcludeLocked(e.target.checked)}
                className="accent-emerald-400"
              />
              Ẩn đã chốt
            </label>
          </div>

          {useColor && (
            <div className="flex items-center gap-2 flex-wrap">
              <input
                type="color"
                value={targetHex}
                onChange={(e) => setTargetHex(e.target.value)}
                className="w-9 h-8 rounded bg-transparent border border-slate-600"
              />
              {SKY_SWATCHES.map((sw) => (
                <button
                  key={sw.hex}
                  onClick={() => setTargetHex(sw.hex)}
                  className={`px-2 py-1 rounded-lg border text-[11px] flex items-center gap-1 ${
                    targetHex.toLowerCase() === sw.hex
                      ? 'border-amber-400 bg-slate-800 text-white'
                      : 'border-slate-700 bg-slate-950 text-slate-300'
                  }`}
                >
                  <span
                    className="w-3 h-3 rounded-full border border-slate-500"
                    style={{ backgroundColor: sw.hex }}
                  />
                  {sw.label}
                </button>
              ))}
            </div>
          )}
        </div>

        <button
          onClick={handleSearch}
          disabled={busy}
          className="w-full py-3 rounded-xl bg-sky-600 active:bg-sky-700 disabled:opacity-60 text-white font-bold text-sm flex items-center justify-center gap-2"
        >
          <Search className="w-4 h-4" />
          {busy ? 'Đang tìm...' : 'Tìm mảnh phù hợp'}
        </button>
      </div>

      {/* Results */}
      {results !== null && (
        <div className="space-y-2">
          <div className="text-xs font-semibold text-slate-400 px-1">
            Tìm thấy {results.length} mảnh khớp
          </div>
          {results.length === 0 ? (
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 text-center text-xs text-slate-500">
              Không có mảnh nào khớp với bộ lọc 4 cạnh này.
            </div>
          ) : (
            <div className="space-y-2">
              {results.map((r) => {
                const p = pieceMap.get(r.piece_id)
                if (!p) return null
                return (
                  <div
                    key={`${r.piece_id}-${r.rotation_deg}`}
                    className="p-2.5 rounded-xl bg-slate-900 border border-slate-800 flex items-center gap-3"
                  >
                    <div className="w-14 h-14 rounded-lg bg-slate-950 flex items-center justify-center p-1 shrink-0">
                      <img
                        src={p.crop_url}
                        alt={`#${p.id}`}
                        className="max-w-full max-h-full object-contain"
                        style={{ transform: `rotate(${r.rotation_deg}deg)` }}
                      />
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-bold text-amber-300 text-sm">#{p.id}</span>
                        <span className="text-xs text-slate-400">Xoay {r.rotation_deg}°</span>
                        <span
                          className="w-3 h-3 rounded-full border border-slate-600"
                          style={{ backgroundColor: p.mean_hex }}
                        />
                      </div>
                      <div className="text-xs font-mono text-slate-300 mt-0.5">
                        [{r.edge_types.map((t) => edgeSymbol(t)).join(' ')}]
                        {r.color_distance !== null && (
                          <span className="ml-2 text-sky-300">
                            ΔE: {r.color_distance.toFixed(1)}
                          </span>
                        )}
                      </div>
                    </div>
                    <button
                      onClick={() => onLocatePiece(p)}
                      className="p-2.5 rounded-xl bg-slate-800 text-sky-300 active:bg-slate-700"
                      aria-label="Chỉ trên khay"
                    >
                      <Crosshair className="w-4 h-4" />
                    </button>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
