import { X } from 'lucide-react'
import type { BatchRecord, PieceRecord } from '../types'

interface Props {
  piece: PieceRecord
  batch: BatchRecord
  onClose: () => void
}

export function TrayLocatorModal({ piece, batch, onClose }: Props) {
  return (
    <div
      className="fixed inset-0 z-50 bg-black/90 flex flex-col"
      role="dialog"
      aria-modal="true"
    >
      <div className="flex items-center justify-between px-4 py-3 bg-slate-900 border-b border-slate-800">
        <div>
          <h3 className="text-base font-semibold text-white">
            Vị trí mảnh #{piece.id} trên khay
          </h3>
          <p className="text-xs text-slate-400">
            Đợt #{batch.id} — vòng tròn đỏ đang nhấp nháy
          </p>
        </div>
        <button
          onClick={onClose}
          className="p-2 rounded-full bg-slate-800 text-slate-200 active:bg-slate-700"
          aria-label="Đóng"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      <div className="flex-1 overflow-auto flex items-center justify-center p-2">
        <div className="relative inline-block max-w-full max-h-full">
          <img
            src={batch.orig_url}
            alt={`Đợt ${batch.id}`}
            className="block max-w-full max-h-[82vh] rounded-lg object-contain"
          />
          <div
            className="absolute -translate-x-1/2 -translate-y-1/2 pointer-events-none"
            style={{
              left: `${piece.center_x_ratio * 100}%`,
              top: `${piece.center_y_ratio * 100}%`,
            }}
          >
            <span className="absolute -inset-4 rounded-full bg-red-500/40 animate-ping" />
            <span className="relative flex items-center justify-center w-11 h-11 rounded-full border-4 border-red-500 bg-red-500/20 shadow-lg shadow-red-900/60">
              <span className="px-1.5 py-0.5 rounded bg-red-600 text-white text-[11px] font-bold leading-none">
                #{piece.id}
              </span>
            </span>
          </div>
        </div>
      </div>
    </div>
  )
}
