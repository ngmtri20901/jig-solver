import { useRef } from 'react'
import { Camera, ImagePlus } from 'lucide-react'

interface Props {
  onSelectFile: (file: File) => void | Promise<void>
  disabled?: boolean
  variant?: 'primary' | 'secondary'
  cameraLabel?: string
  galleryLabel?: string
}

/**
 * Dual upload button pair for Android Chrome:
 * - Camera button uses `capture="environment"` to launch native camera immediately.
 * - Gallery button omits `capture` so Android opens the Gallery / File picker.
 */
export function ImageSourceButtons({
  onSelectFile,
  disabled = false,
  variant = 'secondary',
  cameraLabel = 'Chụp ảnh',
  galleryLabel = 'Thư viện',
}: Props) {
  const camRef = useRef<HTMLInputElement>(null)
  const galRef = useRef<HTMLInputElement>(null)

  function handleChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (file) {
      void onSelectFile(file)
    }
  }

  const isPrimary = variant === 'primary'

  return (
    <div className="grid grid-cols-2 gap-2">
      <input
        ref={camRef}
        type="file"
        accept="image/*"
        capture="environment"
        onChange={handleChange}
        className="hidden"
      />
      <input
        ref={galRef}
        type="file"
        accept="image/*"
        onChange={handleChange}
        className="hidden"
      />
      <button
        type="button"
        onClick={() => camRef.current?.click()}
        disabled={disabled}
        className={
          isPrimary
            ? 'py-3.5 px-3 rounded-2xl bg-amber-500 active:bg-amber-600 disabled:opacity-60 text-slate-950 font-bold text-sm flex items-center justify-center gap-2 shadow-lg shadow-amber-900/30'
            : 'py-2.5 px-3 rounded-xl bg-amber-500/90 active:bg-amber-600 disabled:opacity-60 text-slate-950 font-bold text-xs flex items-center justify-center gap-1.5'
        }
      >
        <Camera className={isPrimary ? 'w-5 h-5' : 'w-4 h-4'} />
        <span>{cameraLabel}</span>
      </button>
      <button
        type="button"
        onClick={() => galRef.current?.click()}
        disabled={disabled}
        className={
          isPrimary
            ? 'py-3.5 px-3 rounded-2xl bg-slate-800 border border-slate-600 active:bg-slate-700 disabled:opacity-60 text-slate-100 font-bold text-sm flex items-center justify-center gap-2'
            : 'py-2.5 px-3 rounded-xl bg-slate-800 border border-slate-700 active:bg-slate-700 disabled:opacity-60 text-slate-100 font-semibold text-xs flex items-center justify-center gap-1.5'
        }
      >
        <ImagePlus className={isPrimary ? 'w-5 h-5 text-sky-400' : 'w-4 h-4 text-sky-400'} />
        <span>{galleryLabel}</span>
      </button>
    </div>
  )
}
