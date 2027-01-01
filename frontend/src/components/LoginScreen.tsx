import { useState } from 'react'
import { Lock } from 'lucide-react'
import { login } from '../api'

interface Props {
  onSuccess: (username: string) => void
}

export function LoginScreen({ onSuccess }: Props) {
  const [username, setUsername] = useState('admin')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setErr(null)
    try {
      const res = await login(username.trim(), password)
      onSuccess(res.username)
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : 'Đăng nhập thất bại')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="min-h-full w-full flex items-center justify-center bg-slate-950 px-4 py-8">
      <form
        onSubmit={handleSubmit}
        className="w-full max-w-sm p-6 rounded-3xl bg-slate-900 border border-slate-800 shadow-2xl space-y-4"
      >
        <div className="flex flex-col items-center text-center gap-2">
          <img src="/icon.svg" alt="SkySolver" className="w-12 h-12 rounded-xl" />
          <h1 className="text-xl font-bold text-white tracking-tight">SkySolver</h1>
          <p className="text-xs text-slate-400">
            Đăng nhập để tiếp tục lắp ghép (phiên lưu 7 ngày)
          </p>
        </div>

        {err && (
          <div className="px-3 py-2 rounded-xl bg-rose-950/80 border border-rose-700 text-rose-200 text-xs text-center">
            {err}
          </div>
        )}

        <div className="space-y-3">
          <label className="block">
            <span className="text-xs font-medium text-slate-300">Tài khoản</span>
            <input
              type="text"
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              required
              className="mt-1 w-full px-3.5 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white focus:outline-none focus:border-amber-400"
            />
          </label>

          <label className="block">
            <span className="text-xs font-medium text-slate-300">Mật khẩu</span>
            <input
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              autoFocus
              className="mt-1 w-full px-3.5 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-white focus:outline-none focus:border-amber-400"
            />
          </label>
        </div>

        <button
          type="submit"
          disabled={busy}
          className="w-full py-3 rounded-xl bg-amber-500 active:bg-amber-600 disabled:opacity-60 text-slate-950 font-bold text-sm flex items-center justify-center gap-2"
        >
          <Lock className="w-4 h-4" />
          {busy ? 'Đang kiểm tra...' : 'Đăng nhập (lưu 7 ngày)'}
        </button>
      </form>
    </div>
  )
}
