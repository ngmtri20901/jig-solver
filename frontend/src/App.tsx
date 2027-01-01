import { useCallback, useEffect, useState } from 'react'
import { Camera, Frame, Grid3X3, LayoutGrid, LogOut, Search } from 'lucide-react'
import { fetchAuthMe, fetchState, logout } from './api'
import { AssemblerTab } from './components/AssemblerTab'
import { BoardTab } from './components/BoardTab'
import { InspectorTab } from './components/InspectorTab'
import { LoginScreen } from './components/LoginScreen'
import { ScanTab } from './components/ScanTab'
import { SearchTab } from './components/SearchTab'
import { TrayLocatorModal } from './components/TrayLocatorModal'
import type {
  AuthStatus,
  BatchRecord,
  BoardContextState,
  ClusterRecord,
  LockedCell,
  PieceRecord,
  SolveResponse,
} from './types'

type TabId = 'scan' | 'inspector' | 'board' | 'assembler' | 'search'

const DEFAULT_BOARD_CONTEXT: BoardContextState = {
  reference_url: null,
  reference_corners: [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ],
  progress_url: null,
  progress_warped_url: null,
  progress_mask_url: null,
  progress_corners: [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ],
  grid_rows: 25,
  grid_cols: 40,
  outer_borders: { top: true, right: true, bottom: true, left: true },
  table_bg_samples: [],
  bg_delta_e: 16,
  cell_states: [],
  frontier_edges: [],
  cell_priors: [],
  hole_count: 0,
  occupied_count: 0,
}

export default function App() {
  const [auth, setAuth] = useState<AuthStatus | null>(null)
  const [tab, setTab] = useState<TabId>('scan')
  const [batches, setBatches] = useState<BatchRecord[]>([])
  const [pieces, setPieces] = useState<PieceRecord[]>([])
  const [clusters, setClusters] = useState<ClusterRecord[]>([])
  const [lockedGrid, setLockedGrid] = useState<Record<string, LockedCell>>({})
  const [solveResult, setSolveResult] = useState<SolveResponse | null>(null)
  const [boardContext, setBoardContext] = useState<BoardContextState>(DEFAULT_BOARD_CONTEXT)
  const [locatePiece, setLocatePiece] = useState<PieceRecord | null>(null)
  const [loadErr, setLoadErr] = useState<string | null>(null)

  const refreshState = useCallback(async () => {
    try {
      const st = await fetchState()
      setBatches(st.batches)
      setPieces(st.pieces)
      setClusters(st.clusters ?? [])
      setLockedGrid(st.locked_grid)
      setBoardContext(
        st.board_context ?? {
          ...DEFAULT_BOARD_CONTEXT,
          reference_url: st.reference_board_url ?? null,
        }
      )
      if (st.last_solve) setSolveResult(st.last_solve)
      setLoadErr(null)
    } catch (ex) {
      setLoadErr(ex instanceof Error ? ex.message : 'Không kết nối được Backend')
    }
  }, [])

  useEffect(() => {
    let active = true
    ;(async () => {
      try {
        const status = await fetchAuthMe()
        if (!active) return
        setAuth(status)
        if (!status.auth_enabled || status.authenticated) {
          await refreshState()
        }
      } catch (ex) {
        if (!active) return
        setAuth({ auth_enabled: false, authenticated: true, username: null })
        setLoadErr(ex instanceof Error ? ex.message : 'Không kết nối được Backend')
      }
    })()
    return () => {
      active = false
    }
  }, [refreshState])

  async function handleLogout() {
    try {
      await logout()
    } finally {
      setAuth((prev) => (prev ? { ...prev, authenticated: false, username: null } : prev))
    }
  }

  if (auth === null) {
    return (
      <div className="h-full w-full flex items-center justify-center bg-slate-950 text-slate-400 text-sm">
        Đang tải SkySolver...
      </div>
    )
  }

  if (auth.auth_enabled && !auth.authenticated) {
    return (
      <LoginScreen
        onSuccess={(username) => {
          setAuth({ auth_enabled: true, authenticated: true, username })
          void refreshState()
        }}
      />
    )
  }

  const locateBatch = locatePiece
    ? batches.find((b) => b.id === locatePiece.batch_id) ?? null
    : null

  return (
    <div className="h-full w-full flex flex-col bg-slate-950 text-slate-100 overflow-hidden">
      {/* Compact Header */}
      <header className="px-4 py-2.5 bg-slate-900 border-b border-slate-800 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <img src="/icon.svg" alt="SkySolver" className="w-6 h-6 rounded" />
          <h1 className="text-base font-bold tracking-tight text-white">SkySolver</h1>
        </div>
        <div className="flex items-center gap-2.5">
          <div className="text-xs text-slate-400 font-mono">
            {batches.length} đợt · {pieces.length} mảnh
          </div>
          {auth.auth_enabled && (
            <button
              onClick={handleLogout}
              className="p-1.5 rounded-lg bg-slate-800 text-slate-300 active:bg-slate-700"
              aria-label="Đăng xuất"
              title="Đăng xuất"
            >
              <LogOut className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </header>

      {loadErr && (
        <div className="px-3 py-1.5 bg-rose-950 text-rose-200 text-xs text-center border-b border-rose-800">
          {loadErr}
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 overflow-hidden relative">
        {tab === 'scan' && <ScanTab batches={batches} onStateChanged={refreshState} />}
        {tab === 'inspector' && (
          <InspectorTab
            pieces={pieces}
            batches={batches}
            clusters={clusters}
            lockedGrid={lockedGrid}
            onStateChanged={refreshState}
            onLocatePiece={(p) => setLocatePiece(p)}
          />
        )}
        {tab === 'board' && (
          <BoardTab boardContext={boardContext} onStateChanged={refreshState} />
        )}
        {tab === 'assembler' && (
          <AssemblerTab
            pieces={pieces}
            lockedGrid={lockedGrid}
            solveResult={solveResult}
            boardContext={boardContext}
            onStateChanged={refreshState}
            onSolveUpdated={(res) => setSolveResult(res)}
            onLocatePiece={(p) => setLocatePiece(p)}
          />
        )}
        {tab === 'search' && (
          <SearchTab
            pieces={pieces}
            onLocatePiece={(p) => setLocatePiece(p)}
          />
        )}
      </main>

      {/* Bottom Navigation (5 Tabs for 1-hand Android use) */}
      <nav className="fixed bottom-0 inset-x-0 z-30 bg-slate-900/95 backdrop-blur border-t border-slate-800 pb-safe">
        <div className="grid grid-cols-5 h-16 max-w-lg mx-auto">
          <NavButton
            active={tab === 'scan'}
            label="Quét Khay"
            icon={<Camera className="w-5 h-5" />}
            onClick={() => setTab('scan')}
          />
          <NavButton
            active={tab === 'inspector'}
            label="Kho Mảnh"
            icon={<LayoutGrid className="w-5 h-5" />}
            onClick={() => setTab('inspector')}
          />
          <NavButton
            active={tab === 'board'}
            label="Bàn Ghép"
            icon={<Frame className="w-5 h-5" />}
            onClick={() => setTab('board')}
          />
          <NavButton
            active={tab === 'assembler'}
            label="Bản Đồ"
            icon={<Grid3X3 className="w-5 h-5" />}
            onClick={() => setTab('assembler')}
          />
          <NavButton
            active={tab === 'search'}
            label="Tìm Tay"
            icon={<Search className="w-5 h-5" />}
            onClick={() => setTab('search')}
          />
        </div>
      </nav>

      {/* Tray Locator Modal */}
      {locatePiece && locateBatch && (
        <TrayLocatorModal
          piece={locatePiece}
          batch={locateBatch}
          onClose={() => setLocatePiece(null)}
        />
      )}
    </div>
  )
}

function NavButton({
  active,
  label,
  icon,
  onClick,
}: {
  active: boolean
  label: string
  icon: React.ReactNode
  onClick: () => void
}) {
  return (
    <button
      onClick={onClick}
      className={`flex flex-col items-center justify-center gap-0.5 text-[11px] font-medium transition ${
        active ? 'text-amber-400' : 'text-slate-400 active:text-slate-200'
      }`}
    >
      {icon}
      <span>{label}</span>
    </button>
  )
}
