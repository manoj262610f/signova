import { Camera, CameraOff, Menu, Volume2 } from 'lucide-react';
import type { NavModule } from '../types/signova';
import { ALL_MODULES_FLAT } from './SidebarNav';

interface TopNavProps {
  activeModule: NavModule;
  onSelectModule: (mod: NavModule) => void;
  cameraActive: boolean;
  onToggleCamera: () => void;
  audioUnlocked: boolean;
  onEnableAudio: () => void;
  onOpenMobileMenu: () => void;
}

export function TopNav({
  activeModule,
  onSelectModule,
  cameraActive,
  onToggleCamera,
  audioUnlocked,
  onEnableAudio,
  onOpenMobileMenu,
}: TopNavProps) {
  const currentTitle =
    ALL_MODULES_FLAT.find((m) => m.id === activeModule)?.label ?? 'Live Interpreter';

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-sm dark:border-slate-800 dark:bg-slate-950/95">
      <div className="flex items-center justify-between gap-4 px-4 py-2.5 sm:px-6">
        {/* Zone 1: Wordmark + mobile drawer trigger */}
        <div className="flex items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={onOpenMobileMenu}
            aria-label="Open module navigation"
            className="inline-flex lg:hidden items-center justify-center rounded-lg border border-slate-200 p-1.5 text-slate-700 hover:bg-slate-100 dark:border-slate-800 dark:text-slate-200 dark:hover:bg-slate-900"
          >
            <Menu className="h-4 w-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => onSelectModule('interpreter')}
            className="font-display text-lg font-bold tracking-tight text-slate-950 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-600 dark:text-white"
          >
            Signova AI
          </button>
        </div>

        {/* Zone 2: Clean context links / active module breadcrumb */}
        <div className="hidden sm:flex items-center gap-4 text-xs text-slate-600 dark:text-slate-400">
          <span className="font-medium text-slate-900 dark:text-slate-200 whitespace-nowrap">
            {currentTitle}
          </span>
          <span aria-hidden="true">·</span>
          <span className="whitespace-nowrap">100% On-Device</span>
          {!audioUnlocked && (
            <>
              <span aria-hidden="true">·</span>
              <button
                type="button"
                onClick={onEnableAudio}
                className="inline-flex items-center gap-1 font-semibold text-amber-700 hover:underline whitespace-nowrap dark:text-amber-400"
              >
                <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Enable Audio</span>
              </button>
            </>
          )}
        </div>

        {/* Zone 3: 1 primary action (Start/Stop Camera) */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onToggleCamera}
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs sm:text-sm font-medium whitespace-nowrap shrink-0 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-600 ${
              cameraActive
                ? 'border border-slate-300 bg-slate-100 text-slate-900 hover:bg-slate-200 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:bg-slate-700'
                : 'bg-indigo-600 text-white hover:bg-indigo-700 dark:bg-indigo-500 dark:hover:bg-indigo-600'
            }`}
          >
            {cameraActive ? (
              <>
                <CameraOff className="h-4 w-4" aria-hidden="true" />
                <span>Stop Camera</span>
              </>
            ) : (
              <>
                <Camera className="h-4 w-4" aria-hidden="true" />
                <span>Start Camera</span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
