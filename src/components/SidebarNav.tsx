import {
  Activity,
  AlertTriangle,
  BookOpen,
  Brain,
  Camera,
  Compass,
  FileText,
  Hand,
  Layers,
  Menu,
  MessageSquare,
  PlayCircle,
  Settings,
  Smile,
  Sliders,
  UserCheck,
  Volume2,
  X,
} from 'lucide-react';
import type { NavModule } from '../types/signova';

interface SidebarNavProps {
  activeModule: NavModule;
  onSelectModule: (mod: NavModule) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export const MODULE_GROUPS: Array<{
  title: string;
  items: Array<{ id: NavModule; label: string; icon: typeof Camera }>;
}> = [
  {
    title: 'Real-Time Recognition',
    items: [
      { id: 'interpreter', label: 'Live Interpreter', icon: Camera },
      { id: 'practice', label: 'Gesture Practice Studio', icon: PlayCircle },
      { id: 'calibration', label: 'Personal Calibration', icon: Compass },
      { id: 'multimodal', label: 'Multimodal Fusion', icon: Layers },
      { id: 'hand_lab', label: 'Hand Gesture Lab', icon: Hand },
      { id: 'face_head_lab', label: 'Face & Head Lab', icon: Smile },
      { id: 'mouth_lab', label: 'Mouth Movement Lab', icon: Volume2 },
    ],
  },
  {
    title: 'Training & Custom Rules',
    items: [
      { id: 'train', label: 'Train Studio', icon: Brain },
      { id: 'custom_builder', label: 'Custom Gesture Builder', icon: Sliders },
    ],
  },
  {
    title: 'Communication & ISL',
    items: [
      { id: 'dictionary', label: 'ISL Dictionary', icon: BookOpen },
      { id: 'communication', label: 'Two-Way Comm', icon: MessageSquare },
      { id: 'emergency', label: 'Emergency Panel', icon: AlertTriangle },
      { id: 'transcript', label: 'Transcript & Phrasebook', icon: FileText },
    ],
  },
  {
    title: 'System & Profile',
    items: [
      { id: 'profile', label: 'Local Profile', icon: UserCheck },
      { id: 'settings', label: 'Settings & Accessibility', icon: Settings },
      { id: 'diagnostics', label: 'System Diagnostics', icon: Activity },
    ],
  },
];

export const ALL_MODULES_FLAT = MODULE_GROUPS.flatMap((g) => g.items);

export function SidebarNav({
  activeModule,
  onSelectModule,
  mobileOpen,
  onCloseMobile,
}: SidebarNavProps) {
  const renderList = () => (
    <div className="flex flex-col gap-5 py-4 px-3">
      {MODULE_GROUPS.map((group) => (
        <div key={group.title}>
          <div className="px-2.5 pb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            {group.title}
          </div>
          <nav aria-label={group.title} className="space-y-0.5">
            {group.items.map((item) => {
              const Icon = item.icon;
              const active = activeModule === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onSelectModule(item.id);
                    onCloseMobile();
                  }}
                  aria-current={active ? 'page' : undefined}
                  className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs font-medium whitespace-nowrap transition-colors focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-indigo-600 ${
                    active
                      ? 'bg-indigo-50 text-indigo-700 font-semibold dark:bg-indigo-950/60 dark:text-indigo-300'
                      : item.id === 'emergency'
                        ? 'text-rose-700 hover:bg-rose-50 dark:text-rose-300 dark:hover:bg-rose-950/30'
                        : 'text-slate-700 hover:bg-slate-100 hover:text-slate-950 dark:text-slate-300 dark:hover:bg-slate-800/70 dark:hover:text-white'
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      ))}
    </div>
  );

  return (
    <>
      {/* Desktop persistent left sidebar */}
      <aside className="hidden lg:block w-60 shrink-0 border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-950">
        <div className="sticky top-[57px] max-h-[calc(100vh-57px)] overflow-y-auto">
          {renderList()}
        </div>
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-950/50 backdrop-blur-xs"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 flex w-72 max-w-[85vw] flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-950">
            <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 dark:border-slate-800">
              <span className="font-display text-base font-bold text-slate-950 dark:text-white">
                Signova AI Modules
              </span>
              <button
                type="button"
                onClick={onCloseMobile}
                aria-label="Close navigation menu"
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto">{renderList()}</div>
          </aside>
        </div>
      )}
    </>
  );
}

export { Menu };
