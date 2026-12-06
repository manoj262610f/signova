import { Activity, Moon, RotateCcw, Sun, Volume2 } from 'lucide-react';
import { speakText, type VoiceOption } from '../services/speechService';
import type {
  AppSettings,
  ChannelSwitches,
  NavModule,
  TrainedModelMeta,
} from '../types/signova';

interface SettingsPanelProps {
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
  onResetDefaults: () => void;
  voices: VoiceOption[];
  sampleCount: number;
  modelMeta: TrainedModelMeta | null;
  transcriptCount: number;
  onWipeAllLocalData: () => Promise<void>;
  onNavigate: (mod: NavModule) => void;
}

const CHANNEL_ROWS: Array<{ key: keyof ChannelSwitches; label: string; desc: string }> = [
  { key: 'hand', label: 'Single-Hand Signs', desc: '1-hand static postures & dynamic HELLO wave' },
  { key: 'twoHand', label: 'Two-Hand Signs', desc: 'NAMASTE palms together & HELP fist-on-palm' },
  { key: 'face', label: 'Facial Expressions', desc: 'Deliberate smile, eyebrow raise, eyes closed' },
  { key: 'head', label: 'Head Movements', desc: 'Downward YES / upward NO tilts with neutral reset' },
  { key: 'mouth', label: 'Mouth Movement Shortcuts', desc: 'Deliberate sustained mouth opening shortcuts' },
  { key: 'pose', label: 'Upper-Body Pose', desc: 'Shoulder slope, arm raises, chest/face proximity' },
  { key: 'fusion', label: 'Multimodal Fusion Engine', desc: 'Cross-channel combination & conflict safety' },
];

export function SettingsPanel({
  settings,
  onUpdateSettings,
  onResetDefaults,
  voices,
  sampleCount,
  modelMeta,
  transcriptCount,
  onWipeAllLocalData,
  onNavigate,
}: SettingsPanelProps) {
  const toggleChannel = (key: keyof ChannelSwitches) => {
    onUpdateSettings({
      channels: {
        ...settings.channels,
        [key]: !settings.channels[key],
      },
    });
  };

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-3 border-b border-slate-200 pb-5 dark:border-slate-800 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            Settings &amp; Accessibility
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Configure multimodal channels, contrast, text sizing, confirmation modes, speech controls, and local browser privacy.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onNavigate('diagnostics')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3.5 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 dark:border-indigo-800 dark:bg-indigo-950/40 dark:text-indigo-300"
          >
            <Activity className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Open System Diagnostics</span>
          </button>
          <button
            type="button"
            onClick={onResetDefaults}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Reset Defaults</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Display & Accessibility */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Display &amp; Visual Accessibility
          </h2>

          <div className="mt-4 space-y-4 text-sm">
            <div className="flex items-center justify-between gap-4">
              <div>
                <div className="font-medium text-slate-900 dark:text-white">Color Theme</div>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  Daylight or dark studio surface theme.
                </div>
              </div>
              <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800">
                <button
                  type="button"
                  onClick={() => onUpdateSettings({ theme: 'light' })}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium ${
                    settings.theme === 'light'
                      ? 'bg-white text-slate-950 shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  <Sun className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Light</span>
                </button>
                <button
                  type="button"
                  onClick={() => onUpdateSettings({ theme: 'dark' })}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium ${
                    settings.theme === 'dark'
                      ? 'bg-slate-700 text-white shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  <Moon className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Dark</span>
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between gap-4 border-t border-slate-100 pt-4 dark:border-slate-800">
              <div>
                <div className="font-medium text-slate-900 dark:text-white">Interface Font Scale</div>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  Adjust global typography legibility.
                </div>
              </div>
              <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800">
                {(['normal', 'large', 'xl'] as const).map((sc) => (
                  <button
                    key={sc}
                    type="button"
                    onClick={() => onUpdateSettings({ fontSizeScale: sc })}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium uppercase ${
                      settings.fontSizeScale === sc
                        ? 'bg-white text-slate-950 shadow-xs dark:bg-slate-700 dark:text-white'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    {sc}
                  </button>
                ))}
              </div>
            </div>

            <label className="flex items-center justify-between gap-4 border-t border-slate-100 pt-4 dark:border-slate-800 cursor-pointer">
              <div>
                <div className="font-medium text-slate-900 dark:text-white">High Contrast Mode</div>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  Increases border and text contrast across cards.
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.highContrast}
                onChange={(e) => onUpdateSettings({ highContrast: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 text-indigo-600"
              />
            </label>

            <label className="flex items-center justify-between gap-4 border-t border-slate-100 pt-4 dark:border-slate-800 cursor-pointer">
              <div>
                <div className="font-medium text-slate-900 dark:text-white">Reduced Motion</div>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  Disables UI transitions and animations.
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.reducedMotion}
                onChange={(e) => onUpdateSettings({ reducedMotion: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 text-indigo-600"
              />
            </label>

            <label className="flex items-center justify-between gap-4 border-t border-slate-100 pt-4 dark:border-slate-800 cursor-pointer">
              <div>
                <div className="font-medium text-slate-900 dark:text-white">
                  Large Across-Table Caption Mode
                </div>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  Enlarges live translated sentence text box.
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.largeCaptionMode}
                onChange={(e) => onUpdateSettings({ largeCaptionMode: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 text-indigo-600"
              />
            </label>

            <div className="grid grid-cols-2 gap-3 border-t border-slate-100 pt-4 text-xs dark:border-slate-800">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={settings.showSkeleton}
                  onChange={(e) => onUpdateSettings({ showSkeleton: e.target.checked })}
                  className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                />
                <span>Hand Skeleton Overlay</span>
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={settings.showFaceOverlay}
                  onChange={(e) => onUpdateSettings({ showFaceOverlay: e.target.checked })}
                  className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                />
                <span>Face &amp; Lip Overlay</span>
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={settings.showPoseOverlay}
                  onChange={(e) => onUpdateSettings({ showPoseOverlay: e.target.checked })}
                  className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                />
                <span>Upper-Body Overlay</span>
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={settings.showLandmarkIndices}
                  onChange={(e) => onUpdateSettings({ showLandmarkIndices: e.target.checked })}
                  className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                />
                <span>Joint Indices (0–20)</span>
              </label>
            </div>
          </div>
        </div>

        {/* Multimodal Channels */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Multimodal Channel Switches
          </h2>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Enable or disable individual detection channels independently.
          </p>

          <div className="mt-4 divide-y divide-slate-100 text-sm dark:divide-slate-800">
            {CHANNEL_ROWS.map((row) => (
              <label
                key={row.key}
                className="flex items-center justify-between gap-4 py-2.5 cursor-pointer"
              >
                <div>
                  <div className="font-medium text-slate-900 dark:text-white">{row.label}</div>
                  <div className="text-xs text-slate-500 dark:text-slate-400">{row.desc}</div>
                </div>
                <input
                  type="checkbox"
                  checked={settings.channels[row.key]}
                  onChange={() => toggleChannel(row.key)}
                  className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                />
              </label>
            ))}
          </div>
        </div>

        {/* Recognition & Confirmation Controls */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Recognition Sensitivity &amp; Confirmation
          </h2>

          <div className="mt-4 space-y-4 text-sm">
            <div>
              <div className="flex items-center justify-between">
                <label className="font-medium text-slate-900 dark:text-white">
                  Head / Face / Mouth Sensitivity
                </label>
                <span className="font-mono text-xs text-indigo-600 dark:text-indigo-400 tabular-nums">
                  {settings.gestureSensitivity.toFixed(2)}×
                </span>
              </div>
              <input
                type="range"
                min="0.6"
                max="1.5"
                step="0.05"
                value={settings.gestureSensitivity}
                onChange={(e) => onUpdateSettings({ gestureSensitivity: Number(e.target.value) })}
                className="mt-1.5 w-full accent-indigo-600"
              />
            </div>

            <div className="border-t border-slate-100 pt-3 dark:border-slate-800">
              <div className="flex items-center justify-between">
                <label className="font-medium text-slate-900 dark:text-white">
                  Required Consecutive Stable Frames
                </label>
                <span className="font-mono text-xs text-indigo-600 dark:text-indigo-400 tabular-nums">
                  {settings.stabilityFramesRequired} frames
                </span>
              </div>
              <input
                type="range"
                min="3"
                max="18"
                step="1"
                value={settings.stabilityFramesRequired}
                onChange={(e) =>
                  onUpdateSettings({ stabilityFramesRequired: Number(e.target.value) })
                }
                className="mt-1.5 w-full accent-indigo-600"
              />
            </div>

            <div className="border-t border-slate-100 pt-3 dark:border-slate-800">
              <div className="flex items-center justify-between">
                <label className="font-medium text-slate-900 dark:text-white">
                  Post-Commit Cooldown
                </label>
                <span className="font-mono text-xs text-indigo-600 dark:text-indigo-400 tabular-nums">
                  {settings.cooldownMs} ms
                </span>
              </div>
              <input
                type="range"
                min="600"
                max="2500"
                step="100"
                value={settings.cooldownMs}
                onChange={(e) => onUpdateSettings({ cooldownMs: Number(e.target.value) })}
                className="mt-1.5 w-full accent-indigo-600"
              />
            </div>

            <div className="border-t border-slate-100 pt-3 dark:border-slate-800">
              <div className="flex items-center justify-between">
                <label className="font-medium text-slate-900 dark:text-white">
                  Confidence Threshold
                </label>
                <span className="font-mono text-xs text-indigo-600 dark:text-indigo-400 tabular-nums">
                  {Math.round(settings.confidenceThreshold * 100)}%
                </span>
              </div>
              <input
                type="range"
                min="0.55"
                max="0.95"
                step="0.02"
                value={settings.confidenceThreshold}
                onChange={(e) =>
                  onUpdateSettings({ confidenceThreshold: Number(e.target.value) })
                }
                className="mt-1.5 w-full accent-indigo-600"
              />
            </div>

            <div className="border-t border-slate-100 pt-3 dark:border-slate-800">
              <div className="flex items-center justify-between">
                <label className="font-medium text-slate-900 dark:text-white">
                  HELLO Wave Cycles Required
                </label>
                <span className="font-mono text-xs text-indigo-600 dark:text-indigo-400 tabular-nums">
                  {settings.waveCyclesRequired} cycles
                </span>
              </div>
              <input
                type="range"
                min="1"
                max="4"
                step="1"
                value={settings.waveCyclesRequired}
                onChange={(e) =>
                  onUpdateSettings({ waveCyclesRequired: Number(e.target.value) })
                }
                className="mt-1.5 w-full accent-indigo-600"
              />
            </div>

            <div className="flex items-center justify-between gap-4 border-t border-slate-100 pt-3 dark:border-slate-800">
              <div>
                <div className="font-medium text-slate-900 dark:text-white">
                  Preferred Mobile Camera
                </div>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  Front selfie camera is recommended for Android signing.
                </div>
              </div>
              <select
                value={settings.preferredFacingMode}
                onChange={(e) =>
                  onUpdateSettings({
                    preferredFacingMode: e.target.value as 'user' | 'environment',
                  })
                }
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              >
                <option value="user">Front (Selfie)</option>
                <option value="environment">Back (Rear)</option>
              </select>
            </div>

            <label className="flex items-center justify-between gap-4 border-t border-slate-100 pt-3 dark:border-slate-800 cursor-pointer">
              <div>
                <div className="font-medium text-slate-900 dark:text-white">
                  Manual Confirmation Mode
                </div>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  Requires explicit click before any candidate gesture is spoken.
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.manualConfirmationMode}
                onChange={(e) => onUpdateSettings({ manualConfirmationMode: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 text-indigo-600"
              />
            </label>

            <label className="flex items-center justify-between gap-4 border-t border-slate-100 pt-3 dark:border-slate-800 cursor-pointer">
              <div>
                <div className="font-medium text-slate-900 dark:text-white">
                  Confirmation Chime Feedback
                </div>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  Plays subtle local WebAudio tone when a gesture locks in.
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.soundFeedback}
                onChange={(e) => onUpdateSettings({ soundFeedback: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 text-indigo-600"
              />
            </label>
          </div>
        </div>

        {/* Speech Synthesis & Local Privacy */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Voice Output &amp; Local Browser Privacy
          </h2>

          <div className="mt-4 space-y-4 text-sm">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Preferred Language
                </label>
                <select
                  value={settings.speechLanguage}
                  onChange={(e) => onUpdateSettings({ speechLanguage: e.target.value })}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                >
                  <option value="en-IN">English (India) — en-IN</option>
                  <option value="en-US">English (US) — en-US</option>
                  <option value="en-GB">English (UK) — en-GB</option>
                  <option value="hi-IN">Hindi (India) — hi-IN</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Browser Voice ({voices.length} found)
                </label>
                <select
                  value={settings.selectedVoiceURI}
                  onChange={(e) => onUpdateSettings({ selectedVoiceURI: e.target.value })}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                >
                  <option value="">Auto ({settings.speechLanguage})</option>
                  {voices.map((v) => (
                    <option key={v.voiceURI} value={v.voiceURI}>
                      {v.name} ({v.lang})
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3 text-xs">
              <div>
                <div className="flex justify-between">
                  <span>Rate</span>
                  <span className="font-mono tabular-nums">{settings.speechRate.toFixed(1)}×</span>
                </div>
                <input
                  type="range"
                  min="0.6"
                  max="1.5"
                  step="0.1"
                  value={settings.speechRate}
                  onChange={(e) => onUpdateSettings({ speechRate: Number(e.target.value) })}
                  className="mt-1 w-full accent-indigo-600"
                />
              </div>
              <div>
                <div className="flex justify-between">
                  <span>Pitch</span>
                  <span className="font-mono tabular-nums">{settings.speechPitch.toFixed(1)}</span>
                </div>
                <input
                  type="range"
                  min="0.6"
                  max="1.5"
                  step="0.1"
                  value={settings.speechPitch}
                  onChange={(e) => onUpdateSettings({ speechPitch: Number(e.target.value) })}
                  className="mt-1 w-full accent-indigo-600"
                />
              </div>
              <div>
                <div className="flex justify-between">
                  <span>Volume</span>
                  <span className="font-mono tabular-nums">{Math.round(settings.speechVolume * 100)}%</span>
                </div>
                <input
                  type="range"
                  min="0.1"
                  max="1"
                  step="0.1"
                  value={settings.speechVolume}
                  onChange={(e) => onUpdateSettings({ speechVolume: Number(e.target.value) })}
                  className="mt-1 w-full accent-indigo-600"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() =>
                  speakText('Signova AI voice synthesis is ready.', {
                    voiceURI: settings.selectedVoiceURI,
                    language: settings.speechLanguage,
                    rate: settings.speechRate,
                    pitch: settings.speechPitch,
                    volume: settings.speechVolume,
                    isAutomatic: false,
                    interrupt: true,
                  })
                }
                className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 dark:bg-indigo-500"
              >
                <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Test Voice Output</span>
              </button>
              <button
                type="button"
                onClick={onWipeAllLocalData}
                className="rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs font-medium text-rose-700 hover:bg-rose-100 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300"
              >
                Clear All Local Browser Data
              </button>
            </div>

            <dl className="divide-y divide-slate-100 border-t border-slate-100 pt-2 text-xs dark:divide-slate-800 dark:border-slate-800">
              <div className="flex items-center justify-between py-2">
                <dt className="text-slate-600 dark:text-slate-400">IndexedDB Training Samples</dt>
                <dd className="font-mono font-semibold tabular-nums">{sampleCount}</dd>
              </div>
              <div className="flex items-center justify-between py-2">
                <dt className="text-slate-600 dark:text-slate-400">TF.js Multimodal Model</dt>
                <dd className="font-mono font-semibold tabular-nums">
                  {modelMeta
                    ? `${modelMeta.labels.length} classes (test ${modelMeta.testAccuracy !== null ? `${Math.round(modelMeta.testAccuracy * 100)}%` : 'N/A'})`
                    : 'NOT TRAINED'}
                </dd>
              </div>
              <div className="flex items-center justify-between py-2">
                <dt className="text-slate-600 dark:text-slate-400">Local Transcript Entries</dt>
                <dd className="font-mono font-semibold tabular-nums">{transcriptCount}</dd>
              </div>
              <div className="flex items-center justify-between py-2">
                <dt className="text-slate-600 dark:text-slate-400">Cloud Telemetry / External Sync</dt>
                <dd className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                  DISABLED (100% Local)
                </dd>
              </div>
            </dl>
          </div>
        </div>
      </div>
    </section>
  );
}
