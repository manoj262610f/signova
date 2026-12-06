import { useState } from 'react';
import { Check, LogIn, LogOut, UserCheck } from 'lucide-react';
import type { VoiceOption } from '../services/speechService';
import type {
  AppSettings,
  DictionaryProgress,
  LocalUserProfile,
  NavModule,
} from '../types/signova';
import { ALL_MODULES_FLAT } from './SidebarNav';

interface LocalProfilePanelProps {
  profile: LocalUserProfile;
  onUpdateProfile: (next: LocalUserProfile) => void;
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
  voices: VoiceOption[];
  customRuleCount: number;
  transcriptCount: number;
  dictionaryProgress: DictionaryProgress;
}

export function LocalProfilePanel({
  profile,
  onUpdateProfile,
  settings,
  onUpdateSettings,
  voices,
  customRuleCount,
  transcriptCount,
  dictionaryProgress,
}: LocalProfilePanelProps) {
  const [nameInput, setNameInput] = useState(profile.displayName);
  const [savedNotice, setSavedNotice] = useState(false);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    const updated: LocalUserProfile = {
      ...profile,
      displayName: nameInput.trim() || 'Local Signer',
      preferredLanguage: settings.speechLanguage,
      preferredVoiceURI: settings.selectedVoiceURI,
      updatedAt: Date.now(),
    };
    onUpdateProfile(updated);
    setSavedNotice(true);
    window.setTimeout(() => setSavedNotice(false), 1800);
  };

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 border-b border-slate-200 pb-5 dark:border-slate-800">
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
          Local Profile &amp; Sign-In Prototype
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Browser-local communication profile saved strictly to localStorage. No cloud account, passwords, or remote authentication are connected.
        </p>
      </div>

      <div className="mb-6 rounded-xl border border-indigo-200 bg-indigo-50/70 p-4 text-xs text-indigo-950 dark:border-indigo-900/60 dark:bg-indigo-950/30 dark:text-indigo-200">
        <strong>Prototype Scope Notice:</strong> This profile simulates user personalization locally in your browser without OAuth, Firebase, or password authentication.
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <form
          onSubmit={handleSave}
          className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-6 dark:border-slate-800 dark:bg-slate-900"
        >
          <div className="flex items-center justify-between">
            <h2 className="inline-flex items-center gap-2 font-display text-base font-semibold text-slate-950 dark:text-white">
              <UserCheck className="h-4 w-4 text-indigo-600" aria-hidden="true" />
              <span>Local Signer Profile</span>
            </h2>
            <button
              type="button"
              onClick={() =>
                onUpdateProfile({
                  ...profile,
                  isSignedInLocal: !profile.isSignedInLocal,
                  updatedAt: Date.now(),
                })
              }
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium ${
                profile.isSignedInLocal
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300'
                  : 'border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
              }`}
            >
              {profile.isSignedInLocal ? (
                <>
                  <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Local Session Active</span>
                </>
              ) : (
                <>
                  <LogIn className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Activate Local Session</span>
                </>
              )}
            </button>
          </div>

          <div className="mt-4 space-y-4 text-sm">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Display Name
              </label>
              <input
                type="text"
                value={nameInput}
                onChange={(e) => setNameInput(e.target.value)}
                placeholder="e.g., Manoj"
                className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                Preferred Startup Module
              </label>
              <select
                value={profile.preferredMode}
                onChange={(e) =>
                  onUpdateProfile({
                    ...profile,
                    preferredMode: e.target.value as NavModule,
                    updatedAt: Date.now(),
                  })
                }
                className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              >
                {ALL_MODULES_FLAT.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Preferred Voice Language
                </label>
                <select
                  value={settings.speechLanguage}
                  onChange={(e) => onUpdateSettings({ speechLanguage: e.target.value })}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                >
                  <option value="en-IN">English (India)</option>
                  <option value="en-US">English (US)</option>
                  <option value="hi-IN">Hindi (India)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Preferred Voice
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

            <button
              type="submit"
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
            >
              {savedNotice ? <Check className="h-3.5 w-3.5" /> : null}
              <span>{savedNotice ? 'Profile Saved Locally' : 'Save Local Profile'}</span>
            </button>
          </div>
        </form>

        <div className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-6 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Saved Preferences &amp; Activity Summary
          </h2>
          <dl className="mt-4 divide-y divide-slate-100 text-xs dark:divide-slate-800">
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-slate-600 dark:text-slate-400">Active Display Name</dt>
              <dd className="font-semibold text-slate-950 dark:text-white">{profile.displayName}</dd>
            </div>
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-slate-600 dark:text-slate-400">Accessibility Scale &amp; Contrast</dt>
              <dd className="font-mono text-slate-900 dark:text-white">
                {settings.fontSizeScale} · {settings.highContrast ? 'High Contrast' : 'Standard'}
              </dd>
            </div>
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-slate-600 dark:text-slate-400">Custom Shortcut Rules</dt>
              <dd className="font-mono font-semibold tabular-nums">{customRuleCount} configured</dd>
            </div>
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-slate-600 dark:text-slate-400">ISL Dictionary Progress</dt>
              <dd className="font-mono font-semibold tabular-nums">
                {dictionaryProgress.practicedIds.length} practiced · {dictionaryProgress.passedRecognitionTestIds.length} passed
              </dd>
            </div>
            <div className="flex items-center justify-between py-2.5">
              <dt className="text-slate-600 dark:text-slate-400">Saved Transcript Messages</dt>
              <dd className="font-mono font-semibold tabular-nums">{transcriptCount}</dd>
            </div>
          </dl>
        </div>
      </div>
    </section>
  );
}
