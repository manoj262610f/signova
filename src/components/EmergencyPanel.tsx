import { useState } from 'react';
import { AlertTriangle, Square, Volume2 } from 'lucide-react';
import { EMERGENCY_PHRASES } from '../data/islDictionary';
import type { SpeechSnapshot } from '../services/speechService';
import type { ConversationEntry, FavoritePhrase } from '../types/signova';

interface EmergencyPanelProps {
  favorites: FavoritePhrase[];
  speechSnapshot: SpeechSnapshot;
  onTriggerEmergency: (text: string, label: string) => void;
  onStopSpeech: () => void;
  recentEntries: ConversationEntry[];
}

export function EmergencyPanel({
  favorites,
  speechSnapshot,
  onTriggerEmergency,
  onStopSpeech,
  recentEntries,
}: EmergencyPanelProps) {
  const [activeAlert, setActiveAlert] = useState<string | null>(null);

  const userEmergency = favorites.filter(
    (f) => f.category === 'Emergency' && !EMERGENCY_PHRASES.some((e) => e.id === f.id)
  );
  const allEmergency = [...EMERGENCY_PHRASES, ...userEmergency];
  const recentEmergencies = recentEntries.filter((e) => e.channel === 'emergency').slice(0, 4);

  const handlePress = (phrase: FavoritePhrase) => {
    setActiveAlert(phrase.text);
    onTriggerEmergency(phrase.text, phrase.label);
  };

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-3 border-b border-slate-200 pb-5 dark:border-slate-800 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            Emergency Quick Communication
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Large high-contrast buttons that display your message clearly and speak it aloud immediately through your device speaker.
          </p>
        </div>

        {(speechSnapshot.state === 'speaking' || activeAlert) && (
          <button
            type="button"
            onClick={() => {
              onStopSpeech();
              setActiveAlert(null);
            }}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 dark:bg-slate-100 dark:text-slate-950"
          >
            <Square className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Stop Audio / Clear Banner</span>
          </button>
        )}
      </div>

      {/* Explicit Truthful Safety Notice */}
      <div className="mb-6 flex items-start gap-3 rounded-xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-950 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-200">
        <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
        <div>
          <strong>Local Audio &amp; Visual Aid Only:</strong> Pressing any button displays a full-width message for nearby people and triggers local browser speech synthesis. This application does <strong>not</strong> place phone calls, transmit GPS location, or contact emergency services.
        </div>
      </div>

      {activeAlert && (
        <div
          role="alert"
          className="mb-6 rounded-2xl border-2 border-rose-600 bg-rose-600 p-6 text-center text-white shadow-sm"
        >
          <div className="text-xs font-semibold uppercase tracking-widest text-rose-100">
            Active Spoken &amp; Visual Alert
          </div>
          <div className="mt-2 font-display text-3xl font-extrabold tracking-tight sm:text-5xl">
            {activeAlert}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {allEmergency.map((phrase) => (
          <button
            key={phrase.id}
            type="button"
            onClick={() => handlePress(phrase)}
            className="flex min-h-[108px] flex-col justify-between rounded-xl border-2 border-rose-200 bg-white p-5 text-left transition-colors hover:border-rose-500 hover:bg-rose-50/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-rose-600 dark:border-rose-900/70 dark:bg-slate-900 dark:hover:border-rose-500 dark:hover:bg-rose-950/30"
          >
            <div className="flex w-full items-center justify-between gap-3">
              <span className="font-display text-lg font-bold tracking-tight text-rose-900 dark:text-rose-200">
                {phrase.label}
              </span>
              <Volume2 className="h-5 w-5 shrink-0 text-rose-600 dark:text-rose-400" aria-hidden="true" />
            </div>
            <div className="mt-2 text-sm font-medium text-slate-700 dark:text-slate-300">
              “{phrase.text}”
            </div>
          </button>
        ))}
      </div>

      {recentEmergencies.length > 0 && (
        <div className="mt-8 rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-sm font-semibold text-slate-950 dark:text-white">
            Recent Emergency Messages Spoken
          </h2>
          <div className="mt-3 divide-y divide-slate-100 text-xs dark:divide-slate-800">
            {recentEmergencies.map((e) => (
              <div key={e.id} className="flex items-center justify-between py-2">
                <span className="font-medium text-slate-900 dark:text-white">{e.text}</span>
                <span className="font-mono text-slate-500 tabular-nums">
                  {new Date(e.timestamp).toLocaleTimeString()}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
