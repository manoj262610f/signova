import { useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  Plus,
  RotateCw,
  Search,
  Star,
  Trash2,
  Volume2,
} from 'lucide-react';
import { speakText } from '../services/speechService';
import type { AppSettings, ConversationEntry, FavoritePhrase } from '../types/signova';

interface TranscriptHistoryProps {
  entries: ConversationEntry[];
  onDeleteEntry: (id: string) => void;
  onClearEntries: () => void;
  onToggleFavoriteEntry: (id: string) => void;
  onReusePhrase: (text: string) => void;
  favorites: FavoritePhrase[];
  onAddFavorite: (phrase: Omit<FavoritePhrase, 'id'>) => void;
  onDeleteFavorite: (id: string) => void;
  settings: AppSettings;
}

function csvEscape(val: unknown): string {
  const str = String(val ?? '');
  if (/[",\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function TranscriptHistory({
  entries,
  onDeleteEntry,
  onClearEntries,
  onToggleFavoriteEntry,
  onReusePhrase,
  favorites,
  onAddFavorite,
  onDeleteFavorite,
  settings,
}: TranscriptHistoryProps) {
  const [filter, setFilter] = useState<'all' | 'signer' | 'partner'>('all');
  const [search, setSearch] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const [newLabel, setNewLabel] = useState('');
  const [newText, setNewText] = useState('');
  const [newCategory, setNewCategory] = useState<'Quick' | 'Emergency' | 'Custom'>('Custom');

  const filteredEntries = useMemo(() => {
    const q = search.trim().toLowerCase();
    return entries.filter((e) => {
      if (filter !== 'all' && e.speaker !== filter) return false;
      if (!q) return true;
      return (
        e.text.toLowerCase().includes(q) ||
        (e.rawGloss ?? '').toLowerCase().includes(q) ||
        (e.channel ?? '').toLowerCase().includes(q)
      );
    });
  }, [entries, filter, search]);

  const handleExportTxt = () => {
    const lines = entries
      .slice()
      .reverse()
      .map((e) => {
        const time = new Date(e.timestamp).toLocaleString();
        const who = e.speaker === 'signer' ? 'Signer' : 'Listener';
        const meta = [
          e.channel ? `Channel: ${e.channel}` : '',
          e.confidence !== undefined ? `Conf: ${Math.round(e.confidence * 100)}%` : '',
          e.speechStatus ? `Speech: ${e.speechStatus}` : '',
          e.rawGloss ? `Gloss: ${e.rawGloss}` : '',
        ]
          .filter(Boolean)
          .join(' | ');
        return `[${time}] ${who}: ${e.text}${meta ? ` (${meta})` : ''}`;
      })
      .join('\n');
    const blob = new Blob([lines], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `signova-transcript-${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportCsv = () => {
    const header = [
      'Timestamp',
      'Speaker',
      'TranslatedText',
      'RawGloss',
      'Channel',
      'Confidence',
      'SpeechStatus',
      'UserConfirmed',
      'Favorite',
    ].join(',');
    const rows = entries
      .slice()
      .reverse()
      .map((e) =>
        [
          csvEscape(new Date(e.timestamp).toISOString()),
          csvEscape(e.speaker),
          csvEscape(e.text),
          csvEscape(e.rawGloss ?? ''),
          csvEscape(e.channel ?? ''),
          csvEscape(e.confidence !== undefined ? Math.round(e.confidence * 100) + '%' : ''),
          csvEscape(e.speechStatus ?? ''),
          csvEscape(e.userConfirmed ? 'Yes' : 'No'),
          csvEscape(e.favorite ? 'Yes' : 'No'),
        ].join(',')
      );
    const csv = [header, ...rows].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `signova-transcript-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyEntry = async (entry: ConversationEntry) => {
    await navigator.clipboard.writeText(entry.text);
    setCopiedId(entry.id);
    window.setTimeout(() => setCopiedId(null), 1400);
  };

  const handleAddPhrase = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newLabel.trim() || !newText.trim()) return;
    onAddFavorite({
      label: newLabel.trim(),
      text: newText.trim(),
      category: newCategory,
      validated: true,
    });
    setNewLabel('');
    setNewText('');
  };

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-3 border-b border-slate-200 pb-5 dark:border-slate-800 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            Transcript &amp; Phrasebook
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Local conversation logs with channel, confidence, speech status, copy/reuse tools, and .txt / .csv exports.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={entries.length === 0}
            onClick={handleExportTxt}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Export .txt</span>
          </button>
          <button
            type="button"
            disabled={entries.length === 0}
            onClick={handleExportCsv}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Export .csv</span>
          </button>
          {entries.length > 0 && (
            <button
              type="button"
              onClick={onClearEntries}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-100 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Clear History</span>
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-4 dark:border-slate-800">
            <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800">
              {(
                [
                  { id: 'all', label: 'All Messages' },
                  { id: 'signer', label: 'Signer' },
                  { id: 'partner', label: 'Listener' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFilter(tab.id)}
                  className={`rounded-md px-3 py-1 text-xs font-medium whitespace-nowrap ${
                    filter === tab.id
                      ? 'bg-white text-slate-950 shadow-xs dark:bg-slate-700 dark:text-white'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="relative">
              <Search
                className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-400"
                aria-hidden="true"
              />
              <input
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter text or channel..."
                className="w-52 rounded-lg border border-slate-200 bg-slate-50 py-1.5 pr-3 pl-8 text-xs text-slate-900 placeholder:text-slate-400 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
            </div>
          </div>

          {filteredEntries.length === 0 ? (
            <div className="py-14 text-center text-sm text-slate-500 dark:text-slate-400">
              {entries.length === 0
                ? 'No conversation entries yet. Spoken gestures and replies will appear here.'
                : 'No entries match your current filter.'}
            </div>
          ) : (
            <div className="mt-4 divide-y divide-slate-100 dark:divide-slate-800">
              {filteredEntries.map((entry) => (
                <div key={entry.id} className="flex items-start justify-between gap-4 py-3.5">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
                      <span className="font-semibold text-slate-800 dark:text-slate-200">
                        {entry.speaker === 'signer' ? 'Signer' : 'Listener Reply'}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono tabular-nums">
                        {new Date(entry.timestamp).toLocaleString([], {
                          month: 'short',
                          day: 'numeric',
                          hour: '2-digit',
                          minute: '2-digit',
                        })}
                      </span>
                      {entry.channel && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="font-mono">{entry.channel}</span>
                        </>
                      )}
                      {entry.confidence !== undefined && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="font-mono tabular-nums">
                            {Math.round(entry.confidence * 100)}%
                          </span>
                        </>
                      )}
                      {entry.speechStatus && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span>{entry.speechStatus.replace(/_/g, ' ')}</span>
                        </>
                      )}
                    </div>

                    <p className="mt-1 text-sm font-medium text-slate-950 dark:text-white">
                      {entry.text}
                    </p>
                    {entry.rawGloss && (
                      <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                        Gloss: {entry.rawGloss}
                      </p>
                    )}
                  </div>

                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      onClick={() => onToggleFavoriteEntry(entry.id)}
                      aria-label="Favorite entry"
                      className={`rounded-lg border border-slate-200 p-2 dark:border-slate-700 ${
                        entry.favorite
                          ? 'text-amber-500 bg-amber-50 dark:bg-amber-950/30'
                          : 'text-slate-400 hover:text-amber-500'
                      }`}
                    >
                      <Star className={`h-3.5 w-3.5 ${entry.favorite ? 'fill-current' : ''}`} />
                    </button>
                    <button
                      type="button"
                      onClick={() => handleCopyEntry(entry)}
                      aria-label="Copy entry text"
                      className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                    >
                      {copiedId === entry.id ? (
                        <Check className="h-3.5 w-3.5 text-emerald-600" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => onReusePhrase(entry.text)}
                      aria-label="Reuse phrase in interpreter"
                      title="Load into Live Interpreter"
                      className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-50 hover:text-indigo-600 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                    >
                      <RotateCw className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        speakText(entry.text, {
                          voiceURI: settings.selectedVoiceURI,
                          language: settings.speechLanguage,
                          rate: settings.speechRate,
                          pitch: settings.speechPitch,
                          volume: settings.speechVolume,
                          isAutomatic: false,
                          interrupt: true,
                        })
                      }
                      aria-label="Replay spoken message"
                      className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-50 hover:text-indigo-600 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                    >
                      <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteEntry(entry.id)}
                      aria-label="Delete transcript entry"
                      className="rounded-lg border border-slate-200 p-2 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:border-slate-700 dark:hover:bg-rose-950/40 dark:hover:text-rose-400"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="flex flex-col gap-4 lg:col-span-5">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
              Saved Quick Voice Phrasebook
            </h2>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Add personal phrases for 1-tap voice output in Interpreter, Two-Way Communication, and Emergency Panel.
            </p>

            <form onSubmit={handleAddPhrase} className="mt-4 space-y-3 border-b border-slate-200 pb-4 dark:border-slate-800">
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                <input
                  type="text"
                  value={newLabel}
                  onChange={(e) => setNewLabel(e.target.value)}
                  placeholder="Button label (e.g., Allergy)"
                  className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                />
                <select
                  value={newCategory}
                  onChange={(e) =>
                    setNewCategory(e.target.value as 'Quick' | 'Emergency' | 'Custom')
                  }
                  className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                >
                  <option value="Custom">Custom Phrase</option>
                  <option value="Quick">Quick Daily</option>
                  <option value="Emergency">Emergency</option>
                </select>
              </div>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={newText}
                  onChange={(e) => setNewText(e.target.value)}
                  placeholder="Full spoken message..."
                  className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                />
                <button
                  type="submit"
                  disabled={!newLabel.trim() || !newText.trim()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-45"
                >
                  <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Add</span>
                </button>
              </div>
            </form>

            <div className="mt-4 divide-y divide-slate-100 dark:divide-slate-800 max-h-96 overflow-y-auto">
              {favorites.map((fav) => (
                <div key={fav.id} className="flex items-center justify-between gap-3 py-2.5">
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-slate-900 dark:text-white">
                      {fav.label} ·{' '}
                      <span
                        className={
                          fav.category === 'Emergency'
                            ? 'text-rose-600 dark:text-rose-400'
                            : 'text-slate-500 dark:text-slate-400'
                        }
                      >
                        {fav.category}
                      </span>
                    </div>
                    <p className="truncate text-xs text-slate-600 dark:text-slate-300">
                      {fav.text}
                    </p>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      onClick={() =>
                        speakText(fav.text, {
                          voiceURI: settings.selectedVoiceURI,
                          language: settings.speechLanguage,
                          rate: settings.speechRate,
                          pitch: settings.speechPitch,
                          volume: settings.speechVolume,
                          isAutomatic: false,
                          interrupt: true,
                        })
                      }
                      aria-label={`Speak ${fav.label}`}
                      className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100 hover:text-indigo-600 dark:text-slate-300 dark:hover:bg-slate-800"
                    >
                      <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteFavorite(fav.id)}
                      aria-label={`Delete ${fav.label}`}
                      className="rounded-md p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
