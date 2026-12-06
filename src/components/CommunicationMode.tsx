import { useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  Delete,
  Mic,
  MicOff,
  RefreshCw,
  RotateCcw,
  Send,
  Square,
  Volume2,
} from 'lucide-react';
import { EMERGENCY_PHRASES } from '../data/islDictionary';
import {
  createPartnerSpeechRecognition,
  isSpeechRecognitionSupported,
  type SpeechRecognitionLike,
  type SpeechSnapshot,
} from '../services/speechService';
import type {
  AppSettings,
  ConversationEntry,
  FavoritePhrase,
  PipelineEvaluationState,
  TrackingDiagnostics,
} from '../types/signova';
import { SPEECH_STATUS_TEXT } from './LiveInterpreter';

interface CommunicationModeProps {
  attachVideoElement: (el: HTMLVideoElement | null) => void;
  attachCanvasElement: (el: HTMLCanvasElement | null) => void;
  cameraActive: boolean;
  cameraError: string | null;
  onStartCamera: () => void;
  onStopCamera: () => void;
  diagnostics: TrackingDiagnostics;
  evaluation: PipelineEvaluationState;
  sentenceTokens: string[];
  translatedSentence: string;
  onSetManualText: (text: string | null) => void;
  onUndo: () => void;
  onClear: () => void;
  speechSnapshot: SpeechSnapshot;
  onEnableAudio: () => void;
  onSpeakSentence: () => void;
  onRepeatLast: () => void;
  onStopSpeech: () => void;
  onSpeakQuickPhrase: (text: string, source?: ConversationEntry['channel'], gloss?: string) => void;
  favorites: FavoritePhrase[];
  recentEntries: ConversationEntry[];
  onAddPartnerReply: (text: string, viaStt?: boolean) => void;
  settings: AppSettings;
}

export function CommunicationMode({
  attachVideoElement,
  attachCanvasElement,
  cameraActive,
  cameraError,
  onStartCamera,
  onStopCamera,
  diagnostics,
  evaluation,
  sentenceTokens,
  translatedSentence,
  onSetManualText,
  onUndo,
  onClear,
  speechSnapshot,
  onEnableAudio,
  onSpeakSentence,
  onRepeatLast,
  onStopSpeech,
  onSpeakQuickPhrase,
  favorites,
  recentEntries,
  onAddPartnerReply,
  settings,
}: CommunicationModeProps) {
  const [partnerInput, setPartnerInput] = useState('');
  const [isDictating, setIsDictating] = useState(false);
  const [sttError, setSttError] = useState<string | null>(null);

  const quickPhrases = favorites.filter((f) => f.category !== 'Emergency' && f.validated);
  const sttSupported = isSpeechRecognitionSupported();

  const handlePartnerSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!partnerInput.trim()) return;
    onAddPartnerReply(partnerInput.trim(), false);
    setPartnerInput('');
  };

  const handleDictate = () => {
    setSttError(null);
    const rec: SpeechRecognitionLike | null = createPartnerSpeechRecognition(
      settings.speechLanguage
    );
    if (!rec) {
      setSttError('SpeechRecognition API is not supported in this browser.');
      return;
    }
    setIsDictating(true);
    rec.onresult = (ev) => {
      let text = '';
      for (let i = 0; i < ev.results.length; i++) {
        text += ev.results[i][0]?.transcript ?? '';
      }
      setPartnerInput(text);
    };
    rec.onerror = (ev) => {
      setIsDictating(false);
      setSttError(`Speech-to-text error: ${ev.error}`);
    };
    rec.onend = () => setIsDictating(false);
    rec.start();
  };

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-4 border-b border-slate-200 pb-5 dark:border-slate-800 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            Two-Way Communication Mode
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Direction A converts signer gestures into large text &amp; spoken audio; Direction B displays typed or browser-dictated replies clearly for the Deaf/non-speaking signer.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {!speechSnapshot.audioUnlocked && (
            <button
              type="button"
              onClick={onEnableAudio}
              className="inline-flex items-center gap-2 rounded-lg bg-amber-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-amber-700"
            >
              <Volume2 className="h-4 w-4" aria-hidden="true" />
              <span>Enable Audio</span>
            </button>
          )}
          <button
            type="button"
            onClick={cameraActive ? onStopCamera : onStartCamera}
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2.5 text-sm font-semibold ${
              cameraActive
                ? 'border border-slate-300 bg-white text-slate-900 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-white'
                : 'bg-indigo-600 text-white hover:bg-indigo-700'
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

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Direction A Camera & Live Gesture */}
        <div className="flex flex-col gap-4 lg:col-span-5">
          <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-950 aspect-video dark:border-slate-800">
            <video
              ref={attachVideoElement}
              playsInline
              muted
              className={`h-full w-full object-contain ${settings.mirrored ? '-scale-x-100' : ''} ${
                cameraActive ? 'opacity-100' : 'opacity-0 pointer-events-none'
              }`}
            />
            <canvas
              ref={attachCanvasElement}
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
            />
            {!cameraActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                <p className="text-sm font-medium text-slate-200">
                  Start camera for live signer recognition, or use quick buttons and typed fallback.
                </p>
                {cameraError && (
                  <p className="mt-2 max-w-sm text-xs text-rose-300">{cameraError}</p>
                )}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span>
                {diagnostics.handsDetected > 0
                  ? `${diagnostics.handsDetected} hand(s) · ${diagnostics.landmarkCount} landmarks`
                  : diagnostics.faceDetected
                    ? 'Face/Head/Mouth tracking active'
                    : 'No landmarks in frame'}
              </span>
              <span className="font-mono tabular-nums">
                {evaluation.activePrediction
                  ? `${Math.round(evaluation.activePrediction.confidence * 100)}%`
                  : '—'}
              </span>
            </div>

            <div className="mt-2 font-display text-3xl font-bold tracking-tight text-slate-950 dark:text-white">
              {evaluation.status === 'unknown_sign'
                ? 'UNKNOWN SIGN'
                : evaluation.activePrediction
                  ? evaluation.activePrediction.label
                  : 'Ready'}
            </div>
            <div className="mt-1 text-sm text-slate-600 dark:text-slate-400">
              {evaluation.status === 'stabilizing'
                ? `Hold steady (${evaluation.stabilityProgress}%)`
                : evaluation.status === 'confirmed'
                  ? 'Gesture confirmed & queued'
                  : evaluation.status === 'cooldown'
                    ? 'Committed — ready for next gesture'
                    : 'Show a hand sign, head nod YES/NO, smile, or mouth shortcut'}
            </div>
          </div>

          <div className="rounded-xl border border-rose-200 bg-rose-50/60 p-4 dark:border-rose-900/60 dark:bg-rose-950/30">
            <div className="flex items-center gap-2 text-sm font-semibold text-rose-900 dark:text-rose-200">
              <AlertTriangle className="h-4 w-4" aria-hidden="true" />
              <span>Emergency 1-Tap Voice Buttons</span>
            </div>
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
              {EMERGENCY_PHRASES.slice(0, 4).map((phrase) => (
                <button
                  key={phrase.id}
                  type="button"
                  onClick={() => onSpeakQuickPhrase(phrase.text, 'emergency', phrase.label)}
                  className="flex items-center justify-between rounded-lg border border-rose-300 bg-white px-3.5 py-2.5 text-left text-sm font-semibold text-rose-900 hover:bg-rose-100 dark:border-rose-800 dark:bg-slate-900 dark:text-rose-200"
                >
                  <span>{phrase.label}</span>
                  <Volume2 className="h-4 w-4 shrink-0" aria-hidden="true" />
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right: Signer Message + Hearing Partner Reply */}
        <div className="flex flex-col gap-4 lg:col-span-7">
          <div className="rounded-xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-600 dark:text-slate-300">
                Direction A · Signer Message ({sentenceTokens.length} tokens)
              </span>
              <span className="font-mono font-semibold text-indigo-600 dark:text-indigo-400">
                {SPEECH_STATUS_TEXT[speechSnapshot.state]}
              </span>
            </div>

            <textarea
              aria-label="Large communication message"
              rows={4}
              value={translatedSentence}
              onChange={(e) => onSetManualText(e.target.value)}
              placeholder="Signer translated message appears here in large text, or type directly..."
              className="mt-3 w-full resize-none rounded-xl border border-slate-200 bg-slate-50 p-4 font-display text-2xl font-bold leading-snug text-slate-950 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none sm:text-3xl dark:border-slate-700 dark:bg-slate-950 dark:text-white"
            />

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={!translatedSentence.trim()}
                onClick={onSpeakSentence}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-3 text-base font-semibold text-white hover:bg-indigo-700 disabled:opacity-45"
              >
                <Volume2 className="h-5 w-5" aria-hidden="true" />
                <span>Speak Message</span>
              </button>

              {speechSnapshot.lastSpokenText && (
                <button
                  type="button"
                  onClick={onRepeatLast}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  <RefreshCw className="h-4 w-4" aria-hidden="true" />
                  <span>Repeat Last</span>
                </button>
              )}

              {(speechSnapshot.state === 'speaking' || speechSnapshot.state === 'paused') && (
                <button
                  type="button"
                  onClick={onStopSpeech}
                  className="inline-flex items-center gap-2 rounded-lg bg-rose-600 px-4 py-3 text-base font-semibold text-white hover:bg-rose-700"
                >
                  <Square className="h-4 w-4" aria-hidden="true" />
                  <span>Stop</span>
                </button>
              )}

              <button
                type="button"
                disabled={sentenceTokens.length === 0}
                onClick={onUndo}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <Delete className="h-4 w-4" aria-hidden="true" />
                <span>Undo</span>
              </button>

              <button
                type="button"
                disabled={!translatedSentence.trim() && sentenceTokens.length === 0}
                onClick={onClear}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <RotateCcw className="h-4 w-4" aria-hidden="true" />
                <span>Clear</span>
              </button>
            </div>

            {quickPhrases.length > 0 && (
              <div className="mt-5 border-t border-slate-100 pt-4 dark:border-slate-800">
                <div className="mb-2 text-xs font-medium text-slate-500 dark:text-slate-400">
                  Quick Daily Phrases
                </div>
                <div className="flex flex-wrap gap-2">
                  {quickPhrases.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => onSpeakQuickPhrase(p.text, 'text', p.label)}
                      className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
                Direction B · Hearing Listener Reply
              </h2>
              <span className="text-xs text-slate-500 dark:text-slate-400">
                {sttSupported
                  ? 'Browser Speech-to-Text available (uses browser speech service when clicked)'
                  : 'Browser Speech-to-Text unsupported — type response below'}
              </span>
            </div>

            <form onSubmit={handlePartnerSubmit} className="mt-3 flex gap-2">
              <input
                type="text"
                value={partnerInput}
                onChange={(e) => setPartnerInput(e.target.value)}
                placeholder="Type a clear response for the signer to read..."
                className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-base text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
              {sttSupported && (
                <button
                  type="button"
                  onClick={handleDictate}
                  aria-label="Start speech-to-text microphone"
                  className={`rounded-lg border px-3 py-2.5 text-sm font-medium ${
                    isDictating
                      ? 'border-rose-500 bg-rose-600 text-white'
                      : 'border-slate-200 bg-white text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                  }`}
                >
                  {isDictating ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
                </button>
              )}
              <button
                type="submit"
                disabled={!partnerInput.trim()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2.5 text-sm font-medium text-white disabled:opacity-45 dark:bg-indigo-500"
              >
                <Send className="h-4 w-4" aria-hidden="true" />
                <span>Show Signer</span>
              </button>
            </form>

            {sttError && (
              <p className="mt-2 text-xs text-rose-600 dark:text-rose-400">{sttError}</p>
            )}

            {recentEntries.length > 0 && (
              <div className="mt-4 space-y-2 max-h-56 overflow-y-auto">
                {recentEntries.slice(0, 6).map((entry) => (
                  <div
                    key={entry.id}
                    className={`rounded-lg px-3.5 py-2.5 ${
                      entry.speaker === 'partner'
                        ? 'bg-indigo-50 text-slate-950 dark:bg-indigo-950/40 dark:text-white'
                        : 'bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100'
                    }`}
                  >
                    <div className="text-xs font-semibold text-slate-500 dark:text-slate-400">
                      {entry.speaker === 'signer' ? 'Signer' : 'Listener'}
                    </div>
                    <div className="mt-0.5 text-lg font-bold">{entry.text}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
