import { useEffect, useMemo, useRef, useState } from 'react';
import { Award, Camera, CheckCircle2, Search, Sparkles, Star, Volume2, X } from 'lucide-react';
import { ISL_CATEGORIES, ISL_DICTIONARY } from '../data/islDictionary';
import {
  analyzeFingerStates,
  analyzeTemporalMotion,
  classifyGeometricSign,
  type TemporalFrame,
} from '../services/handFeatures';
import { speakText } from '../services/speechService';
import type {
  AppSettings,
  DictionaryProgress,
  SignCategory,
  SignDictionaryItem,
  TrackedHand,
  VerificationStatus,
} from '../types/signova';
import { HandDiagramSvg } from './HandDiagramSvg';

interface SignDictionaryProps {
  trackedHands: TrackedHand[];
  cameraActive: boolean;
  attachVideoElement: (el: HTMLVideoElement | null) => void;
  attachCanvasElement: (el: HTMLCanvasElement | null) => void;
  onStartCamera: () => void;
  onTrainSign: (label: string) => void;
  settings: AppSettings;
  progress: DictionaryProgress;
  onToggleFavoriteSign: (id: string) => void;
  onRecordPractice: (id: string, passedTest: boolean) => void;
}

const VERIFICATION_LABEL: Record<VerificationStatus, string> = {
  validated_isl_reference: 'Validated ISL Reference',
  validated_baseline: 'Validated Baseline',
  experimental: 'Experimental',
  custom_user_trained: 'Custom Trained',
  user_shortcut: 'User Shortcut',
  unverified: 'Trainable ISL Guide (Unverified)',
};

export function SignDictionary({
  trackedHands,
  cameraActive,
  attachVideoElement,
  attachCanvasElement,
  onStartCamera,
  onTrainSign,
  settings,
  progress,
  onToggleFavoriteSign,
  onRecordPractice,
}: SignDictionaryProps) {
  const [search, setSearch] = useState('');
  const [selectedCategory, setSelectedCategory] = useState<'All' | SignCategory>('All');
  const [typeFilter, setTypeFilter] = useState<'all' | 'static' | 'dynamic' | 'favorites'>('all');
  const [practicingSign, setPracticingSign] = useState<SignDictionaryItem | null>(null);
  const [testMode, setTestMode] = useState(false);
  const practiceWindowRef = useRef<TemporalFrame[]>([]);
  const lastRecordedPassRef = useRef<string | null>(null);

  useEffect(() => {
    const now = performance.now();
    if (trackedHands.length === 0) {
      practiceWindowRef.current = [];
      return;
    }
    practiceWindowRef.current.push({ hands: trackedHands, timestamp: now });
    const cutoff = now - 1100;
    while (practiceWindowRef.current.length > 0 && practiceWindowRef.current[0].timestamp < cutoff) {
      practiceWindowRef.current.shift();
    }
  }, [trackedHands]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return ISL_DICTIONARY.filter((item) => {
      if (selectedCategory !== 'All' && item.category !== selectedCategory) return false;
      if (typeFilter === 'favorites' && !progress.favoriteIds.includes(item.id)) return false;
      if ((typeFilter === 'static' || typeFilter === 'dynamic') && item.gestureType !== typeFilter) {
        return false;
      }
      if (!q) return true;
      return (
        item.label.toLowerCase().includes(q) ||
        item.spokenPhrase.toLowerCase().includes(q) ||
        item.howToSign.toLowerCase().includes(q) ||
        item.handConfiguration.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q)
      );
    });
  }, [search, selectedCategory, typeFilter, progress.favoriteIds]);

  const practiceFeedback = useMemo(() => {
    if (!practicingSign || trackedHands.length === 0) return null;
    const f = analyzeFingerStates(trackedHands[0].landmarks);
    const motion = analyzeTemporalMotion(practiceWindowRef.current);
    const preds = classifyGeometricSign(trackedHands, motion);
    const matchedPred = preds.find(
      (g) => g.label.toUpperCase() === practicingSign.label.toUpperCase()
    );
    const matched = Boolean(
      matchedPred && matchedPred.confidence >= practicingSign.confidenceThreshold
    );
    const handCountOk = trackedHands.length >= practicingSign.handsRequired;

    const fingerMatches = [
      { name: 'Thumb', target: practicingSign.svgPose.thumb, actual: f.thumb },
      { name: 'Index', target: practicingSign.svgPose.index, actual: f.index },
      { name: 'Middle', target: practicingSign.svgPose.middle, actual: f.middle },
      { name: 'Ring', target: practicingSign.svgPose.ring, actual: f.ring },
      { name: 'Pinky', target: practicingSign.svgPose.pinky, actual: f.pinky },
    ];

    return {
      matched,
      matchedConf: matchedPred?.confidence ?? 0,
      handCountOk,
      fingerMatches,
      motion,
      topGuess: preds[0]?.label ?? 'UNKNOWN SIGN',
    };
  }, [practicingSign, trackedHands]);

  useEffect(() => {
    if (
      practicingSign &&
      practiceFeedback?.matched &&
      lastRecordedPassRef.current !== `${practicingSign.id}_${testMode}`
    ) {
      lastRecordedPassRef.current = `${practicingSign.id}_${testMode}`;
      onRecordPractice(practicingSign.id, testMode);
    }
  }, [practicingSign, practiceFeedback?.matched, testMode, onRecordPractice]);

  const openPractice = (item: SignDictionaryItem, startInTest: boolean) => {
    lastRecordedPassRef.current = null;
    setTestMode(startInTest);
    setPracticingSign(item);
    onRecordPractice(item.id, false);
  };

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-4 border-b border-slate-200 pb-5 dark:border-slate-800 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            ISL Dictionary &amp; Learning Studio
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            {ISL_DICTIONARY.length} structured ISL &amp; baseline entries across all 13 categories ·{' '}
            <span className="font-mono font-semibold text-indigo-600 dark:text-indigo-400 tabular-nums">
              {progress.practicedIds.length} practiced · {progress.passedRecognitionTestIds.length} tests passed
            </span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search
              className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400"
              aria-hidden="true"
            />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search signs, handshapes..."
              className="w-60 rounded-lg border border-slate-200 bg-white py-2 pr-3 pl-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-white"
            />
          </div>

          <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-900">
            {(
              [
                { id: 'all', label: 'All' },
                { id: 'static', label: 'Static' },
                { id: 'dynamic', label: 'Dynamic' },
                { id: 'favorites', label: 'Favorites' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setTypeFilter(tab.id)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap ${
                  typeFilter === tab.id
                    ? 'bg-white text-slate-950 shadow-xs dark:bg-slate-800 dark:text-white'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* All 13 Category Filter Pills */}
      <div className="mb-6 flex flex-wrap items-center gap-1.5">
        {(['All', ...ISL_CATEGORIES] as Array<'All' | SignCategory>).map((cat) => (
          <button
            key={cat}
            type="button"
            onClick={() => setSelectedCategory(cat)}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
              selectedCategory === cat
                ? 'bg-slate-950 text-white dark:bg-indigo-500'
                : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300'
            }`}
          >
            {cat}
          </button>
        ))}
      </div>

      {/* Live Practice / Recognition Test Workbench */}
      {practicingSign && (
        <div className="mb-6 rounded-xl border border-indigo-200 bg-white p-5 dark:border-indigo-900/60 dark:bg-slate-900">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-3 dark:border-slate-800">
            <div>
              <div className="text-xs font-medium text-indigo-600 dark:text-indigo-400">
                {testMode ? 'Live Recognition Test' : 'Guided Sign Practice'} · {practicingSign.category} · {practicingSign.gestureType.toUpperCase()}
              </div>
              <h2 className="mt-0.5 font-display text-lg font-bold text-slate-950 dark:text-white">
                {practicingSign.label} — “{practicingSign.spokenPhrase}”
              </h2>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setTestMode((m) => !m)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${
                  testMode
                    ? 'border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300'
                    : 'border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                }`}
              >
                {testMode ? 'Recognition Test Active' : 'Switch to Recognition Test'}
              </button>
              <button
                type="button"
                onClick={() => setPracticingSign(null)}
                aria-label="Close practice panel"
                className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-5 lg:grid-cols-12">
            <div className="relative overflow-hidden rounded-lg border border-slate-200 bg-slate-950 aspect-video lg:col-span-6 dark:border-slate-800">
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
                <div className="absolute inset-0 flex flex-col items-center justify-center p-4 text-center">
                  <p className="text-xs text-slate-300">
                    Start webcam to practice or test “{practicingSign.label}”.
                  </p>
                  <button
                    type="button"
                    onClick={onStartCamera}
                    className="mt-3 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-500"
                  >
                    <Camera className="h-4 w-4" aria-hidden="true" />
                    <span>Start Camera</span>
                  </button>
                </div>
              )}
            </div>

            <div className="flex flex-col justify-between gap-4 lg:col-span-6">
              <div className="flex items-start gap-4">
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-2 dark:border-slate-800 dark:bg-slate-950">
                  <HandDiagramSvg pose={practicingSign.svgPose} size={88} />
                </div>
                <dl className="grid grid-cols-1 gap-1.5 text-xs">
                  <div>
                    <dt className="font-semibold text-slate-700 dark:text-slate-300">Hand Configuration</dt>
                    <dd className="text-slate-600 dark:text-slate-400">{practicingSign.handConfiguration}</dd>
                  </div>
                  <div>
                    <dt className="font-semibold text-slate-700 dark:text-slate-300">Movement Sequence</dt>
                    <dd className="text-slate-600 dark:text-slate-400">{practicingSign.movementSequence}</dd>
                  </div>
                  <div>
                    <dt className="font-semibold text-slate-700 dark:text-slate-300">Orientation &amp; Facial Cue</dt>
                    <dd className="text-slate-600 dark:text-slate-400">
                      {practicingSign.orientation} · Facial: {practicingSign.facialRequirement}
                    </dd>
                  </div>
                </dl>
              </div>

              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 dark:border-slate-800 dark:bg-slate-950">
                {practiceFeedback ? (
                  <>
                    <div className="flex items-center justify-between text-xs font-semibold">
                      <span
                        className={
                          practiceFeedback.matched
                            ? 'text-emerald-700 dark:text-emerald-400'
                            : 'text-slate-700 dark:text-slate-300'
                        }
                      >
                        {practiceFeedback.matched
                          ? `PASS — Matched "${practicingSign.label}" (${Math.round(practiceFeedback.matchedConf * 100)}%)`
                          : practiceFeedback.handCountOk
                            ? `Live reading: ${practiceFeedback.topGuess}`
                            : `Requires ${practicingSign.handsRequired} hands in frame`}
                      </span>
                      <span className="font-mono text-[11px] text-slate-500">
                        Motion: {practiceFeedback.motion.motionDirection}
                      </span>
                    </div>
                    <div className="mt-2.5 grid grid-cols-5 gap-1.5 text-center text-[11px]">
                      {practiceFeedback.fingerMatches.map((fm) => {
                        const ok = fm.target === fm.actual;
                        return (
                          <div
                            key={fm.name}
                            className={`rounded border py-1 font-medium ${
                              ok
                                ? 'border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300'
                                : 'border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-300'
                            }`}
                          >
                            <div>{fm.name}</div>
                            <div className="font-mono text-[10px]">
                              {fm.target ? 'Need UP' : 'Curl'}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </>
                ) : (
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Show your hand(s) to receive live finger-posture alignment &amp; pass/fail test evaluation.
                  </p>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    speakText(practicingSign.examplePhrase, {
                      voiceURI: settings.selectedVoiceURI,
                      language: settings.speechLanguage,
                      rate: settings.speechRate,
                      pitch: settings.speechPitch,
                      volume: settings.speechVolume,
                      isAutomatic: false,
                      interrupt: true,
                    })
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Hear “{practicingSign.examplePhrase}”</span>
                </button>
                <button
                  type="button"
                  onClick={() => onTrainSign(practicingSign.label)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-700"
                >
                  <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Train in Studio</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Cards */}
      {filtered.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-300 p-10 text-center text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
          No signs match your current category or search filter.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {filtered.map((item) => {
            const isFav = progress.favoriteIds.includes(item.id);
            const isPassed = progress.passedRecognitionTestIds.includes(item.id);
            return (
              <article
                key={item.id}
                className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"
              >
                <div>
                  <div className="flex items-center justify-between gap-2 text-xs text-slate-500 dark:text-slate-400">
                    <span className="truncate">
                      {item.category} · {item.gestureType} · {item.handsRequired === 2 ? '2H' : '1H'}
                    </span>
                    <div className="flex items-center gap-2 shrink-0">
                      <span
                        className={`inline-flex items-center gap-1 font-medium ${
                          item.geometricSupported
                            ? 'text-emerald-700 dark:text-emerald-400'
                            : 'text-amber-700 dark:text-amber-400'
                        }`}
                      >
                        {item.geometricSupported && <CheckCircle2 className="h-3.5 w-3.5" />}
                        <span>{VERIFICATION_LABEL[item.verificationStatus]}</span>
                      </span>
                      <button
                        type="button"
                        onClick={() => onToggleFavoriteSign(item.id)}
                        aria-label={isFav ? `Remove ${item.label} from favorites` : `Favorite ${item.label}`}
                        className={`rounded p-1 ${
                          isFav ? 'text-amber-500' : 'text-slate-400 hover:text-amber-500'
                        }`}
                      >
                        <Star className={`h-3.5 w-3.5 ${isFav ? 'fill-current' : ''}`} />
                      </button>
                    </div>
                  </div>

                  <div className="mt-2.5 flex items-start gap-3.5">
                    <div className="shrink-0 rounded-lg border border-slate-100 bg-slate-50 p-1.5 dark:border-slate-800 dark:bg-slate-950">
                      <HandDiagramSvg pose={item.svgPose} size={74} />
                    </div>
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <h3 className="font-display text-base font-bold text-slate-950 dark:text-white">
                          {item.label}
                        </h3>
                        {isPassed && (
                          <Award className="h-4 w-4 text-emerald-600" aria-label="Recognition test passed" />
                        )}
                      </div>
                      <div className="mt-0.5 text-xs font-medium text-indigo-600 dark:text-indigo-400">
                        “{item.spokenPhrase}” · Ex: {item.examplePhrase}
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                        {item.howToSign}
                      </p>
                    </div>
                  </div>

                  <div className="mt-3 space-y-1 border-t border-slate-100 pt-2.5 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <div>
                      <strong className="text-slate-700 dark:text-slate-300">Facial:</strong>{' '}
                      {item.facialRequirement} ·{' '}
                      <strong className="text-slate-700 dark:text-slate-300">Media:</strong>{' '}
                      {item.mediaStatus.replace(/_/g, ' ')}
                    </div>
                    <div>{item.islNote}</div>
                  </div>
                </div>

                <div className="mt-3.5 flex items-center justify-between gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() =>
                      speakText(item.spokenPhrase, {
                        voiceURI: settings.selectedVoiceURI,
                        language: settings.speechLanguage,
                        rate: settings.speechRate,
                        pitch: settings.speechPitch,
                        volume: settings.speechVolume,
                        isAutomatic: false,
                        interrupt: true,
                      })
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                  >
                    <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Speak</span>
                  </button>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => openPractice(item, false)}
                      className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    >
                      Practice
                    </button>
                    {item.geometricSupported && (
                      <button
                        type="button"
                        onClick={() => openPractice(item, true)}
                        className="rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 text-xs font-medium text-emerald-800 hover:bg-emerald-100 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300"
                      >
                        Test
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => onTrainSign(item.label)}
                      className="rounded-lg bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-slate-800 dark:bg-indigo-500 dark:hover:bg-indigo-600"
                    >
                      Train
                    </button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
