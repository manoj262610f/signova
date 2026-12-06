import { useMemo, useState } from 'react';
import { Camera, CheckCircle2, Database, RefreshCw, Sparkles } from 'lucide-react';
import {
  extractFeatureVector,
  FEATURE_VECTOR_LENGTH,
} from '../services/handFeatures';
import { saveTrainingSample } from '../services/storageService';
import type {
  AppSettings,
  FaceMetrics,
  HeadPoseMetrics,
  MouthMetrics,
  PipelineEvaluationState,
  SignCategory,
  TrackedHand,
  TrackingDiagnostics,
  TrainingSample,
  UpperBodyMetrics,
} from '../types/signova';

interface PracticeItem {
  id: string;
  label: string;
  spokenPhrase: string;
  badge: 'ISL Baseline' | 'CUSTOM Shortcut';
  category: SignCategory;
  summary: string;
  steps: string[];
  guideType:
    | 'wave'
    | 'hand_to_mouth'
    | 'index_to_lips'
    | 'flat_palm'
    | 'thumb_up'
    | 'closed_fist'
    | 'stop_palm'
    | 'help_two_hand';
  matchLabels: string[];
}

const PRACTICE_ITEMS: PracticeItem[] = [
  {
    id: 'prac_hello',
    label: 'HELLO',
    spokenPhrase: 'Hello',
    badge: 'ISL Baseline',
    category: 'Greetings',
    summary: 'Open upright palm with visible fingers waving horizontally side-to-side.',
    steps: [
      'Hold 1 open hand upright facing camera (all fingers extended).',
      'Wave hand smoothly left and right across at least 2 wave reversals.',
      'Optional: pair with a slight smile for combined greeting confirmation.',
    ],
    guideType: 'wave',
    matchLabels: ['HELLO', 'HELLO / HI'],
  },
  {
    id: 'prac_food',
    label: 'I WANT FOOD',
    spokenPhrase: 'I want food',
    badge: 'CUSTOM Shortcut',
    category: 'Food and drinks',
    summary: 'Configured bunched/eating hand shape brought toward your mouth and held briefly.',
    steps: [
      'Shape hand into bunched/pinched eating fingers (not an open 5-finger palm).',
      'Move hand steadily toward your mouth region inside the frame.',
      'Hold briefly near mouth so natural resting face touches are filtered out.',
    ],
    guideType: 'hand_to_mouth',
    matchLabels: ['I WANT FOOD', 'FOOD'],
  },
  {
    id: 'prac_quiet',
    label: 'PLEASE BE QUIET',
    spokenPhrase: 'Please be quiet',
    badge: 'CUSTOM Shortcut',
    category: 'Social communication',
    summary: 'Single upright index finger positioned steadily near lips.',
    steps: [
      'Extend only your index finger upright (curl other 4 digits).',
      'Bring index fingertip near lips without swinging quickly past face.',
      'Hold steady for ~0.55s until confirmed.',
    ],
    guideType: 'index_to_lips',
    matchLabels: ['PLEASE BE QUIET'],
  },
  {
    id: 'prac_thank_you',
    label: 'THANK YOU',
    spokenPhrase: 'Thank you',
    badge: 'ISL Baseline',
    category: 'Social communication',
    summary: 'Flat 4-finger upright palm with thumb tucked neatly across palm.',
    steps: [
      'Extend index, middle, ring, and pinky fingers flat together.',
      'Tuck thumb cleanly inward across palm.',
      'Hold steady facing forward until stability bar completes.',
    ],
    guideType: 'flat_palm',
    matchLabels: ['THANK YOU'],
  },
  {
    id: 'prac_yes',
    label: 'YES',
    spokenPhrase: 'Yes',
    badge: 'ISL Baseline',
    category: 'Everyday communication',
    summary: 'Thumb pointing straight upward with all four fingers curled cleanly into fist.',
    steps: [
      'Curl index, middle, ring, and pinky fingers into your palm.',
      'Point thumb straight upward.',
      'Hold steady until confirmed.',
    ],
    guideType: 'thumb_up',
    matchLabels: ['YES'],
  },
  {
    id: 'prac_no',
    label: 'NO',
    spokenPhrase: 'No',
    badge: 'ISL Baseline',
    category: 'Everyday communication',
    summary: 'Closed fist held steady with all five digits curled.',
    steps: [
      'Curl all four fingers and thumb into a steady closed fist.',
      'Keep wrist upright facing forward.',
      'Hold steady until confirmed.',
    ],
    guideType: 'closed_fist',
    matchLabels: ['NO'],
  },
  {
    id: 'prac_stop',
    label: 'STOP',
    spokenPhrase: 'Stop',
    badge: 'ISL Baseline',
    category: 'Common actions',
    summary: 'Stationary upright open palm with fingers compact together (no side-to-side wave).',
    steps: [
      'Hold all 5 digits upright facing camera.',
      'Keep fingers relatively close together (compact spread) and do NOT wave.',
      'Hold stationary until STOP locks in.',
    ],
    guideType: 'stop_palm',
    matchLabels: ['STOP'],
  },
  {
    id: 'prac_help',
    label: 'I NEED HELP',
    spokenPhrase: 'I need help',
    badge: 'ISL Baseline',
    category: 'Health and emergency',
    summary: 'Two-hand HELP: one closed fist resting against a flat supporting palm.',
    steps: [
      'Bring both hands clearly into the camera view.',
      'Make a flat open palm with one hand and a closed fist with the other.',
      'Rest the closed fist near the supporting palm and hold steady.',
    ],
    guideType: 'help_two_hand',
    matchLabels: ['HELP', 'I NEED HELP'],
  },
];

function AnimatedPracticeSvg({ guideType }: { guideType: PracticeItem['guideType'] }) {
  return (
    <svg
      viewBox="0 0 200 120"
      className="h-28 w-full rounded-lg border border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950"
      role="img"
      aria-label={`Animated gesture movement guide for ${guideType}`}
    >
      {/* Subtle face silhouette when relevant */}
      {(guideType === 'hand_to_mouth' || guideType === 'index_to_lips') && (
        <g stroke="currentColor" className="text-slate-300 dark:text-slate-700" fill="none" strokeWidth="2">
          <ellipse cx="100" cy="48" rx="22" ry="28" />
          <path d="M91 58 Q100 63 109 58" stroke="#F59E0B" strokeWidth="2.5" />
          <circle cx="92" cy="42" r="2" fill="currentColor" />
          <circle cx="108" cy="42" r="2" fill="currentColor" />
        </g>
      )}

      {guideType === 'wave' && (
        <g>
          <path
            d="M45 30 C75 18, 125 18, 155 30"
            fill="none"
            stroke="#6366F1"
            strokeWidth="2.5"
            strokeDasharray="4 4"
          />
          <g className="text-indigo-600 dark:text-indigo-400">
            <rect x="86" y="48" width="28" height="36" rx="8" fill="currentColor" opacity="0.22" stroke="currentColor" strokeWidth="2" />
            <line x1="90" y1="48" x2="88" y2="26" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
            <line x1="96" y1="48" x2="96" y2="22" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
            <line x1="104" y1="48" x2="104" y2="23" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
            <line x1="110" y1="48" x2="112" y2="29" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
            <animateTransform
              attributeName="transform"
              type="translate"
              values="-22 0; 22 0; -22 0"
              dur="1.6s"
              repeatCount="indefinite"
            />
          </g>
        </g>
      )}

      {guideType === 'hand_to_mouth' && (
        <g>
          <path d="M135 92 L106 64" stroke="#10B981" strokeWidth="2.5" strokeDasharray="4 3" />
          <g className="text-emerald-600 dark:text-emerald-400">
            <circle cx="100" cy="60" r="10" fill="currentColor" opacity="0.28" stroke="currentColor" strokeWidth="2" />
            <line x1="95" y1="53" x2="100" y2="48" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
            <line x1="105" y1="53" x2="100" y2="48" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
            <animateTransform
              attributeName="transform"
              type="translate"
              values="30 28; 0 0; 30 28"
              dur="1.8s"
              repeatCount="indefinite"
            />
          </g>
        </g>
      )}

      {guideType === 'index_to_lips' && (
        <g>
          <line x1="100" y1="74" x2="100" y2="57" stroke="#6366F1" strokeWidth="5" strokeLinecap="round">
            <animateTransform
              attributeName="transform"
              type="translate"
              values="0 16; 0 0; 0 16"
              dur="1.8s"
              repeatCount="indefinite"
            />
          </line>
          <rect x="89" y="74" width="22" height="22" rx="7" fill="#6366F1" opacity="0.25" stroke="#6366F1" strokeWidth="2">
            <animateTransform
              attributeName="transform"
              type="translate"
              values="0 16; 0 0; 0 16"
              dur="1.8s"
              repeatCount="indefinite"
            />
          </rect>
        </g>
      )}

      {(guideType === 'flat_palm' || guideType === 'stop_palm') && (
        <g className="text-indigo-600 dark:text-indigo-400">
          <rect x="86" y="48" width="28" height="40" rx="8" fill="currentColor" opacity="0.22" stroke="currentColor" strokeWidth="2" />
          <line x1="91" y1="48" x2="91" y2="23" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
          <line x1="97" y1="48" x2="97" y2="20" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
          <line x1="103" y1="48" x2="103" y2="22" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
          <line x1="109" y1="48" x2="109" y2="27" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
          {guideType === 'stop_palm' && (
            <line x1="86" y1="68" x2="73" y2="54" stroke="currentColor" strokeWidth="4" strokeLinecap="round" />
          )}
        </g>
      )}

      {guideType === 'thumb_up' && (
        <g className="text-emerald-600 dark:text-emerald-400">
          <rect x="84" y="54" width="32" height="32" rx="9" fill="currentColor" opacity="0.22" stroke="currentColor" strokeWidth="2" />
          <line x1="100" y1="54" x2="100" y2="26" stroke="currentColor" strokeWidth="6" strokeLinecap="round" />
        </g>
      )}

      {guideType === 'closed_fist' && (
        <g className="text-amber-600 dark:text-amber-400">
          <rect x="82" y="45" width="36" height="36" rx="12" fill="currentColor" opacity="0.24" stroke="currentColor" strokeWidth="2.5" />
          <line x1="86" y1="58" x2="114" y2="58" stroke="currentColor" strokeWidth="2" />
        </g>
      )}

      {guideType === 'help_two_hand' && (
        <g className="text-rose-600 dark:text-rose-400">
          <rect x="64" y="72" width="72" height="14" rx="7" fill="currentColor" opacity="0.22" stroke="currentColor" strokeWidth="2" />
          <rect x="84" y="38" width="32" height="30" rx="10" fill="currentColor" opacity="0.3" stroke="currentColor" strokeWidth="2" />
        </g>
      )}
    </svg>
  );
}

interface GesturePracticeStudioProps {
  attachVideoElement: (el: HTMLVideoElement | null) => void;
  attachCanvasElement: (el: HTMLCanvasElement | null) => void;
  cameraActive: boolean;
  onStartCamera: (deviceId?: string, facingMode?: 'user' | 'environment') => void;
  trackedHands: TrackedHand[];
  faceMetrics: FaceMetrics;
  headMetrics: HeadPoseMetrics;
  mouthMetrics: MouthMetrics;
  upperBodyMetrics: UpperBodyMetrics;
  diagnostics: TrackingDiagnostics;
  evaluation: PipelineEvaluationState;
  settings: AppSettings;
  onRefreshSamples: () => Promise<void>;
}

export function GesturePracticeStudio({
  attachVideoElement,
  attachCanvasElement,
  cameraActive,
  onStartCamera,
  trackedHands,
  faceMetrics,
  headMetrics,
  mouthMetrics,
  upperBodyMetrics,
  diagnostics,
  evaluation,
  settings,
  onRefreshSamples,
}: GesturePracticeStudioProps) {
  const [selectedId, setSelectedId] = useState<string>(PRACTICE_ITEMS[0].id);
  const [passedIds, setPassedIds] = useState<Record<string, boolean>>({});
  const [savingMsg, setSavingMsg] = useState<string | null>(null);

  const selected = useMemo(
    () => PRACTICE_ITEMS.find((p) => p.id === selectedId) ?? PRACTICE_ITEMS[0],
    [selectedId]
  );

  // Detect live pass strictly from real controller confirmation
  const activeLabel = evaluation.activePrediction?.label?.toUpperCase() ?? '';
  const committedLabel = evaluation.lastCommittedSign?.label?.toUpperCase() ?? '';
  const isTargetConfirmedNow =
    (evaluation.status === 'confirmed' || evaluation.status === 'cooldown') &&
    (selected.matchLabels.includes(committedLabel) || selected.matchLabels.includes(activeLabel));

  const isPassed = Boolean(passedIds[selected.id] || isTargetConfirmedNow);

  const coachingFeedback = useMemo(() => {
    if (!cameraActive) {
      return 'Start your camera to receive live landmark & movement validation.';
    }
    if (isPassed) {
      return `Practice Passed — ${selected.label} confirmed cleanly by the recognition controller.`;
    }
    const seq = evaluation.handSequence;
    if (trackedHands.length === 0) {
      return 'Show your hand clearly inside the camera frame.';
    }
    if (selected.id === 'prac_hello') {
      if (seq.waveCycles < settings.waveCyclesRequired) {
        return `Hand detected (${seq.handShape}). Wave smoothly left and right (${seq.waveCycles}/${settings.waveCyclesRequired} cycles).`;
      }
      return 'Hold upright open fingers steady during your wave so cycles count cleanly.';
    }
    if (selected.id === 'prac_food') {
      if (!seq.eatingShapeDetected) {
        return `Current shape: ${seq.handShape}. Bunch/pinch fingers together (avoid 4/5 wide open fingers).`;
      }
      if (seq.faceDistanceRatio !== null && seq.faceDistanceRatio > 0.42) {
        return 'Eating shape detected — bring hand closer to your mouth and pause briefly.';
      }
      return 'Hold hand near mouth briefly to confirm.';
    }
    if (selected.id === 'prac_quiet') {
      if (!seq.shushIndexPose) {
        return `Current shape: ${seq.handShape}. Extend only 1 upright index finger.`;
      }
      if (seq.faceProximity !== 'near_lips' && seq.faceProximity !== 'near_mouth') {
        return 'Index finger detected — move fingertip steadily close to your lips.';
      }
      return 'Hold steady near lips for ~0.5s.';
    }
    if (selected.id === 'prac_help' && trackedHands.length < 2) {
      return 'Only 1 hand detected — show both hands (closed fist resting on flat supporting palm).';
    }
    if (evaluation.activePrediction) {
      if (selected.matchLabels.includes(evaluation.activePrediction.label.toUpperCase())) {
        return `Hold ${selected.label} steady (${evaluation.stabilityProgress}% confirmed)...`;
      }
      return `Currently recognizing ${evaluation.activePrediction.label}. Adjust finger shape toward ${selected.label}.`;
    }
    return `Detected ${seq.handShape} (${seq.movementDirection.replace(/_/g, ' ')}). Follow the movement guide above.`;
  }, [
    cameraActive,
    isPassed,
    selected,
    evaluation,
    trackedHands.length,
    settings.waveCyclesRequired,
  ]);

  const handleMarkPassedIfActive = () => {
    if (isTargetConfirmedNow) {
      setPassedIds((prev) => ({ ...prev, [selected.id]: true }));
    }
  };

  const handleRecordSample = async () => {
    if (trackedHands.length === 0 && !faceMetrics.detected) {
      setSavingMsg('No live hand or face landmarks to save.');
      return;
    }
    const vec = extractFeatureVector(trackedHands, undefined, {
      face: faceMetrics,
      head: headMetrics,
      mouth: mouthMetrics,
      upperBody: upperBodyMetrics,
    });
    if (!vec || vec.length !== FEATURE_VECTOR_LENGTH) {
      setSavingMsg('Unable to extract normalized 107-dim feature vector from current frame.');
      return;
    }

    const sample: TrainingSample = {
      id: `prac_${selected.id}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      label: selected.label,
      spokenPhrase: selected.spokenPhrase,
      category: selected.category,
      channel: trackedHands.length >= 2 ? 'two_hand' : 'hand',
      gestureType: selected.id === 'prac_hello' || selected.id === 'prac_food' ? 'dynamic' : 'static',
      features: vec,
      landmarks: trackedHands[0]?.landmarks ?? [],
      createdAt: Date.now(),
    };
    await saveTrainingSample(sample);
    await onRefreshSamples();
    setSavingMsg(`Saved 107-dim sample for "${selected.label}" to IndexedDB.`);
    window.setTimeout(() => setSavingMsg(null), 2600);
  };

  const isPortraitStream = diagnostics.cameraOrientation === 'portrait';

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-5 flex flex-col gap-3 border-b border-slate-200 pb-4 dark:border-slate-800 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            GESTURE PRACTICE STUDIO
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Animated movement guides, real-time incomplete-gesture coaching, and local sample recording across 8 core communication gestures.
          </p>
        </div>
        <div className="font-mono text-xs text-slate-600 dark:text-slate-300 tabular-nums">
          Passed: {Object.keys(passedIds).length}/{PRACTICE_ITEMS.length}
        </div>
      </div>

      {/* 8-Gesture Selector Strip */}
      <div className="mb-5 grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
        {PRACTICE_ITEMS.map((item) => {
          const active = item.id === selected.id;
          const passed = Boolean(passedIds[item.id]);
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setSelectedId(item.id)}
              className={`flex min-h-[48px] flex-col items-start justify-between rounded-xl border p-2.5 text-left transition-colors ${
                active
                  ? 'border-indigo-600 bg-indigo-50 dark:border-indigo-500 dark:bg-indigo-950/50'
                  : 'border-slate-200 bg-white hover:bg-slate-50 dark:border-slate-800 dark:bg-slate-900 dark:hover:bg-slate-800'
              }`}
            >
              <div className="flex w-full items-center justify-between gap-1">
                <span className="truncate text-xs font-bold text-slate-950 dark:text-white">
                  {item.label}
                </span>
                {passed && (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" />
                )}
              </div>
              <span className="mt-1 text-[10px] font-medium text-slate-500 dark:text-slate-400">
                {item.badge}
              </span>
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Live Camera Practice Feed */}
        <div className="flex flex-col gap-4 lg:col-span-7">
          <div
            className={`relative overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-800 ${
              isPortraitStream ? 'aspect-[3/4] sm:aspect-video' : 'aspect-video'
            }`}
          >
            <video
              ref={attachVideoElement}
              playsInline
              muted
              className={`h-full w-full object-contain ${
                settings.mirrored ? '-scale-x-100' : ''
              } ${cameraActive ? 'opacity-100' : 'opacity-0 pointer-events-none'}`}
            />
            <canvas
              ref={attachCanvasElement}
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
            />

            {!cameraActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                <p className="text-sm font-medium text-white">
                  Start camera to practice {selected.label} with live validation
                </p>
                <div className="mt-4 flex flex-wrap justify-center gap-2">
                  <button
                    type="button"
                    onClick={() => onStartCamera(undefined, 'user')}
                    className="inline-flex min-h-[44px] items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500"
                  >
                    <Camera className="h-4 w-4" aria-hidden="true" />
                    <span>Start Front Camera</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onStartCamera(undefined, 'environment')}
                    className="inline-flex min-h-[44px] items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm font-medium text-slate-200 hover:bg-slate-800"
                  >
                    <RefreshCw className="h-4 w-4" aria-hidden="true" />
                    <span>Use Back Camera</span>
                  </button>
                </div>
              </div>
            )}

            {cameraActive && (
              <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-slate-950/95 via-slate-950/65 to-transparent px-4 pt-8 pb-3 text-white">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span>
                    Candidate:{' '}
                    <strong>{evaluation.activePrediction?.label ?? 'None'}</strong>
                    {evaluation.activePrediction
                      ? ` (${Math.round(evaluation.activePrediction.confidence * 100)}%)`
                      : ''}
                  </span>
                  <span className="font-mono tabular-nums">
                    {diagnostics.fps} fps · {evaluation.handSequence.movementDirection}
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* Live Coaching Feedback */}
          <div
            className={`rounded-xl border px-4 py-3 text-xs ${
              isPassed
                ? 'border-emerald-300 bg-emerald-50 text-emerald-950 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-200'
                : 'border-slate-200 bg-white text-slate-800 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-200'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-medium">
                {isPassed ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
                ) : (
                  <Sparkles className="h-4 w-4 shrink-0 text-indigo-600 dark:text-indigo-400" />
                )}
                <span>{coachingFeedback}</span>
              </div>
              {isTargetConfirmedNow && !passedIds[selected.id] && (
                <button
                  type="button"
                  onClick={handleMarkPassedIfActive}
                  className="rounded-md bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white"
                >
                  Save Passed Badge
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Right: Guide, SVG Animation & Sample Recorder */}
        <div className="flex flex-col gap-4 lg:col-span-5">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-display text-lg font-bold text-slate-950 dark:text-white">
                {selected.label}
              </h2>
              <span
                className={`text-xs font-semibold ${
                  selected.badge === 'CUSTOM Shortcut'
                    ? 'text-amber-700 dark:text-amber-400'
                    : 'text-emerald-700 dark:text-emerald-400'
                }`}
              >
                {selected.badge}
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">{selected.summary}</p>

            <div className="mt-4">
              <AnimatedPracticeSvg guideType={selected.guideType} />
            </div>

            <ol className="mt-4 space-y-2 text-xs text-slate-700 dark:text-slate-300">
              {selected.steps.map((step, idx) => (
                <li key={idx} className="flex gap-2">
                  <span className="font-mono font-bold text-indigo-600 dark:text-indigo-400">
                    {idx + 1}.
                  </span>
                  <span>{step}</span>
                </li>
              ))}
            </ol>

            <div className="mt-5 border-t border-slate-100 pt-4 dark:border-slate-800">
              <button
                type="button"
                disabled={!cameraActive || (trackedHands.length === 0 && !faceMetrics.detected)}
                onClick={handleRecordSample}
                className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-lg bg-slate-900 px-4 py-2.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-45 dark:bg-indigo-600 dark:hover:bg-indigo-500"
              >
                <Database className="h-4 w-4" aria-hidden="true" />
                <span>Record Real Sample to Train Studio ({selected.label})</span>
              </button>
              {savingMsg && (
                <p className="mt-2 text-center text-xs font-medium text-emerald-700 dark:text-emerald-400">
                  {savingMsg}
                </p>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
