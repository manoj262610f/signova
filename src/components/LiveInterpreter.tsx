import { useState } from 'react';
import {
  AlertTriangle,
  Camera,
  Check,
  Copy,
  Delete,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Mic,
  MicOff,
  Pause,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Send,
  Square,
  Volume2,
  X,
} from 'lucide-react';
import { EMERGENCY_PHRASES } from '../data/islDictionary';
import type { CameraDevice } from '../hooks/useHandTracker';
import { analyzeFingerStates, SYNTHETIC_POSE_PRESETS } from '../services/handFeatures';
import { neuralClassifier } from '../services/neuralClassifier';
import {
  createPartnerSpeechRecognition,
  isSpeechRecognitionSupported,
  type SpeechRecognitionLike,
  type SpeechSnapshot,
  type VoiceOption,
} from '../services/speechService';
import { SmartFaceExpressionsPanel, SmartGesturePanel } from './SmartPanels';
import type {
  AppSettings,
  ChannelSwitches,
  ConversationEntry,
  FaceMetrics,
  FavoritePhrase,
  HeadPoseMetrics,
  MouthMetrics,
  NavModule,
  PipelineEvaluationState,
  RecognitionPrediction,
  SmartExpressionItem,
  SpeechEngineState,
  TrackedHand,
  TrackingDiagnostics,
  TrainedModelMeta,
  UpperBodyMetrics,
} from '../types/signova';

interface LiveInterpreterProps {
  attachVideoElement: (el: HTMLVideoElement | null) => void;
  attachCanvasElement: (el: HTMLCanvasElement | null) => void;
  cameraActive: boolean;
  cameraError: string | null;
  trackerError: string | null;
  devices: CameraDevice[];
  selectedDeviceId: string;
  onSelectDevice: (id: string) => void;
  trackedHands: TrackedHand[];
  faceMetrics: FaceMetrics;
  headMetrics: HeadPoseMetrics;
  mouthMetrics: MouthMetrics;
  upperBodyMetrics: UpperBodyMetrics;
  diagnostics: TrackingDiagnostics;
  smartExpressions: SmartExpressionItem[];
  testBenchPresetId: string | null;
  onStartCamera: (deviceId?: string, facingMode?: 'user' | 'environment') => void;
  onActivateTestBench: (presetId: string | null) => void;
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
  voices: VoiceOption[];
  modelMeta: TrainedModelMeta | null;
  favorites: FavoritePhrase[];
  recentEntries: ConversationEntry[];
  onAddTranscriptEntry: (entry: Omit<ConversationEntry, 'id' | 'timestamp'>) => void;
  onNavigate: (mod: NavModule) => void;
  evaluation: PipelineEvaluationState;
  autoCommitPaused: boolean;
  onToggleAutoCommitPaused: () => void;
  sentenceTokens: string[];
  translatedSentence: string;
  onSetManualText: (text: string | null) => void;
  recentSigns: RecognitionPrediction[];
  speechSnapshot: SpeechSnapshot;
  onCommitSignNow: (pred: RecognitionPrediction) => void;
  onConfirmPending: (pred: RecognitionPrediction) => void;
  onResolveConflict: (pred: RecognitionPrediction) => void;
  onAddCustomWord: (word: string) => void;
  onUndoToken: () => void;
  onDeleteTokenAt: (idx: number) => void;
  onClearSentence: () => void;
  onEnableAudio: () => void;
  onSpeakSentence: () => void;
  onRepeatLastPhrase: () => void;
  onPauseSpeech: () => void;
  onResumeSpeech: () => void;
  onStopSpeech: () => void;
  onSpeakQuickPhrase: (text: string, source?: ConversationEntry['channel'], gloss?: string) => void;
  onSaveSentenceOnly: () => void;
}

export const SPEECH_STATUS_TEXT: Record<SpeechEngineState, string> = {
  audio_not_enabled: 'AUDIO NOT ENABLED (CLICK ENABLE AUDIO)',
  voice_loading: 'LOADING SYSTEM VOICES',
  ready: 'VOICE READY',
  speaking: 'SPEAKING',
  paused: 'PAUSED',
  completed: 'SPOKEN (COMPLETED)',
  interrupted: 'STOPPED / INTERRUPTED',
  error: 'SPEECH ENGINE ERROR',
  voice_unavailable: 'SPEECH API UNAVAILABLE',
};

const CHANNEL_TOGGLES: Array<{ key: keyof ChannelSwitches; label: string }> = [
  { key: 'hand', label: '1-Hand' },
  { key: 'twoHand', label: '2-Hand' },
  { key: 'face', label: 'Face' },
  { key: 'head', label: 'Head' },
  { key: 'mouth', label: 'Mouth' },
  { key: 'pose', label: 'Upper Body' },
  { key: 'fusion', label: 'Fusion' },
];

export function LiveInterpreter({
  attachVideoElement,
  attachCanvasElement,
  cameraActive,
  cameraError,
  trackerError,
  devices,
  selectedDeviceId,
  onSelectDevice,
  trackedHands,
  faceMetrics,
  headMetrics,
  mouthMetrics,
  upperBodyMetrics,
  diagnostics,
  smartExpressions,
  testBenchPresetId,
  onStartCamera,
  onActivateTestBench,
  settings,
  onUpdateSettings,
  voices,
  modelMeta,
  favorites,
  recentEntries,
  onAddTranscriptEntry,
  onNavigate,
  evaluation,
  autoCommitPaused,
  onToggleAutoCommitPaused,
  sentenceTokens,
  translatedSentence,
  onSetManualText,
  recentSigns,
  speechSnapshot,
  onCommitSignNow,
  onConfirmPending,
  onResolveConflict,
  onAddCustomWord,
  onUndoToken,
  onDeleteTokenAt,
  onClearSentence,
  onEnableAudio,
  onSpeakSentence,
  onRepeatLastPhrase,
  onPauseSpeech,
  onResumeSpeech,
  onStopSpeech,
  onSpeakQuickPhrase,
  onSaveSentenceOnly,
}: LiveInterpreterProps) {
  const [customWordInput, setCustomWordInput] = useState('');
  const [copied, setCopied] = useState(false);
  const [partnerInput, setPartnerInput] = useState('');
  const [isDictating, setIsDictating] = useState(false);

  const neuralReady = neuralClassifier.isTrained() && Boolean(modelMeta);
  const activePred = evaluation.activePrediction;
  const fingerSummary =
    trackedHands.length > 0 ? analyzeFingerStates(trackedHands[0].landmarks) : null;

  const toggleChannel = (key: keyof ChannelSwitches) => {
    onUpdateSettings({
      channels: {
        ...settings.channels,
        [key]: !settings.channels[key],
      },
    });
  };

  const handleCopy = async () => {
    if (!translatedSentence.trim()) return;
    await navigator.clipboard.writeText(translatedSentence);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  };

  const handleAddCustomWordSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!customWordInput.trim()) return;
    onAddCustomWord(customWordInput.trim());
    setCustomWordInput('');
  };

  const handlePartnerSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!partnerInput.trim()) return;
    onAddTranscriptEntry({
      speaker: 'partner',
      text: partnerInput.trim(),
      spoken: false,
      channel: 'text',
    });
    setPartnerInput('');
  };

  const handleToggleDictation = () => {
    const rec: SpeechRecognitionLike | null = createPartnerSpeechRecognition(
      settings.speechLanguage
    );
    if (!rec) return;
    setIsDictating(true);
    rec.onresult = (ev) => {
      let transcript = '';
      for (let i = 0; i < ev.results.length; i++) {
        transcript += ev.results[i][0]?.transcript ?? '';
      }
      setPartnerInput(transcript);
    };
    rec.onerror = () => setIsDictating(false);
    rec.onend = () => setIsDictating(false);
    rec.start();
  };

  const statusHeadline = (() => {
    if (testBenchPresetId && !cameraActive) {
      return `POSE TEST BENCH (SIMULATED) · ${activePred ? activePred.label : 'UNKNOWN SIGN'}`;
    }
    switch (evaluation.status) {
      case 'no_hand':
        return 'Waiting for hand, head, face, or mouth gesture';
      case 'unknown_sign':
        return 'UNKNOWN SIGN — posture does not match a validated sign or custom rule';
      case 'below_threshold':
        return `Below confidence threshold (${Math.round((activePred?.confidence ?? 0) * 100)}% < ${Math.round(settings.confidenceThreshold * 100)}%)`;
      case 'awaiting_confirmation':
        return `Awaiting visual confirmation: ${evaluation.pendingConfirmation?.label ?? ''}`;
      case 'conflict_resolution':
        return 'Simultaneous channel conflict — confirm intended message';
      case 'stabilizing':
        return `Stabilizing ${activePred?.label ?? ''} (${evaluation.stableFrames}/${evaluation.requiredFrames} frames)`;
      case 'confirmed':
        return `Confirmed: ${activePred?.label ?? ''}`;
      case 'cooldown':
        return `Committed · Hold cooldown (${evaluation.cooldownRemainingMs}ms)`;
    }
  })();

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      {/* Header & Engine Mode Selector */}
      <div className="mb-5 flex flex-col gap-4 border-b border-slate-200 pb-4 dark:border-slate-800 xl:flex-row xl:items-end xl:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 sm:text-3xl dark:text-white text-balance">
            Your Hands Speak. AI Gives Them a Voice.
          </h1>
          <div className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-slate-600 dark:text-slate-400">
            <span className="font-medium text-slate-900 dark:text-slate-200">
              {cameraActive
                ? `Webcam Active · ${diagnostics.resolution} · ${diagnostics.fps} fps`
                : testBenchPresetId
                  ? 'Pose Test Bench (Simulated Input)'
                  : 'Camera Standby'}
            </span>
            <span aria-hidden="true">·</span>
            <span className="tabular-nums">
              {diagnostics.handsDetected} hands ({diagnostics.landmarkCount} pts) ·{' '}
              {diagnostics.faceDetected ? `Face ${diagnostics.faceLandmarkCount} pts` : 'Face standby'} ·{' '}
              {diagnostics.poseDetected ? `Pose ${diagnostics.poseLandmarkCount} pts` : 'Pose standby'}
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-medium text-indigo-600 dark:text-indigo-400">
              {SPEECH_STATUS_TEXT[speechSnapshot.state]}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!speechSnapshot.audioUnlocked && (
            <button
              type="button"
              onClick={onEnableAudio}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3.5 py-1.5 text-xs font-semibold text-white whitespace-nowrap hover:bg-amber-700"
            >
              <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Enable Audio</span>
            </button>
          )}

          <div
            role="group"
            aria-label="Recognition engine mode"
            className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-900"
          >
            {(
              [
                { id: 'hybrid', label: 'Hybrid' },
                { id: 'geometric', label: 'Baseline Rules' },
                { id: 'neural', label: 'Custom TF.js' },
              ] as const
            ).map((mode) => (
              <button
                key={mode.id}
                type="button"
                onClick={() => onUpdateSettings({ engineMode: mode.id })}
                className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors ${
                  settings.engineMode === mode.id
                    ? 'bg-white text-slate-950 shadow-xs dark:bg-slate-800 dark:text-white'
                    : 'text-slate-600 hover:text-slate-950 dark:text-slate-400 dark:hover:text-white'
                }`}
              >
                {mode.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Audio Unlock Banner */}
      {speechSnapshot.state === 'audio_not_enabled' && (
        <div className="mb-4 flex flex-col gap-3 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-950 sm:flex-row sm:items-center sm:justify-between dark:border-amber-800/70 dark:bg-amber-950/30 dark:text-amber-200">
          <div>
            <span className="font-semibold">AUDIO NOT ENABLED:</span>{' '}
            Browsers block automatic spoken voice until you interact once. Click Enable Audio so confirmed gestures speak automatically.
          </div>
          <button
            type="button"
            onClick={onEnableAudio}
            className="rounded-lg bg-amber-900 px-3.5 py-1.5 text-xs font-semibold text-white whitespace-nowrap shrink-0 hover:bg-amber-800 dark:bg-amber-500 dark:text-slate-950"
          >
            Enable Audio Now
          </button>
        </div>
      )}

      {/* Untrained Neural Warning */}
      {settings.engineMode === 'neural' && !neuralReady && (
        <div className="mb-4 flex flex-col gap-3 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-950 sm:flex-row sm:items-center sm:justify-between dark:border-amber-800/70 dark:bg-amber-950/30 dark:text-amber-200">
          <div>
            <span className="font-semibold">Custom TF.js Model Status: NOT TRAINED.</span>{' '}
            Collect real multimodal samples in Train Studio before using pure neural mode, or switch to Hybrid / Baseline Rules.
          </div>
          <button
            type="button"
            onClick={() => onNavigate('train')}
            className="rounded-lg bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white whitespace-nowrap shrink-0"
          >
            Open Train Studio
          </button>
        </div>
      )}

      {/* Visual Confirmation or Conflict Resolution Prompt */}
      {evaluation.status === 'awaiting_confirmation' && evaluation.pendingConfirmation && (
        <div className="mb-4 flex flex-col gap-3 rounded-xl border border-indigo-300 bg-indigo-50 px-4 py-3 text-xs text-indigo-950 sm:flex-row sm:items-center sm:justify-between dark:border-indigo-800 dark:bg-indigo-950/50 dark:text-indigo-100">
          <div>
            <span className="font-semibold">Confirm Gesture Candidate:</span>{' '}
            {evaluation.pendingConfirmation.label} (“{evaluation.pendingConfirmation.spokenText}”) ·{' '}
            {Math.round(evaluation.pendingConfirmation.confidence * 100)}% via{' '}
            {evaluation.pendingConfirmation.channel}
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => onConfirmPending(evaluation.pendingConfirmation!)}
              className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 font-semibold text-white hover:bg-indigo-700"
            >
              <Check className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Confirm &amp; Speak</span>
            </button>
            <button
              type="button"
              onClick={onClearSentence}
              className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-white px-2.5 py-1.5 font-medium text-slate-700 dark:border-indigo-800 dark:bg-slate-900 dark:text-slate-200"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Ignore</span>
            </button>
          </div>
        </div>
      )}

      {evaluation.status === 'conflict_resolution' && evaluation.conflictCandidates.length >= 2 && (
        <div className="mb-4 flex flex-col gap-3 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-950 sm:flex-row sm:items-center sm:justify-between dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-100">
          <div>
            <span className="font-semibold">Simultaneous Multimodal Conflict:</span>{' '}
            Multiple unrelated channels fired together. Choose which message to confirm:
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {evaluation.conflictCandidates.map((cand) => (
              <button
                key={cand.id}
                type="button"
                onClick={() => onResolveConflict(cand)}
                className="rounded-lg bg-slate-900 px-3 py-1.5 font-semibold text-white hover:bg-slate-800 dark:bg-indigo-500"
              >
                {cand.label} ({cand.channel})
              </button>
            ))}
          </div>
        </div>
      )}

      {/* 5-Stage Recognition Pipeline Strip */}
      <div className="mb-5 grid grid-cols-2 gap-2 rounded-xl border border-slate-200 bg-white p-3 text-xs sm:grid-cols-5 dark:border-slate-800 dark:bg-slate-900">
        {[
          {
            step: '1. Landmarks',
            active: evaluation.stages.landmarkDetected,
            val: evaluation.stages.landmarkDetected ? 'Detected' : 'Waiting',
          },
          {
            step: '2. Movement',
            active: evaluation.stages.movementDetected,
            val: evaluation.stages.movementDetected ? 'Active Motion' : 'Stationary',
          },
          {
            step: '3. Candidate',
            active: Boolean(evaluation.stages.candidateGesture),
            val: evaluation.stages.candidateGesture ?? '—',
          },
          {
            step: '4. Confirmed',
            active: Boolean(evaluation.stages.confirmedGesture),
            val: evaluation.stages.confirmedGesture ?? '—',
          },
          {
            step: '5. Translated',
            active: Boolean(translatedSentence || evaluation.stages.translatedPhrase),
            val: translatedSentence || evaluation.stages.translatedPhrase || '—',
          },
        ].map((st) => (
          <div
            key={st.step}
            className={`rounded-lg border px-3 py-2 ${
              st.active
                ? 'border-indigo-200 bg-indigo-50/70 dark:border-indigo-900/60 dark:bg-indigo-950/30'
                : 'border-slate-100 bg-slate-50 dark:border-slate-800 dark:bg-slate-950'
            }`}
          >
            <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              {st.step}
            </div>
            <div className="mt-0.5 font-semibold text-slate-950 truncate dark:text-white">
              {st.val}
            </div>
          </div>
        ))}
      </div>

      {/* MAIN WORKSPACE */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* LEFT PANEL */}
        <div className="flex flex-col gap-4 lg:col-span-7">
          <div
            className={`relative overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-800 ${
              diagnostics.cameraOrientation === 'portrait'
                ? 'aspect-[3/4] sm:aspect-video'
                : 'aspect-video'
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

            <div className="pointer-events-none absolute top-3 left-3 flex flex-wrap items-center gap-2 rounded-md bg-slate-950/80 px-2.5 py-1 text-xs font-medium text-slate-100">
              <span>
                {cameraActive
                  ? `Multimodal Live · ${diagnostics.fps} fps · ${diagnostics.inferenceTimeMs} ms`
                  : testBenchPresetId
                    ? 'Pose Test Bench (Simulated — Not Live Camera)'
                    : 'Camera Off'}
              </span>
              {cameraActive && diagnostics.lightingStatus === 'low_light' && (
                <span className="text-amber-300">· Low Light</span>
              )}
              {cameraActive && diagnostics.lightingStatus === 'overexposed' && (
                <span className="text-amber-300">· Overexposed</span>
              )}
            </div>

            {!cameraActive && !testBenchPresetId && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                {diagnostics.mediapipeStatus === 'initializing' ? (
                  <p className="text-sm font-medium text-slate-200">
                    Loading local MediaPipe Hand, Face &amp; Pose WASM runtimes...
                  </p>
                ) : (
                  <>
                    <h2 className="font-display text-lg font-semibold text-white">
                      Start Webcam for Multimodal Recognition
                    </h2>
                    <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-300">
                      Recognizes 1-hand &amp; 2-hand signs, head YES/NO tilts, sustained smile, and configurable mouth shortcuts 100% locally.
                    </p>
                    {(cameraError || trackerError) && (
                      <p className="mt-3 max-w-md rounded-lg border border-rose-500/40 bg-rose-950/70 px-3 py-2 text-xs text-rose-200">
                        {cameraError || trackerError}
                      </p>
                    )}
                    <div className="mt-4 flex flex-wrap items-center justify-center gap-3">
                      <button
                        type="button"
                        onClick={() => onStartCamera()}
                        className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500"
                      >
                        <Camera className="h-4 w-4" aria-hidden="true" />
                        <span>Start Webcam</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onActivateTestBench('preset_namaste')}
                        className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm font-medium text-slate-200 hover:bg-slate-800"
                      >
                        Open Pose Test Bench
                      </button>
                    </div>
                  </>
                )}
              </div>
            )}

            {(cameraActive || testBenchPresetId) && (
              <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-slate-950/95 via-slate-950/70 to-transparent px-4 pt-10 pb-3.5">
                <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
                  <div>
                    <div className="text-xs font-medium text-slate-300">{statusHeadline}</div>
                    <div className="mt-0.5 flex items-baseline gap-3">
                      <span className="font-display text-2xl font-bold tracking-tight text-white">
                        {evaluation.status === 'unknown_sign'
                          ? 'UNKNOWN SIGN'
                          : activePred
                            ? activePred.label
                            : '—'}
                      </span>
                      {activePred && evaluation.status !== 'unknown_sign' && (
                        <span className="text-sm text-indigo-300">
                          “{activePred.spokenText}”
                        </span>
                      )}
                    </div>
                  </div>

                  {activePred &&
                    evaluation.status === 'stabilizing' &&
                    !autoCommitPaused && (
                      <div className="w-full sm:w-48">
                        <div className="mb-1 flex items-center justify-between text-[11px] font-medium text-slate-200 tabular-nums">
                          <span>Confirming ({evaluation.stableFrames}/{evaluation.requiredFrames})</span>
                          <span>{evaluation.stabilityProgress}%</span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className="h-full bg-emerald-400 transition-[width] duration-75"
                            style={{ width: `${evaluation.stabilityProgress}%` }}
                          />
                        </div>
                      </div>
                    )}
                </div>
              </div>
            )}
          </div>

          {/* Camera, Overlay & Multimodal Channel Toggles */}
          <div className="space-y-2.5 rounded-xl border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                {devices.length > 1 && (
                  <select
                    aria-label="Select camera device"
                    value={selectedDeviceId}
                    onChange={(e) => {
                      onSelectDevice(e.target.value);
                      if (cameraActive) onStartCamera(e.target.value);
                    }}
                    className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                  >
                    {devices.map((d) => (
                      <option key={d.deviceId} value={d.deviceId}>
                        {d.label}
                      </option>
                    ))}
                  </select>
                )}

                <button
                  type="button"
                  onClick={() => {
                    const nextFacing =
                      settings.preferredFacingMode === 'user' ? 'environment' : 'user';
                    onUpdateSettings({ preferredFacingMode: nextFacing });
                    if (cameraActive) onStartCamera(undefined, nextFacing);
                  }}
                  className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>
                    {settings.preferredFacingMode === 'user' ? 'Front Cam' : 'Back Cam'}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => onUpdateSettings({ mirrored: !settings.mirrored })}
                  className={`inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
                    settings.mirrored
                      ? 'border-indigo-200 bg-indigo-50 text-indigo-700 dark:border-indigo-800 dark:bg-indigo-950/60 dark:text-indigo-300'
                      : 'border-slate-200 bg-white text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  <FlipHorizontal2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Mirror</span>
                </button>

                <button
                  type="button"
                  onClick={() => onUpdateSettings({ showSkeleton: !settings.showSkeleton })}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
                    settings.showSkeleton
                      ? 'border-indigo-200 bg-indigo-50 text-indigo-700 dark:border-indigo-800 dark:bg-indigo-950/60 dark:text-indigo-300'
                      : 'border-slate-200 bg-white text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  {settings.showSkeleton ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                  <span>Hands</span>
                </button>

                <button
                  type="button"
                  onClick={() => onUpdateSettings({ showFaceOverlay: !settings.showFaceOverlay })}
                  className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
                    settings.showFaceOverlay
                      ? 'border-indigo-200 bg-indigo-50 text-indigo-700 dark:border-indigo-800 dark:bg-indigo-950/60 dark:text-indigo-300'
                      : 'border-slate-200 bg-white text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  Face Overlay
                </button>

                <button
                  type="button"
                  onClick={() => onUpdateSettings({ showPoseOverlay: !settings.showPoseOverlay })}
                  className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
                    settings.showPoseOverlay
                      ? 'border-indigo-200 bg-indigo-50 text-indigo-700 dark:border-indigo-800 dark:bg-indigo-950/60 dark:text-indigo-300'
                      : 'border-slate-200 bg-white text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  Body Pose
                </button>

                <button
                  type="button"
                  onClick={onToggleAutoCommitPaused}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
                    autoCommitPaused
                      ? 'border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-800 dark:bg-amber-950/60 dark:text-amber-300'
                      : 'border-slate-200 bg-white text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  {autoCommitPaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
                  <span>{autoCommitPaused ? 'Resume Auto-Commit' : 'Pause Auto-Commit'}</span>
                </button>
              </div>

              {activePred && (
                <button
                  type="button"
                  onClick={() => onCommitSignNow(activePred)}
                  className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 dark:bg-slate-100 dark:text-slate-900"
                >
                  Commit “{activePred.label}”
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-100 pt-2.5 text-xs dark:border-slate-800">
              <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400 mr-1">
                Active Channels:
              </span>
              {CHANNEL_TOGGLES.map((ch) => {
                const enabled = settings.channels[ch.key];
                return (
                  <button
                    key={ch.key}
                    type="button"
                    onClick={() => toggleChannel(ch.key)}
                    className={`rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                      enabled
                        ? 'border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300'
                        : 'border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-400'
                    }`}
                  >
                    {ch.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* SMART FACE EXPRESSIONS (15 live indicators, mobile-collapsible) */}
          <SmartFaceExpressionsPanel
            expressions={smartExpressions}
            faceDetected={faceMetrics.detected}
          />

          {/* Pose Test Bench */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="font-display text-sm font-semibold text-slate-950 dark:text-white">
                  Simulated Pose Test Bench (Non-Camera Static Inspection)
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Feeds synthetic 21-point hand poses into the classifier for camera-free testing.
                </p>
              </div>
              {testBenchPresetId && (
                <button
                  type="button"
                  onClick={() => onActivateTestBench(null)}
                  className="text-xs font-medium text-rose-600 hover:underline dark:text-rose-400"
                >
                  Exit Simulation
                </button>
              )}
            </div>
            <div className="mt-3 flex flex-wrap gap-2">
              {SYNTHETIC_POSE_PRESETS.map((preset) => {
                const active = testBenchPresetId === preset.id && !cameraActive;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => onActivateTestBench(active ? null : preset.id)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                      active
                        ? 'border-indigo-600 bg-indigo-600 text-white'
                        : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                    }`}
                  >
                    {preset.name}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* RIGHT PANEL */}
        <div className="flex flex-col gap-4 lg:col-span-5">
          {/* Active Recognized Gesture Card */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span>Recognized Multimodal Gesture</span>
              <span className="font-mono tabular-nums">
                {activePred
                  ? `${activePred.channel.toUpperCase()} · ${activePred.modelSource} · ${Math.round(activePred.confidence * 100)}%`
                  : evaluation.status.toUpperCase()}
              </span>
            </div>

            <div className="mt-2 flex items-baseline justify-between gap-3">
              <div className="font-display text-3xl font-bold tracking-tight text-slate-950 dark:text-white">
                {evaluation.status === 'unknown_sign'
                  ? 'UNKNOWN SIGN'
                  : activePred
                    ? activePred.label
                    : 'Waiting...'}
              </div>
              {activePred && (
                <div className="font-mono text-lg font-bold text-indigo-600 dark:text-indigo-400 tabular-nums">
                  {Math.round(activePred.confidence * 100)}%
                </div>
              )}
            </div>

            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
              <div
                className={`h-full transition-all duration-100 ${
                  activePred && activePred.confidence >= settings.confidenceThreshold
                    ? 'bg-emerald-600 dark:bg-emerald-500'
                    : 'bg-amber-500'
                }`}
                style={{ width: `${Math.round((activePred?.confidence ?? 0) * 100)}%` }}
              />
            </div>

            {activePred && (
              <p className="mt-2 text-xs text-slate-600 dark:text-slate-400">
                {activePred.reasoning} · {activePred.verificationStatus.replace(/_/g, ' ')}
              </p>
            )}
          </div>

          {/* Sentence Builder & Voice Output */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
                Sentence Builder &amp; Voice Output
              </h2>
              <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
                <button
                  type="button"
                  onClick={() => onUpdateSettings({ naturalGrammar: true })}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                    settings.naturalGrammar
                      ? 'bg-white text-slate-950 shadow-xs dark:bg-slate-700 dark:text-white'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  Natural English
                </button>
                <button
                  type="button"
                  onClick={() => onUpdateSettings({ naturalGrammar: false })}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                    !settings.naturalGrammar
                      ? 'bg-white text-slate-950 shadow-xs dark:bg-slate-700 dark:text-white'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  Sign Gloss
                </button>
              </div>
            </div>

            {sentenceTokens.length > 0 && (
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                {sentenceTokens.map((tok, i) => (
                  <button
                    key={`${tok}_${i}`}
                    type="button"
                    onClick={() => onDeleteTokenAt(i)}
                    title="Click to remove token"
                    className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-xs font-medium text-slate-800 hover:border-rose-300 hover:bg-rose-50 hover:text-rose-700 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  >
                    <span>{tok}</span>
                    <span aria-hidden="true" className="text-slate-400">×</span>
                  </button>
                ))}
              </div>
            )}

            <textarea
              aria-label="Translated sentence"
              rows={settings.largeCaptionMode ? 4 : 3}
              value={translatedSentence}
              onChange={(e) => onSetManualText(e.target.value)}
              placeholder="Confirmed signs build your sentence here (e.g., HELLO → MY → NAME → MANOJ)..."
              className={`mt-3 w-full resize-none rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-slate-950 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-white ${
                settings.largeCaptionMode
                  ? 'font-display text-2xl font-bold leading-snug'
                  : 'text-base font-medium leading-relaxed'
              }`}
            />

            <form onSubmit={handleAddCustomWordSubmit} className="mt-2.5 flex gap-2">
              <input
                type="text"
                value={customWordInput}
                onChange={(e) => setCustomWordInput(e.target.value)}
                placeholder="Add typed word or name (e.g., Manoj)..."
                className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
              <button
                type="submit"
                disabled={!customWordInput.trim()}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Add Word</span>
              </button>
            </form>

            <div className="mt-3 flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={!translatedSentence.trim()}
                onClick={onSpeakSentence}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-45"
              >
                <Volume2 className="h-4 w-4" aria-hidden="true" />
                <span>Speak Message</span>
              </button>

              {speechSnapshot.lastSpokenText && (
                <button
                  type="button"
                  onClick={onRepeatLastPhrase}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Repeat Last</span>
                </button>
              )}

              {speechSnapshot.state === 'speaking' && (
                <button
                  type="button"
                  onClick={onPauseSpeech}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Pause</span>
                </button>
              )}

              {speechSnapshot.state === 'paused' && (
                <button
                  type="button"
                  onClick={onResumeSpeech}
                  className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-2 text-xs font-medium text-indigo-700"
                >
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Resume</span>
                </button>
              )}

              {(speechSnapshot.state === 'speaking' || speechSnapshot.state === 'paused') && (
                <button
                  type="button"
                  onClick={onStopSpeech}
                  className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-2 text-xs font-medium text-white hover:bg-rose-700"
                >
                  <Square className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Stop</span>
                </button>
              )}

              <button
                type="button"
                disabled={sentenceTokens.length === 0}
                onClick={onUndoToken}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-700 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <Delete className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Undo</span>
              </button>

              <button
                type="button"
                disabled={!translatedSentence.trim()}
                onClick={onSaveSentenceOnly}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-700 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                Save Log
              </button>

              <button
                type="button"
                disabled={!translatedSentence.trim()}
                onClick={handleCopy}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-700 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>

              <button
                type="button"
                disabled={!translatedSentence.trim() && sentenceTokens.length === 0}
                onClick={onClearSentence}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-700 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Clear</span>
              </button>
            </div>

            {speechSnapshot.lastError && (
              <p className="mt-2 text-xs text-rose-600 dark:text-rose-400">
                {speechSnapshot.lastError}
              </p>
            )}

            <div className="mt-4 border-t border-slate-200 pt-3 text-xs dark:border-slate-800">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="inline-flex items-center gap-2 font-medium text-slate-700 dark:text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={settings.autoSpeakOnCommit}
                    onChange={(e) => onUpdateSettings({ autoSpeakOnCommit: e.target.checked })}
                    className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                  />
                  <span>Automatic speech on confirmed sign</span>
                </label>
                <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                  {SPEECH_STATUS_TEXT[speechSnapshot.state]}
                </span>
              </div>

              <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-2">
                <select
                  aria-label="Select voice"
                  value={settings.selectedVoiceURI}
                  onChange={(e) => onUpdateSettings({ selectedVoiceURI: e.target.value })}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                >
                  <option value="">Auto Voice ({settings.speechLanguage})</option>
                  {voices.map((v) => (
                    <option key={v.voiceURI} value={v.voiceURI}>
                      {v.name} ({v.lang})
                    </option>
                  ))}
                </select>
                <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 dark:border-slate-700 dark:bg-slate-950">
                  <span className="whitespace-nowrap text-slate-600 dark:text-slate-400">
                    Rate: <strong className="font-mono tabular-nums">{settings.speechRate.toFixed(1)}x</strong>
                  </span>
                  <input
                    aria-label="Speech rate"
                    type="range"
                    min="0.6"
                    max="1.5"
                    step="0.1"
                    value={settings.speechRate}
                    onChange={(e) => onUpdateSettings({ speechRate: Number(e.target.value) })}
                    className="w-full accent-indigo-600"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* SMART GESTURE RECOGNITION */}
          <SmartGesturePanel
            evaluation={evaluation}
            diagnostics={diagnostics}
            translatedSentence={translatedSentence}
          />

          {/* Emergency Shortcuts + Listener Reply */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between">
              <h2 className="inline-flex items-center gap-1.5 font-display text-sm font-semibold text-slate-950 dark:text-white">
                <AlertTriangle className="h-4 w-4 text-rose-600" aria-hidden="true" />
                <span>Quick &amp; Emergency Phrases</span>
              </h2>
              <button
                type="button"
                onClick={() => onNavigate('emergency')}
                className="text-xs font-medium text-indigo-600 hover:underline dark:text-indigo-400"
              >
                Open Emergency Panel
              </button>
            </div>
            <div className="mt-2.5 grid grid-cols-2 gap-2">
              {EMERGENCY_PHRASES.slice(0, 2).concat(favorites.filter((f) => f.category !== 'Emergency').slice(0, 2)).map((fav) => (
                <button
                  key={fav.id}
                  type="button"
                  onClick={() => onSpeakQuickPhrase(fav.text, fav.category === 'Emergency' ? 'emergency' : 'text', fav.label)}
                  className={`flex items-center justify-between rounded-lg border px-3 py-2 text-left text-xs ${
                    fav.category === 'Emergency'
                      ? 'border-rose-200 bg-rose-50/70 text-rose-900 hover:bg-rose-100 dark:border-rose-900/60 dark:bg-rose-950/30 dark:text-rose-200'
                      : 'border-slate-200 bg-slate-50 text-slate-800 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-200'
                  }`}
                >
                  <span className="font-medium truncate">{fav.label}</span>
                  <Volume2 className="h-3.5 w-3.5 shrink-0 opacity-70" aria-hidden="true" />
                </button>
              ))}
            </div>

            <form onSubmit={handlePartnerSubmit} className="mt-3 flex gap-2 border-t border-slate-100 pt-3 dark:border-slate-800">
              <input
                type="text"
                value={partnerInput}
                onChange={(e) => setPartnerInput(e.target.value)}
                placeholder="Listener reply for signer..."
                className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
              {isSpeechRecognitionSupported() && (
                <button
                  type="button"
                  onClick={handleToggleDictation}
                  aria-label="Dictate listener reply"
                  className={`rounded-lg border px-2.5 py-1.5 text-xs ${
                    isDictating
                      ? 'border-rose-500 bg-rose-600 text-white'
                      : 'border-slate-200 bg-white text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200'
                  }`}
                >
                  {isDictating ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
                </button>
              )}
              <button
                type="submit"
                disabled={!partnerInput.trim()}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-45 dark:bg-slate-100 dark:text-slate-900"
              >
                <Send className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Reply</span>
              </button>
            </form>
            {recentEntries.length > 0 && (
              <div className="mt-2 text-xs text-slate-600 dark:text-slate-400 truncate">
                Latest: <strong className="text-slate-800 dark:text-slate-200">{recentEntries[0].speaker === 'signer' ? 'Signer' : 'Listener'}:</strong> {recentEntries[0].text}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* BOTTOM DIAGNOSTICS & MULTIMODAL TELEMETRY */}
      <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-200 bg-white p-4 lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-sm font-semibold text-slate-950 dark:text-white">
            Recent Confirmed Gestures
          </h2>
          {recentSigns.length === 0 ? (
            <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
              No gestures confirmed yet. Try waving for HELLO, nodding down/up for YES/NO, or smiling deliberately for THANK YOU.
            </p>
          ) : (
            <div className="mt-2.5 divide-y divide-slate-100 dark:divide-slate-800 max-h-40 overflow-y-auto">
              {recentSigns.map((item, idx) => (
                <div
                  key={`${item.id}_${item.timestamp}_${idx}`}
                  className="flex items-center justify-between py-2 text-xs"
                >
                  <div className="min-w-0 pr-2">
                    <span className="font-semibold text-slate-900 dark:text-white">
                      {item.label}
                    </span>{' '}
                    <span className="text-slate-500 dark:text-slate-400">
                      · {item.channel} · {item.modelSource}
                    </span>
                  </div>
                  <div className="font-mono text-slate-600 dark:text-slate-300 tabular-nums shrink-0">
                    {Math.round(item.confidence * 100)}%
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-display text-sm font-semibold text-slate-950 dark:text-white">
              Multimodal Tracking &amp; Engine State
            </h2>
            <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
              Mode: {settings.engineMode.toUpperCase()} ·{' '}
              {neuralReady && modelMeta
                ? `TF.js (${modelMeta.labels.length} classes)`
                : '17 Hand Rules + Multimodal Rules'}
            </span>
          </div>

          <div className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950">
              <div className="text-slate-500 dark:text-slate-400">Hands / Landmarks</div>
              <div className="mt-0.5 font-mono font-semibold text-slate-950 dark:text-white tabular-nums">
                {diagnostics.handsDetected} / {diagnostics.landmarkCount}
              </div>
            </div>
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950">
              <div className="text-slate-500 dark:text-slate-400">Head (P / Y / R)</div>
              <div className="mt-0.5 font-mono font-semibold text-slate-950 dark:text-white tabular-nums">
                {headMetrics.detected
                  ? `${headMetrics.pitchDeg}° / ${headMetrics.yawDeg}° / ${headMetrics.rollDeg}°`
                  : '—'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950">
              <div className="text-slate-500 dark:text-slate-400">Face / Mouth</div>
              <div className="mt-0.5 font-mono font-semibold text-slate-950 dark:text-white truncate tabular-nums">
                {faceMetrics.detected
                  ? `${faceMetrics.currentAction} (${mouthMetrics.apertureRatio})`
                  : '—'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950">
              <div className="text-slate-500 dark:text-slate-400">Upper Body</div>
              <div className="mt-0.5 font-mono font-semibold text-slate-950 dark:text-white tabular-nums">
                {upperBodyMetrics.detected
                  ? `${upperBodyMetrics.torsoLean} · ${upperBodyMetrics.shoulderSlopeDeg}°`
                  : '—'}
              </div>
            </div>
          </div>

          {fingerSummary && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 font-mono text-[11px] text-slate-600 dark:border-slate-800 dark:text-slate-400 tabular-nums">
              <span>
                Digits: T:{fingerSummary.thumb ? '1' : '0'} I:{fingerSummary.index ? '1' : '0'} M:{fingerSummary.middle ? '1' : '0'} R:{fingerSummary.ring ? '1' : '0'} P:{fingerSummary.pinky ? '1' : '0'}
              </span>
              <span>
                Palm: {fingerSummary.palmOrientation} · Inference: {diagnostics.inferenceTimeMs}ms · Presence: {diagnostics.handPresenceEvent}
              </span>
            </div>
          )}

          {/* 8-Point Live Mobile & Tracking Diagnostics */}
          <div className="mt-3 grid grid-cols-2 gap-2 border-t border-slate-100 pt-3 text-[11px] sm:grid-cols-4 dark:border-slate-800">
            <div>
              <span className="text-slate-500">Camera:</span>{' '}
              <strong className="font-mono text-slate-900 dark:text-white">{diagnostics.cameraStatus}</strong>
            </div>
            <div>
              <span className="text-slate-500">Hand Identity:</span>{' '}
              <strong className="font-mono text-slate-900 dark:text-white">{diagnostics.handIdentitySummary}</strong>
            </div>
            <div>
              <span className="text-slate-500">Stability:</span>{' '}
              <strong className="font-mono text-slate-900 dark:text-white tabular-nums">{diagnostics.landmarkStability}%</strong>
            </div>
            <div>
              <span className="text-slate-500">Orientation:</span>{' '}
              <strong className="font-mono text-slate-900 dark:text-white">{diagnostics.cameraOrientation}</strong>
            </div>
            <div>
              <span className="text-slate-500">Mirroring:</span>{' '}
              <strong className="font-mono text-slate-900 dark:text-white">{diagnostics.mirroringStatus}</strong>
            </div>
            <div>
              <span className="text-slate-500">Readiness:</span>{' '}
              <strong className="font-mono text-indigo-700 dark:text-indigo-300">{diagnostics.recognitionReadiness}</strong>
            </div>
            <div className="col-span-2 flex flex-wrap gap-3">
              <button
                type="button"
                onClick={() => onNavigate('calibration')}
                className="font-semibold text-indigo-600 hover:underline dark:text-indigo-400"
              >
                Open Camera &amp; Face Calibration →
              </button>
              <button
                type="button"
                onClick={() => onNavigate('practice')}
                className="font-semibold text-indigo-600 hover:underline dark:text-indigo-400"
              >
                Open Practice Studio →
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
