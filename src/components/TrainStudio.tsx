import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Download,
  Play,
  Plus,
  Trash2,
  Upload,
} from 'lucide-react';
import { ISL_CATEGORIES, ISL_DICTIONARY } from '../data/islDictionary';
import {
  extractDynamicSequenceFeatures,
  extractFeatureVector,
  FEATURE_VECTOR_LENGTH,
  HAND_CONNECTIONS,
  SYNTHETIC_POSE_PRESETS,
  type MultimodalFeatureContext,
  type TemporalFrame,
} from '../services/handFeatures';
import { neuralClassifier } from '../services/neuralClassifier';
import {
  clearAllTrainingSamples,
  deleteSamplesByLabel,
  deleteSingleSample,
  saveTrainingSample,
  saveTrainingSamplesBatch,
} from '../services/storageService';
import type { LiveTelemetrySnapshot } from '../hooks/useHandTracker';
import type {
  FaceMetrics,
  GestureKind,
  HeadPoseMetrics,
  InputChannel,
  LandmarkPoint,
  MouthMetrics,
  SignCategory,
  TrackedHand,
  TrackingDiagnostics,
  TrainedModelMeta,
  TrainingProgressPoint,
  TrainingSample,
  UpperBodyMetrics,
} from '../types/signova';

interface TrainStudioProps {
  attachVideoElement: (el: HTMLVideoElement | null) => void;
  attachCanvasElement: (el: HTMLCanvasElement | null) => void;
  diagnostics: TrackingDiagnostics;
  cameraActive: boolean;
  cameraError: string | null;
  trackedHands: TrackedHand[];
  faceMetrics: FaceMetrics;
  headMetrics: HeadPoseMetrics;
  mouthMetrics: MouthMetrics;
  upperBodyMetrics: UpperBodyMetrics;
  getLatestTelemetry?: () => LiveTelemetrySnapshot;
  mirrored: boolean;
  testBenchPresetId: string | null;
  onStartCamera: () => void;
  onActivateTestBench: (presetId: string | null) => void;
  samples: TrainingSample[];
  onRefreshSamples: () => Promise<void>;
  modelMeta: TrainedModelMeta | null;
  onModelUpdated: (meta: TrainedModelMeta | null) => void;
  prefillSignLabel?: string | null;
  onClearPrefill?: () => void;
}

function MiniLandmarkSvg({ landmarks }: { landmarks: LandmarkPoint[] }) {
  if (!landmarks || landmarks.length < 21) {
    return (
      <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded bg-slate-950 font-mono text-[9px] text-indigo-300">
        CTX
      </div>
    );
  }
  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;
  for (const p of landmarks) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const span = Math.max(maxX - minX, maxY - minY, 0.08);
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const mapPt = (p: LandmarkPoint) => ({
    x: 24 + ((p.x - cx) / span) * 34,
    y: 24 + ((p.y - cy) / span) * 34,
  });

  return (
    <svg width="48" height="48" viewBox="0 0 48 48" className="shrink-0 rounded bg-slate-950">
      {HAND_CONNECTIONS.map(([a, b], i) => {
        const pa = mapPt(landmarks[a]);
        const pb = mapPt(landmarks[b]);
        return (
          <line
            key={i}
            x1={pa.x}
            y1={pa.y}
            x2={pb.x}
            y2={pb.y}
            stroke="#818CF8"
            strokeWidth="1.5"
            strokeLinecap="round"
          />
        );
      })}
      {landmarks.map((p, i) => {
        const pt = mapPt(p);
        return <circle key={i} cx={pt.x} cy={pt.y} r="1.5" fill="#F8FAFC" />;
      })}
    </svg>
  );
}

function TrainingCurveChart({ points }: { points: TrainingProgressPoint[] }) {
  if (points.length === 0) return null;
  const width = 460;
  const height = 140;
  const padX = 28;
  const padY = 18;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  const maxLoss = Math.max(1.5, ...points.map((p) => p.loss));
  const maxEp = Math.max(points.length, points[points.length - 1]?.epoch ?? 1);

  const toX = (ep: number) =>
    padX + (maxEp <= 1 ? innerW / 2 : ((ep - 1) / (maxEp - 1)) * innerW);
  const toLossY = (loss: number) => padY + innerH - Math.min(1, loss / maxLoss) * innerH;
  const toAccY = (acc: number) => padY + innerH - Math.max(0, Math.min(1, acc)) * innerH;

  const lossPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.epoch).toFixed(1)} ${toLossY(p.loss).toFixed(1)}`)
    .join(' ');
  const accPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.epoch).toFixed(1)} ${toAccY(p.accuracy).toFixed(1)}`)
    .join(' ');

  return (
    <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-medium text-slate-700 dark:text-slate-300">
          Training Curve (Epoch 1–{points[points.length - 1]?.epoch})
        </span>
        <div className="flex items-center gap-4 font-mono text-[11px] tabular-nums">
          <span className="text-emerald-600 dark:text-emerald-400">
            Train Acc: {Math.round((points[points.length - 1]?.accuracy ?? 0) * 100)}%
          </span>
          <span className="text-indigo-600 dark:text-indigo-400">
            Loss: {(points[points.length - 1]?.loss ?? 0).toFixed(3)}
          </span>
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full overflow-visible">
        <line x1={padX} y1={padY} x2={padX} y2={height - padY} stroke="currentColor" className="text-slate-300 dark:text-slate-700" />
        <line x1={padX} y1={height - padY} x2={width - padX} y2={height - padY} stroke="currentColor" className="text-slate-300 dark:text-slate-700" />
        <path d={lossPath} fill="none" stroke="#4F46E5" strokeWidth="2.2" strokeLinecap="round" />
        <path d={accPath} fill="none" stroke="#059669" strokeWidth="2.2" strokeLinecap="round" />
      </svg>
    </div>
  );
}

export function TrainStudio({
  attachVideoElement,
  attachCanvasElement,
  diagnostics,
  cameraActive,
  cameraError,
  trackedHands,
  faceMetrics,
  headMetrics,
  mouthMetrics,
  upperBodyMetrics,
  getLatestTelemetry,
  mirrored,
  testBenchPresetId,
  onStartCamera,
  onActivateTestBench,
  samples,
  onRefreshSamples,
  modelMeta,
  onModelUpdated,
  prefillSignLabel,
  onClearPrefill,
}: TrainStudioProps) {
  const [labelInput, setLabelInput] = useState('HELLO');
  const [spokenInput, setSpokenInput] = useState('Hello!');
  const [categoryInput, setCategoryInput] = useState<SignCategory>('Greetings');
  const [channelInput, setChannelInput] = useState<InputChannel>('hand');
  const [gestureType, setGestureType] = useState<GestureKind>('dynamic');

  const [burstRecording, setBurstRecording] = useState(false);
  const [recordingProgressText, setRecordingProgressText] = useState('');

  const [epochs, setEpochs] = useState(35);
  const [learningRate, setLearningRate] = useState(0.002);
  const [augmentData, setAugmentData] = useState(true);
  const [isTraining, setIsTraining] = useState(false);
  const [trainingHistory, setTrainingHistory] = useState<TrainingProgressPoint[]>([]);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const trackedHandsRef = useRef<TrackedHand[]>(trackedHands);
  trackedHandsRef.current = trackedHands;

  const contextRef = useRef<MultimodalFeatureContext>({});
  contextRef.current = {
    face: faceMetrics,
    head: headMetrics,
    mouth: mouthMetrics,
    upperBody: upperBodyMetrics,
  };

  const liveWindowRef = useRef<TemporalFrame[]>([]);

  useEffect(() => {
    const now = performance.now();
    if (trackedHands.length === 0) {
      liveWindowRef.current = [];
      return;
    }
    liveWindowRef.current.push({ hands: trackedHands, timestamp: now });
    const cutoff = now - 1100;
    while (liveWindowRef.current.length > 0 && liveWindowRef.current[0].timestamp < cutoff) {
      liveWindowRef.current.shift();
    }
  }, [trackedHands]);

  useEffect(() => {
    if (!prefillSignLabel) return;
    const match = ISL_DICTIONARY.find((item) => item.label === prefillSignLabel);
    if (match) {
      setLabelInput(match.label);
      setSpokenInput(match.spokenPhrase);
      setCategoryInput(match.category);
      setGestureType(match.gestureType);
      setChannelInput(match.handsRequired === 2 ? 'two_hand' : 'hand');
    } else {
      setLabelInput(prefillSignLabel);
      setSpokenInput(prefillSignLabel);
    }
    onClearPrefill?.();
  }, [prefillSignLabel, onClearPrefill]);

  const groupedSamples = useMemo(() => {
    const map = new Map<string, TrainingSample[]>();
    for (const s of samples) {
      const arr = map.get(s.label) ?? [];
      arr.push(s);
      map.set(s.label, arr);
    }
    return Array.from(map.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [samples]);

  const modelStatus = neuralClassifier.getModelStatus(samples);
  const anyInputReady =
    trackedHands.length > 0 ||
    faceMetrics.detected ||
    headMetrics.detected ||
    mouthMetrics.detected ||
    upperBodyMetrics.detected;

  const captureStaticFrame = useCallback(async () => {
    const live = getLatestTelemetry?.();
    const hands = live ? live.trackedHands : trackedHandsRef.current;
    const ctxData: MultimodalFeatureContext = live
      ? {
          face: live.faceMetrics,
          head: live.headMetrics,
          mouth: live.mouthMetrics,
          upperBody: live.upperBodyMetrics,
        }
      : contextRef.current;
    const features = extractFeatureVector(hands, undefined, ctxData);
    if (!features || features.length !== FEATURE_VECTOR_LENGTH) {
      setErrorMessage('No hand, face, head, or pose landmarks visible to capture.');
      return false;
    }
    const cleanLabel = labelInput.trim();
    if (!cleanLabel) {
      setErrorMessage('Enter a gesture label before capturing.');
      return false;
    }

    const sample: TrainingSample = {
      id: `smp_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      label: cleanLabel,
      spokenPhrase: spokenInput.trim() || cleanLabel,
      category: categoryInput,
      channel: channelInput,
      gestureType: 'static',
      features,
      landmarks: hands[0]?.landmarks ?? [],
      createdAt: Date.now(),
    };
    await saveTrainingSample(sample);
    await onRefreshSamples();
    setErrorMessage(null);
    return true;
  }, [labelInput, spokenInput, categoryInput, channelInput, onRefreshSamples, getLatestTelemetry]);

  const startBurstCapture = async (frameCount = 12) => {
    if (burstRecording) return;
    const cleanLabel = labelInput.trim();
    if (!cleanLabel) {
      setErrorMessage('Enter a gesture label before recording.');
      return;
    }
    if (!anyInputReady) {
      setErrorMessage('Start webcam or select a Pose Test Bench preset before recording.');
      return;
    }

    setErrorMessage(null);
    setStatusMessage(null);
    setBurstRecording(true);

    if (gestureType === 'static') {
      let captured = 0;
      for (let i = 0; i < frameCount; i++) {
        setRecordingProgressText(`Capturing frame ${i + 1}/${frameCount}...`);
        const ok = await captureStaticFrame();
        if (ok) captured += 1;
        await new Promise((r) => setTimeout(r, 110));
      }
      setBurstRecording(false);
      setRecordingProgressText('');
      setStatusMessage(`Saved ${captured} multimodal samples for "${cleanLabel}".`);
      return;
    }

    const seqFrames: TemporalFrame[] = [];
    const totalFrames = 16;
    for (let i = 0; i < totalFrames; i++) {
      setRecordingProgressText(`Recording motion (${i + 1}/${totalFrames})...`);
      const live = getLatestTelemetry?.();
      const hands = live ? live.trackedHands : trackedHandsRef.current;
      seqFrames.push({ hands, timestamp: performance.now() });
      await new Promise((r) => setTimeout(r, 65));
    }

    const latestCtx = getLatestTelemetry?.();
    const seqFeatures = extractDynamicSequenceFeatures(
      seqFrames,
      latestCtx
        ? {
            face: latestCtx.faceMetrics,
            head: latestCtx.headMetrics,
            mouth: latestCtx.mouthMetrics,
            upperBody: latestCtx.upperBodyMetrics,
          }
        : contextRef.current
    );
    if (!seqFeatures || seqFeatures.length !== FEATURE_VECTOR_LENGTH) {
      setBurstRecording(false);
      setRecordingProgressText('');
      setErrorMessage('Dynamic capture failed: keep hand or face visible during the 1.0s recording.');
      return;
    }

    const midFrame = seqFrames[Math.floor(seqFrames.length / 2)];
    const sample: TrainingSample = {
      id: `seq_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      label: cleanLabel,
      spokenPhrase: spokenInput.trim() || cleanLabel,
      category: categoryInput,
      channel: channelInput,
      gestureType: 'dynamic',
      features: seqFeatures,
      landmarks: midFrame?.hands[0]?.landmarks ?? [],
      sequenceLength: seqFrames.length,
      createdAt: Date.now(),
    };
    await saveTrainingSample(sample);
    await onRefreshSamples();
    setBurstRecording(false);
    setRecordingProgressText('');
    setStatusMessage(
      `Saved 1 dynamic sequence (${seqFrames.length} frames) for "${cleanLabel}". Collect 6+ sequences per dynamic class.`
    );
  };

  const handleTrainModel = async () => {
    setErrorMessage(null);
    setStatusMessage(null);
    setTrainingHistory([]);
    setIsTraining(true);

    try {
      const meta = await neuralClassifier.train(
        samples,
        { epochs, learningRate, augmentData },
        (pt) => {
          setTrainingHistory((prev) => [...prev, pt]);
        }
      );
      onModelUpdated(meta);
      const testText =
        meta.testAccuracy !== null
          ? `Held-out test accuracy: ${Math.round(meta.testAccuracy * 100)}% (${meta.totalTestSamples} unseen samples)`
          : 'No held-out test samples';
      setStatusMessage(
        `Trained TF.js multimodal model on ${meta.labels.length} classes. ${testText}. Saved to IndexedDB.`
      );
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Training failed.');
    } finally {
      setIsTraining(false);
    }
  };

  const handleExportDataset = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      featureDim: FEATURE_VECTOR_LENGTH,
      samples,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `signova-multimodal-dataset-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportDataset = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as { samples?: TrainingSample[] };
      if (!Array.isArray(parsed.samples)) {
        throw new Error('Invalid dataset JSON format.');
      }
      const valid = parsed.samples.filter(
        (s) => s.label && Array.isArray(s.features) && s.features.length === FEATURE_VECTOR_LENGTH
      );
      if (valid.length === 0) {
        throw new Error(`No compatible ${FEATURE_VECTOR_LENGTH}-dim samples found in file.`);
      }
      await saveTrainingSamplesBatch(valid);
      await onRefreshSamples();
      setStatusMessage(`Imported ${valid.length} compatible samples.`);
      setErrorMessage(null);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to import dataset.');
    } finally {
      e.target.value = '';
    }
  };

  const handleClearAll = async () => {
    await clearAllTrainingSamples();
    await neuralClassifier.clearModel();
    onModelUpdated(null);
    await onRefreshSamples();
    setTrainingHistory([]);
    setStatusMessage('Cleared all local training samples and TF.js model weights.');
  };

  const liveNeuralPredictions = useMemo(() => {
    if (!neuralClassifier.isTrained() || !anyInputReady) return [];
    return neuralClassifier.predict(trackedHands, liveWindowRef.current, {
      face: faceMetrics,
      head: headMetrics,
      mouth: mouthMetrics,
      upperBody: upperBodyMetrics,
    });
  }, [trackedHands, faceMetrics, headMetrics, mouthMetrics, upperBodyMetrics, anyInputReady, modelMeta]);

  const quickPresets = useMemo(
    () =>
      ISL_DICTIONARY.filter((item) =>
        ['hello_wave', 'food_eat', 'school_learn', 'family_home', 'sorry_emotion', 'name_custom'].includes(
          item.id
        )
      ),
    []
  );

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-3 border-b border-slate-200 pb-5 dark:border-slate-800 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            On-Device TensorFlow.js Train Studio ({FEATURE_VECTOR_LENGTH}-Dim Multimodal)
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Record hand, two-hand, face, head, or mouth samples locally, train a browser neural model with a strict 75/25 split, and test unseen inputs.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={samples.length === 0}
            onClick={handleExportDataset}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Export JSON</span>
          </button>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Import JSON</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="application/json"
            onChange={handleImportDataset}
            className="hidden"
          />
          {samples.length > 0 && (
            <button
              type="button"
              onClick={handleClearAll}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-100 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-300"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Reset Dataset</span>
            </button>
          )}
        </div>
      </div>

      {statusMessage && (
        <div className="mb-4 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-900 dark:border-emerald-800/60 dark:bg-emerald-950/40 dark:text-emerald-200">
          {statusMessage}
        </div>
      )}
      {errorMessage && (
        <div className="mb-4 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900 dark:border-rose-800/60 dark:bg-rose-950/40 dark:text-rose-200">
          {errorMessage}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="flex flex-col gap-4 lg:col-span-6">
          <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-950 aspect-video dark:border-slate-800">
            <video
              ref={attachVideoElement}
              playsInline
              muted
              className={`h-full w-full object-contain ${mirrored ? '-scale-x-100' : ''} ${
                cameraActive ? 'opacity-100' : 'opacity-0 pointer-events-none'
              }`}
            />
            <canvas
              ref={attachCanvasElement}
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
            />
            {!cameraActive && !testBenchPresetId && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                <p className="text-sm font-medium text-slate-200">
                  {diagnostics.mediapipeStatus === 'initializing'
                    ? 'Initializing local MediaPipe models...'
                    : 'Start webcam to capture live multimodal landmarks.'}
                </p>
                {cameraError && (
                  <p className="mt-2 max-w-sm text-xs text-rose-300">{cameraError}</p>
                )}
                <div className="mt-4 flex flex-wrap justify-center gap-2">
                  <button
                    type="button"
                    onClick={onStartCamera}
                    className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-500"
                  >
                    <Camera className="h-4 w-4" aria-hidden="true" />
                    <span>Start Camera</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onActivateTestBench('preset_yes')}
                    className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
                  >
                    Simulate Static Pose
                  </button>
                </div>
              </div>
            )}

            <div className="pointer-events-none absolute top-3 left-3 rounded-md bg-slate-950/80 px-2.5 py-1 text-xs font-medium text-slate-100">
              {anyInputReady
                ? `${trackedHands.length} hand · ${faceMetrics.detected ? 'Face OK' : 'No face'} (${FEATURE_VECTOR_LENGTH}-dim)`
                : 'Waiting for landmarks'}
            </div>
          </div>

          {!cameraActive && (
            <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-900">
              <span className="font-medium text-slate-500 mr-1">Simulated Pose:</span>
              {SYNTHETIC_POSE_PRESETS.slice(0, 6).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => onActivateTestBench(testBenchPresetId === p.id ? null : p.id)}
                  className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                    testBenchPresetId === p.id
                      ? 'bg-indigo-600 text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  {p.name}
                </button>
              ))}
            </div>
          )}

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
              1. Define &amp; Capture Multimodal Class
            </h2>

            <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-xs">
              <span className="text-slate-500 dark:text-slate-400">ISL presets:</span>
              {quickPresets.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setLabelInput(item.label);
                    setSpokenInput(item.spokenPhrase);
                    setCategoryInput(item.category);
                    setGestureType(item.gestureType);
                    setChannelInput(item.handsRequired === 2 ? 'two_hand' : 'hand');
                  }}
                  className="rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Gesture Label
                </label>
                <input
                  type="text"
                  value={labelInput}
                  onChange={(e) => setLabelInput(e.target.value)}
                  placeholder="e.g., FOOD / EAT"
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Spoken Output Phrase
                </label>
                <input
                  type="text"
                  value={spokenInput}
                  onChange={(e) => setSpokenInput(e.target.value)}
                  placeholder="e.g., I want food"
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Input Channel
                </label>
                <select
                  value={channelInput}
                  onChange={(e) => setChannelInput(e.target.value as InputChannel)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                >
                  <option value="hand">Single Hand</option>
                  <option value="two_hand">Two Hands</option>
                  <option value="head">Head Movement</option>
                  <option value="face">Facial Expression</option>
                  <option value="mouth">Mouth Movement</option>
                  <option value="multimodal">Multimodal Combined</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  ISL Category
                </label>
                <select
                  value={categoryInput}
                  onChange={(e) => setCategoryInput(e.target.value as SignCategory)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                >
                  {ISL_CATEGORIES.map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="mt-3 flex items-center gap-2">
              <div className="grid grid-cols-2 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-950">
                {(['static', 'dynamic'] as const).map((kind) => (
                  <button
                    key={kind}
                    type="button"
                    onClick={() => setGestureType(kind)}
                    className={`rounded-md px-3 py-1.5 text-xs font-medium ${
                      gestureType === kind
                        ? 'bg-white text-slate-950 shadow-xs dark:bg-slate-800 dark:text-white'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    {kind === 'static' ? 'Static Posture' : 'Dynamic Sequence'}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={burstRecording || !anyInputReady}
                onClick={() => startBurstCapture(12)}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-45"
              >
                <Plus className="h-4 w-4" aria-hidden="true" />
                <span>
                  {burstRecording
                    ? recordingProgressText
                    : gestureType === 'dynamic'
                      ? 'Record 1.0s Motion Sequence'
                      : 'Record 12 Static Frames'}
                </span>
              </button>

              {gestureType === 'static' && (
                <button
                  type="button"
                  disabled={burstRecording || !anyInputReady}
                  onClick={() => captureStaticFrame()}
                  className="rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  Capture 1 Frame
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Right: Dataset & Split Trainer */}
        <div className="flex flex-col gap-4 lg:col-span-6">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between">
              <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
                2. Dataset Library ({samples.length} samples)
              </h2>
              <span className="text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                {groupedSamples.length} classes (min 2 classes, 6+ each)
              </span>
            </div>

            {groupedSamples.length === 0 ? (
              <div className="mt-4 rounded-lg border border-dashed border-slate-200 px-4 py-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:text-slate-400">
                NOT TRAINED · Collect 6+ samples each for 2+ classes to train and evaluate honestly.
              </div>
            ) : (
              <div className="mt-4 space-y-3 max-h-64 overflow-y-auto pr-1">
                {groupedSamples.map(([label, group]) => (
                  <div
                    key={label}
                    className="flex flex-col gap-2 rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <button
                          type="button"
                          onClick={() => {
                            setLabelInput(label);
                            setSpokenInput(group[0]?.spokenPhrase ?? label);
                            setCategoryInput(group[0]?.category ?? 'Greetings');
                            setChannelInput(group[0]?.channel ?? 'hand');
                            setGestureType(group[0]?.gestureType ?? 'static');
                          }}
                          className="font-display text-sm font-semibold text-slate-950 hover:text-indigo-600 dark:text-white dark:hover:text-indigo-400"
                        >
                          {label}
                        </button>
                        <div className="text-xs text-slate-500 dark:text-slate-400 tabular-nums">
                          {group[0]?.channel ?? 'hand'} · {group[0]?.gestureType ?? 'static'} · “{group[0]?.spokenPhrase}” · {group.length} samples
                          {group.length < 6 && ' (need 6+)'}
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={async () => {
                          await deleteSamplesByLabel(label);
                          await onRefreshSamples();
                        }}
                        aria-label={`Delete samples for ${label}`}
                        className="rounded-md p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40 dark:hover:text-rose-400"
                      >
                        <Trash2 className="h-4 w-4" aria-hidden="true" />
                      </button>
                    </div>

                    <div className="flex items-center gap-2 overflow-x-auto pt-1">
                      {group.slice(-6).map((smp) => (
                        <div key={smp.id} className="group relative shrink-0">
                          <MiniLandmarkSvg landmarks={smp.landmarks} />
                          <button
                            type="button"
                            onClick={async () => {
                              await deleteSingleSample(smp.id);
                              await onRefreshSamples();
                            }}
                            aria-label="Remove sample"
                            className="absolute -top-1 -right-1 hidden h-4 w-4 items-center justify-center rounded-full bg-rose-600 text-[10px] text-white group-hover:flex"
                          >
                            ×
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
                3. Train &amp; Evaluate Model (Zero Data Leakage)
              </h2>
              <span
                className={`font-mono text-xs font-semibold ${
                  modelStatus === 'trained'
                    ? 'text-emerald-700 dark:text-emerald-400'
                    : 'text-amber-700 dark:text-amber-400'
                }`}
              >
                {modelStatus === 'trained' && modelMeta
                  ? `TRAINED · Test Acc: ${modelMeta.testAccuracy !== null ? `${Math.round(modelMeta.testAccuracy * 100)}%` : 'N/A'}`
                  : modelStatus === 'insufficient_data'
                    ? 'INSUFFICIENT TRAINING DATA'
                    : 'NOT TRAINED'}
              </span>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 tabular-nums">
                  Epochs: {epochs}
                </label>
                <input
                  type="range"
                  min="15"
                  max="80"
                  step="5"
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="mt-2 w-full accent-indigo-600"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-600 dark:text-slate-400">
                  Learning Rate
                </label>
                <select
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                >
                  <option value={0.001}>0.001 (Fine)</option>
                  <option value={0.002}>0.002 (Balanced)</option>
                  <option value={0.005}>0.005 (Fast)</option>
                </select>
              </div>

              <div className="flex items-end">
                <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-300 cursor-pointer pb-1.5">
                  <input
                    type="checkbox"
                    checked={augmentData}
                    onChange={(e) => setAugmentData(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                  />
                  <span>Train-Only Augmentation</span>
                </label>
              </div>
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={isTraining || groupedSamples.length < 2}
                onClick={handleTrainModel}
                className="inline-flex items-center gap-2 rounded-lg bg-slate-950 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-45 dark:bg-indigo-500 dark:hover:bg-indigo-600"
              >
                <Play className="h-4 w-4" aria-hidden="true" />
                <span>{isTraining ? 'Training...' : 'Train & Evaluate on Split'}</span>
              </button>
              <span className="text-xs text-slate-500 dark:text-slate-400">
                75% Train / 25% Untouched Test Split
              </span>
            </div>

            <TrainingCurveChart points={trainingHistory} />

            {modelMeta && modelMeta.perClassEval.length > 0 && (
              <div className="mt-4 overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600 dark:bg-slate-950 dark:text-slate-400">
                    <tr>
                      <th className="px-3 py-2 font-medium">Class</th>
                      <th className="px-3 py-2 font-medium text-right">Train</th>
                      <th className="px-3 py-2 font-medium text-right">Test</th>
                      <th className="px-3 py-2 font-medium text-right">Test Acc</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {modelMeta.perClassEval.map((row) => (
                      <tr key={row.label}>
                        <td className="px-3 py-2 font-medium text-slate-900 dark:text-white">
                          {row.label}
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600 dark:text-slate-400">
                          {row.trainCount}
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600 dark:text-slate-400">
                          {row.correctCount}/{row.testCount}
                        </td>
                        <td className="px-3 py-2 text-right font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                          {row.testAccuracy !== null
                            ? `${Math.round(row.testAccuracy * 100)}%`
                            : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-sm font-semibold text-slate-950 dark:text-white">
              Live Unseen Multimodal Verification
            </h2>
            {!neuralClassifier.isTrained() ? (
              <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
                NOT TRAINED. Train at least 2 gesture classes above to test live predictions.
              </p>
            ) : !anyInputReady ? (
              <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
                Show a gesture, face expression, or head posture in front of the camera to verify live TensorFlow.js classification.
              </p>
            ) : (
              <div className="mt-3 space-y-2">
                {liveNeuralPredictions.map((pred) => (
                  <div key={pred.id} className="text-xs">
                    <div className="flex items-center justify-between font-medium">
                      <span className="text-slate-900 dark:text-slate-100">
                        {pred.label} ({pred.channel} · {pred.gestureType})
                      </span>
                      <span className="font-mono text-indigo-600 dark:text-indigo-400 tabular-nums">
                        {Math.round(pred.confidence * 100)}%
                      </span>
                    </div>
                    <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                      <div
                        className="h-full rounded-full bg-indigo-600 dark:bg-indigo-400"
                        style={{ width: `${Math.round(pred.confidence * 100)}%` }}
                      />
                    </div>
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
