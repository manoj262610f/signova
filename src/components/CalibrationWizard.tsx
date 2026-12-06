import { useState } from 'react';
import { Camera, Check, CheckCircle2, RefreshCw, RotateCcw } from 'lucide-react';
import { DEFAULT_CALIBRATION } from '../services/storageService';
import type {
  AppSettings,
  FaceMetrics,
  HeadPoseMetrics,
  PersonalCalibration,
  PipelineEvaluationState,
  TrackedHand,
  TrackingDiagnostics,
} from '../types/signova';

interface CalibrationWizardProps {
  attachVideoElement: (el: HTMLVideoElement | null) => void;
  attachCanvasElement: (el: HTMLCanvasElement | null) => void;
  cameraActive: boolean;
  onStartCamera: (deviceId?: string, facingMode?: 'user' | 'environment') => void;
  lastRawHandedness: 'Left' | 'Right' | null;
  trackedHands: TrackedHand[];
  faceMetrics: FaceMetrics;
  headMetrics: HeadPoseMetrics;
  diagnostics: TrackingDiagnostics;
  evaluation: PipelineEvaluationState;
  calibration: PersonalCalibration;
  onSaveCalibration: (next: PersonalCalibration) => void;
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
}

const PERSONAL_STEPS = [
  { id: 1, title: 'Neutral Face', prompt: 'Relax your face looking forward at camera.' },
  { id: 2, title: 'Normal Blink', prompt: 'Blink once naturally (for fast-blink baseline).' },
  { id: 3, title: 'Deliberate Blink', prompt: 'Close eyes deliberately for ~0.35s then open.' },
  { id: 4, title: 'Smile', prompt: 'Hold a clear smile for 1 second and capture.' },
  { id: 5, title: 'Head Tilt Left', prompt: 'Tilt or turn head comfortably to your left.' },
  { id: 6, title: 'Head Tilt Right', prompt: 'Tilt or turn head comfortably to your right.' },
  { id: 7, title: 'Head Nod Down', prompt: 'Look/nod slightly downward.' },
  { id: 8, title: 'Head Tilt Up', prompt: 'Tilt chin slightly upward.' },
  { id: 9, title: 'Open Palm', prompt: 'Hold 1 open palm upright inside frame.' },
  { id: 10, title: 'Wave Motion', prompt: 'Wave open palm smoothly side-to-side.' },
  { id: 11, title: 'Hand to Mouth', prompt: 'Bring eating hand shape near mouth and capture reach distance.' },
  { id: 12, title: 'Finger Near Lips', prompt: 'Hold single index finger steadily near lips and capture.' },
];

export function CalibrationWizard({
  attachVideoElement,
  attachCanvasElement,
  cameraActive,
  onStartCamera,
  lastRawHandedness,
  trackedHands,
  faceMetrics,
  headMetrics,
  diagnostics,
  evaluation,
  calibration,
  onSaveCalibration,
  settings,
  onUpdateSettings,
}: CalibrationWizardProps) {
  const [camStep, setCamStep] = useState<1 | 2 | 3 | 4>(1);
  const [rightRawSample, setRightRawSample] = useState<'Left' | 'Right' | null>(null);
  const [leftRawSample, setLeftRawSample] = useState<'Left' | 'Right' | null>(null);

  const [personalIdx, setPersonalIdx] = useState(0);
  const [draft, setDraft] = useState<PersonalCalibration>(calibration);
  const [statusNote, setStatusNote] = useState<string | null>(null);

  const currentPersonalStep = PERSONAL_STEPS[personalIdx];

  const handleCaptureRightHand = () => {
    if (!lastRawHandedness) {
      setStatusNote('No hand detected yet. Hold your RIGHT hand clearly in view.');
      return;
    }
    setRightRawSample(lastRawHandedness);
    // If raw MediaPipe returned 'Left' when user showed RIGHT hand, swapHandedness = true
    const needsSwap = lastRawHandedness === 'Left';
    setDraft((prev) => ({ ...prev, swapHandedness: needsSwap }));
    setCamStep(3);
    setStatusNote(
      `Captured RIGHT hand (raw model label: ${lastRawHandedness} -> swapHandedness=${String(needsSwap)}).`
    );
  };

  const handleCaptureLeftHand = () => {
    if (!lastRawHandedness) {
      setStatusNote('No hand detected yet. Hold your LEFT hand clearly in view.');
      return;
    }
    setLeftRawSample(lastRawHandedness);
    setCamStep(4);
    setStatusNote(
      `Captured LEFT hand (raw model label: ${lastRawHandedness}). Review alignment and save.`
    );
  };

  const handleSaveCameraCalibration = () => {
    const updated: PersonalCalibration = {
      ...draft,
      cameraCalibrated: true,
      preferredFacingMode: diagnostics.facingModeActive,
      calibratedAt: Date.now(),
    };
    setDraft(updated);
    onSaveCalibration(updated);
    setStatusNote('Camera handedness & orientation preference saved locally.');
  };

  const handleCapturePersonalStep = () => {
    const next = { ...draft };
    const stepId = currentPersonalStep.id;

    if (stepId === 1) {
      if (!faceMetrics.detected) {
        setStatusNote('Face not detected. Center your face before capturing neutral baseline.');
        return;
      }
      next.baselineEyeAspectRatio = faceMetrics.eyeAspectRatio || next.baselineEyeAspectRatio;
      next.baselineBrowEyeDist = faceMetrics.eyebrowEyeDistance || next.baselineBrowEyeDist;
      next.baselineMouthAperture = faceMetrics.mouthOpenRatio;
      next.baselineMouthWidth = faceMetrics.mouthWidthRatio || next.baselineMouthWidth;
      next.baselinePitchDeg = headMetrics.pitchDeg;
      next.baselineYawDeg = headMetrics.yawDeg;
      next.baselineRollDeg = headMetrics.rollDeg;
    } else if (stepId === 4 && faceMetrics.detected) {
      next.baselineSmileRatio = Math.max(0.05, Number((faceMetrics.smileScore * 0.45).toFixed(3)));
    } else if (stepId === 11) {
      const mDist = evaluation.handSequence.mouthDistanceRatio;
      if (mDist !== null) {
        next.handMouthReachThreshold = Number(Math.min(0.55, Math.max(0.24, mDist + 0.1)).toFixed(2));
      }
    } else if (stepId === 12) {
      const mDist = evaluation.handSequence.mouthDistanceRatio;
      if (mDist !== null) {
        next.shushMouthDistanceThreshold = Number(Math.min(0.42, Math.max(0.16, mDist + 0.08)).toFixed(2));
      }
    }

    if (personalIdx === PERSONAL_STEPS.length - 1) {
      next.faceCalibrated = true;
      next.calibratedAt = Date.now();
      onSaveCalibration(next);
      setDraft(next);
      setStatusNote('All 12 personal baseline steps completed and saved locally.');
      return;
    }

    setDraft(next);
    setPersonalIdx((i) => Math.min(PERSONAL_STEPS.length - 1, i + 1));
    setStatusNote(`Captured step ${stepId}: ${currentPersonalStep.title}.`);
  };

  const handleResetDefaults = () => {
    setDraft(DEFAULT_CALIBRATION);
    onSaveCalibration(DEFAULT_CALIBRATION);
    setCamStep(1);
    setPersonalIdx(0);
    setRightRawSample(null);
    setLeftRawSample(null);
    setStatusNote('Calibration reset to factory defaults.');
  };

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-5 flex flex-col gap-3 border-b border-slate-200 pb-4 dark:border-slate-800 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            Camera &amp; Personal Baseline Calibration
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Calibrate left/right hand mirror orientation for mobile &amp; desktop cameras, plus your personal resting face and proximity thresholds. No raw video is ever saved.
          </p>
        </div>

        <button
          type="button"
          onClick={handleResetDefaults}
          className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
        >
          <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Reset Defaults</span>
        </button>
      </div>

      {statusNote && (
        <div className="mb-5 rounded-xl border border-indigo-200 bg-indigo-50 px-4 py-2.5 text-xs font-medium text-indigo-950 dark:border-indigo-900/60 dark:bg-indigo-950/40 dark:text-indigo-200">
          {statusNote}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Live Camera View & Diagnostics */}
        <div className="flex flex-col gap-4 lg:col-span-6">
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
            {!cameraActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                <p className="text-sm font-medium text-white">
                  Start camera to run orientation &amp; personal baseline calibration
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
                    <span>Start Back Camera</span>
                  </button>
                </div>
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2 rounded-xl border border-slate-200 bg-white p-3.5 text-xs sm:grid-cols-4 dark:border-slate-800 dark:bg-slate-900">
            <div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Face</div>
              <div className="font-mono font-semibold text-slate-900 dark:text-white">
                {faceMetrics.detected ? 'Detected' : 'Waiting'}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Hand Identity</div>
              <div className="truncate font-mono font-semibold text-slate-900 dark:text-white">
                {diagnostics.handIdentitySummary}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Orientation</div>
              <div className="font-mono font-semibold capitalize text-slate-900 dark:text-white">
                {diagnostics.cameraOrientation} ({diagnostics.facingModeActive})
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Swap Active</div>
              <div className="font-mono font-semibold text-indigo-600 dark:text-indigo-400">
                {draft.swapHandedness ? 'Swapped (Selfie)' : 'Direct'}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Part A Camera Handedness + Part B 12-Step Baseline */}
        <div className="flex flex-col gap-5 lg:col-span-6">
          {/* Part A: Camera Handedness & Orientation */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
                1. Camera Orientation &amp; Handedness Calibration
              </h2>
              {calibration.cameraCalibrated && (
                <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-700 dark:text-emerald-400">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  <span>Calibrated</span>
                </span>
              )}
            </div>

            <div className="mt-3 space-y-3 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <label className="inline-flex items-center gap-2 font-medium text-slate-700 dark:text-slate-300">
                  <input
                    type="checkbox"
                    checked={settings.mirrored}
                    onChange={(e) => onUpdateSettings({ mirrored: e.target.checked })}
                    className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                  />
                  <span>Mirror selfie preview (keeps recognition coordinates invariant)</span>
                </label>
              </div>

              <div className="rounded-lg border border-slate-100 bg-slate-50 p-3.5 dark:border-slate-800 dark:bg-slate-950">
                {camStep === 1 && (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <strong>Step 1/4:</strong> Face the camera squarely.
                      <div className="mt-0.5 text-slate-500">
                        Face status: {faceMetrics.detected ? 'Detected' : 'Waiting for face'}
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={!faceMetrics.detected}
                      onClick={() => setCamStep(2)}
                      className="min-h-[40px] rounded-lg bg-indigo-600 px-3.5 py-1.5 font-semibold text-white disabled:opacity-45"
                    >
                      Face Confirmed → Next
                    </button>
                  </div>
                )}

                {camStep === 2 && (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <strong>Step 2/4:</strong> Hold up your <strong>RIGHT</strong> hand.
                      <div className="mt-0.5 font-mono text-slate-500">
                        Raw model sees: {lastRawHandedness ?? 'None'} · Mapped:{' '}
                        {trackedHands[0]?.handedness ?? 'None'}
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={!lastRawHandedness}
                      onClick={handleCaptureRightHand}
                      className="min-h-[40px] rounded-lg bg-indigo-600 px-3.5 py-1.5 font-semibold text-white disabled:opacity-45"
                    >
                      Capture Right Hand
                    </button>
                  </div>
                )}

                {camStep === 3 && (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <strong>Step 3/4:</strong> Now hold up your <strong>LEFT</strong> hand.
                      <div className="mt-0.5 font-mono text-slate-500">
                        Raw: {lastRawHandedness ?? 'None'} · Mapped:{' '}
                        {trackedHands[0]?.handedness ?? 'None'}
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={!lastRawHandedness}
                      onClick={handleCaptureLeftHand}
                      className="min-h-[40px] rounded-lg bg-indigo-600 px-3.5 py-1.5 font-semibold text-white disabled:opacity-45"
                    >
                      Capture Left Hand
                    </button>
                  </div>
                )}

                {camStep === 4 && (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <strong>Step 4/4:</strong> Verified Right={rightRawSample ?? '—'}, Left=
                      {leftRawSample ?? '—'} · Swap={String(draft.swapHandedness)}.
                    </div>
                    <button
                      type="button"
                      onClick={handleSaveCameraCalibration}
                      className="inline-flex min-h-[40px] items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 font-semibold text-white hover:bg-emerald-700"
                    >
                      <Check className="h-3.5 w-3.5" />
                      <span>Save Camera Calibration</span>
                    </button>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Part B: 12-Step Facial / Head / Hand Baseline Calibration */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
                2. Personal 12-Step Baseline Calibration
              </h2>
              <span className="font-mono text-xs text-indigo-600 dark:text-indigo-400 tabular-nums">
                Step {currentPersonalStep.id} / {PERSONAL_STEPS.length}
              </span>
            </div>

            <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950">
              <div className="text-sm font-bold text-slate-950 dark:text-white">
                {currentPersonalStep.title}
              </div>
              <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                {currentPersonalStep.prompt}
              </p>

              <div className="mt-3 grid grid-cols-3 gap-2 font-mono text-[11px] text-slate-600 dark:text-slate-300 tabular-nums">
                <div>EAR: {faceMetrics.eyeAspectRatio}</div>
                <div>Mouth: {faceMetrics.mouthOpenRatio}</div>
                <div>Smile: {Math.round(faceMetrics.smileScore * 100)}%</div>
              </div>

              <div className="mt-4 flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleCapturePersonalStep}
                  className="min-h-[44px] rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                >
                  {personalIdx === PERSONAL_STEPS.length - 1
                    ? 'Capture & Finish Calibration'
                    : 'Capture Step & Continue'}
                </button>
                {personalIdx > 0 && (
                  <button
                    type="button"
                    onClick={() => setPersonalIdx((i) => Math.max(0, i - 1))}
                    className="min-h-[44px] rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                  >
                    Previous Step
                  </button>
                )}
              </div>
            </div>

            <dl className="mt-4 grid grid-cols-2 gap-2 border-t border-slate-100 pt-3 font-mono text-[11px] text-slate-600 dark:border-slate-800 dark:text-slate-400 tabular-nums">
              <div>Neutral EAR: {draft.baselineEyeAspectRatio}</div>
              <div>Blink Window: {draft.blinkMinCloseMs}–{draft.blinkMaxCloseMs}ms</div>
              <div>Mouth Reach Threshold: {draft.handMouthReachThreshold}</div>
              <div>Lips Shush Threshold: {draft.shushMouthDistanceThreshold}</div>
            </dl>
          </div>
        </div>
      </div>
    </section>
  );
}
