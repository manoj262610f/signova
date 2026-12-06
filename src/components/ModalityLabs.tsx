import { Camera } from 'lucide-react';
import {
  analyzeFingerStates,
  getRegisteredGestureRules,
  SYNTHETIC_POSE_PRESETS,
} from '../services/handFeatures';
import { LIP_READING_STATUS } from '../services/faceHeadMouthEngine';
import type {
  CustomGestureRule,
  FaceMetrics,
  HeadPoseMetrics,
  MouthMetrics,
  PipelineEvaluationState,
  TrackedHand,
  TrackingDiagnostics,
} from '../types/signova';

interface LabCameraProps {
  attachVideoElement: (el: HTMLVideoElement | null) => void;
  attachCanvasElement: (el: HTMLCanvasElement | null) => void;
  cameraActive: boolean;
  mirrored: boolean;
  onStartCamera: () => void;
}

function LabPreview({
  attachVideoElement,
  attachCanvasElement,
  cameraActive,
  mirrored,
  onStartCamera,
}: LabCameraProps) {
  return (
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
      {!cameraActive && (
        <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
          <p className="text-xs text-slate-300">Start webcam to inspect live landmark kinematics.</p>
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
  );
}

// ---------- Module 3: Hand Gesture Lab ----------

interface HandGestureLabProps extends LabCameraProps {
  trackedHands: TrackedHand[];
  diagnostics: TrackingDiagnostics;
  evaluation: PipelineEvaluationState;
  testBenchPresetId: string | null;
  onActivateTestBench: (id: string | null) => void;
}

export function HandGestureLab({
  attachVideoElement,
  attachCanvasElement,
  cameraActive,
  mirrored,
  onStartCamera,
  trackedHands,
  diagnostics,
  evaluation,
  testBenchPresetId,
  onActivateTestBench,
}: HandGestureLabProps) {
  const f0 = trackedHands[0] ? analyzeFingerStates(trackedHands[0].landmarks) : null;
  const f1 = trackedHands[1] ? analyzeFingerStates(trackedHands[1].landmarks) : null;
  const twoHandDist =
    trackedHands.length >= 2
      ? Math.hypot(
          trackedHands[0].landmarks[9].x - trackedHands[1].landmarks[9].x,
          trackedHands[0].landmarks[9].y - trackedHands[1].landmarks[9].y
        )
      : null;
  const extRules = getRegisteredGestureRules();

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 border-b border-slate-200 pb-4 dark:border-slate-800">
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
          Hand &amp; Two-Hand Gesture Lab
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Inspect 21-point landmarks, finger curl states, palm orientation, inter-hand distance, and dynamic lateral motion.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-6">
          <LabPreview
            attachVideoElement={attachVideoElement}
            attachCanvasElement={attachCanvasElement}
            cameraActive={cameraActive}
            mirrored={mirrored}
            onStartCamera={onStartCamera}
          />
          <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="text-xs font-semibold text-slate-700 dark:text-slate-300 mb-2">
              Camera-Free Pose Bench Inspection
            </div>
            <div className="flex flex-wrap gap-1.5">
              {SYNTHETIC_POSE_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => onActivateTestBench(testBenchPresetId === p.id ? null : p.id)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                    testBenchPresetId === p.id
                      ? 'bg-indigo-600 text-white'
                      : 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  {p.name}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="space-y-4 lg:col-span-6">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
              Live Hand Kinematics ({diagnostics.handsDetected} hand(s) detected)
            </h2>
            {!f0 ? (
              <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">
                Show 1 or 2 hands to inspect finger extension, palm roll, and temporal reversals.
              </p>
            ) : (
              <div className="mt-3 space-y-3 text-xs">
                <div className="grid grid-cols-5 gap-2 text-center">
                  {(
                    [
                      ['Thumb', f0.thumb],
                      ['Index', f0.index],
                      ['Middle', f0.middle],
                      ['Ring', f0.ring],
                      ['Pinky', f0.pinky],
                    ] as const
                  ).map(([name, up]) => (
                    <div
                      key={name}
                      className={`rounded-lg border py-2 font-semibold ${
                        up
                          ? 'border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300'
                          : 'border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-400'
                      }`}
                    >
                      <div>{name}</div>
                      <div className="font-mono text-[10px]">{up ? 'EXTENDED' : 'CURLED'}</div>
                    </div>
                  ))}
                </div>

                <dl className="grid grid-cols-2 gap-3 pt-2 font-mono">
                  <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-950">
                    <dt className="text-slate-500">Palm / Roll</dt>
                    <dd className="font-semibold text-slate-900 dark:text-white">
                      {f0.palmOrientation} · {f0.handRollDeg}°
                    </dd>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-950">
                    <dt className="text-slate-500">Pinch / Spread</dt>
                    <dd className="font-semibold text-slate-900 dark:text-white">
                      {f0.pinchThumbIndex ? 'Pinched' : 'Open'} · {f0.spreadRatio}
                    </dd>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-950">
                    <dt className="text-slate-500">Temporal Wave</dt>
                    <dd className="font-semibold text-slate-900 dark:text-white">
                      {evaluation.temporalMotion.motionDirection} ({evaluation.temporalMotion.directionReversalsX} rev)
                    </dd>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-950">
                    <dt className="text-slate-500">Two-Hand Gap</dt>
                    <dd className="font-semibold text-slate-900 dark:text-white">
                      {twoHandDist !== null && f1 ? `${twoHandDist.toFixed(2)} u` : '1 hand only'}
                    </dd>
                  </div>
                </dl>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-sm font-semibold text-slate-950 dark:text-white">
              Extensible Gesture Registry
            </h2>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              17 built-in static &amp; dynamic hand baselines active · {extRules.length} runtime-registered extensions loaded.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

// ---------- Module 4: Face & Head Recognition Lab ----------

interface FaceHeadLabProps extends LabCameraProps {
  faceMetrics: FaceMetrics;
  headMetrics: HeadPoseMetrics;
  customRules: CustomGestureRule[];
  onToggleRule: (id: string) => void;
}

export function FaceHeadLab({
  attachVideoElement,
  attachCanvasElement,
  cameraActive,
  mirrored,
  onStartCamera,
  faceMetrics,
  headMetrics,
  customRules,
  onToggleRule,
}: FaceHeadLabProps) {
  const faceHeadRules = customRules.filter(
    (r) => r.channel === 'face' || r.channel === 'head'
  );

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 border-b border-slate-200 pb-4 dark:border-slate-800">
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
          Face Expression &amp; Head Pose Recognition Lab
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Inspect 468/478-point MediaPipe FaceLandmarker blendshapes, pitch/yaw/roll angles, neutral-reset gating, and configurable shortcut rules.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-6">
          <LabPreview
            attachVideoElement={attachVideoElement}
            attachCanvasElement={attachCanvasElement}
            cameraActive={cameraActive}
            mirrored={mirrored}
            onStartCamera={onStartCamera}
          />
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-sm font-semibold text-slate-950 dark:text-white">
              Head Movement &amp; Facial Shortcut Rules
            </h2>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Configurable communication shortcuts (not universal ISL grammar). Down/Up head tilts require returning through neutral before repeating.
            </p>
            <div className="mt-3 divide-y divide-slate-100 text-xs dark:divide-slate-800">
              {faceHeadRules.map((rule) => (
                <div key={rule.id} className="flex items-center justify-between gap-3 py-2.5">
                  <div>
                    <div className="font-semibold text-slate-900 dark:text-white">{rule.name}</div>
                    <div className="text-slate-500 dark:text-slate-400">
                      Duration ≥ {rule.durationMs}ms · Threshold {Math.round(rule.threshold * 100)}%
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => onToggleRule(rule.id)}
                    className={`rounded-md px-2.5 py-1 font-medium ${
                      rule.enabled
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200 dark:bg-emerald-950/40 dark:border-emerald-800 dark:text-emerald-300'
                        : 'bg-slate-100 text-slate-600 border border-slate-200 dark:bg-slate-800 dark:border-slate-700 dark:text-slate-400'
                    }`}
                  >
                    {rule.enabled ? 'Enabled' : 'Disabled'}
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="space-y-4 lg:col-span-6">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
              Live Head Pose Orientation
            </h2>
            <dl className="mt-3 grid grid-cols-2 gap-3 text-xs font-mono">
              <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-950">
                <dt className="text-slate-500">Pitch (Up / Down)</dt>
                <dd className="mt-1 text-lg font-bold text-slate-950 dark:text-white tabular-nums">
                  {headMetrics.detected ? `${headMetrics.pitchDeg}°` : '—'}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-950">
                <dt className="text-slate-500">Yaw / Roll</dt>
                <dd className="mt-1 text-lg font-bold text-slate-950 dark:text-white tabular-nums">
                  {headMetrics.detected ? `${headMetrics.yawDeg}° / ${headMetrics.rollDeg}°` : '—'}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-950">
                <dt className="text-slate-500">Detected Action</dt>
                <dd className="mt-1 font-semibold text-indigo-600 dark:text-indigo-400">
                  {headMetrics.detected ? `${headMetrics.motionAction} (${headMetrics.durationMs}ms)` : '—'}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-950">
                <dt className="text-slate-500">Neutral Reset Gate</dt>
                <dd className="mt-1 font-semibold text-slate-900 dark:text-white">
                  {headMetrics.neutralResetComplete ? 'Ready' : 'Return head to center'}
                </dd>
              </div>
            </dl>
            {headMetrics.lastConfirmedMovement && (
              <div className="mt-3 text-xs text-emerald-700 dark:text-emerald-400">
                Last confirmed head movement: <strong>{headMetrics.lastConfirmedMovement}</strong>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
              Facial Expression Scores
            </h2>
            <div className="mt-3 space-y-2.5 text-xs">
              {[
                { label: 'Smile Score', val: faceMetrics.smileScore },
                { label: 'Eyebrow Raise', val: faceMetrics.eyebrowRaiseScore },
                { label: 'Eyebrow Furrow', val: faceMetrics.eyebrowFurrowScore },
                { label: 'Eyes Closed', val: faceMetrics.eyeCloseScore },
                { label: 'Cheek Raise', val: faceMetrics.cheekRaiseScore },
              ].map((bar) => (
                <div key={bar.label}>
                  <div className="flex justify-between font-medium">
                    <span className="text-slate-700 dark:text-slate-300">{bar.label}</span>
                    <span className="font-mono tabular-nums">{Math.round(bar.val * 100)}%</span>
                  </div>
                  <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div
                      className="h-full bg-indigo-600 dark:bg-indigo-400"
                      style={{ width: `${Math.round(bar.val * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
            <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-3 text-xs dark:border-slate-800">
              <span>
                Action: <strong>{faceMetrics.currentAction}</strong> ({faceMetrics.actionDurationMs}ms)
              </span>
              {faceMetrics.lastConfirmedAction && (
                <span className="text-emerald-700 dark:text-emerald-400">
                  Last: {faceMetrics.lastConfirmedAction}
                </span>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

// ---------- Module 5: Mouth Movement Recognition Lab ----------

interface MouthMovementLabProps extends LabCameraProps {
  mouthMetrics: MouthMetrics;
  customRules: CustomGestureRule[];
  onToggleRule: (id: string) => void;
}

export function MouthMovementLab({
  attachVideoElement,
  attachCanvasElement,
  cameraActive,
  mirrored,
  onStartCamera,
  mouthMetrics,
  customRules,
  onToggleRule,
}: MouthMovementLabProps) {
  const mouthRules = customRules.filter((r) => r.channel === 'mouth');

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 border-b border-slate-200 pb-4 dark:border-slate-800">
        <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
          Mouth Movement Lab
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Measures scale-invariant lip aperture, width ratio, lip velocity, and configurable deliberate mouth-opening shortcuts.
        </p>
      </div>

      <div className="mb-6 rounded-xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-950 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-200">
        <strong>Lip-Reading Engine Honesty Notice:</strong>{' '}
        {LIP_READING_STATUS.note} (Model Loaded:{' '}
        <span className="font-mono">{LIP_READING_STATUS.modelLoaded ? 'YES' : 'NO'}</span> · Adapter Architecture:{' '}
        <span className="font-mono">{LIP_READING_STATUS.architectureReady ? 'READY' : 'OFF'}</span>)
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-6">
          <LabPreview
            attachVideoElement={attachVideoElement}
            attachCanvasElement={attachCanvasElement}
            cameraActive={cameraActive}
            mirrored={mirrored}
            onStartCamera={onStartCamera}
          />
        </div>

        <div className="space-y-4 lg:col-span-6">
          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
              Live Lip &amp; Aperture Telemetry
            </h2>
            <dl className="mt-3 grid grid-cols-2 gap-3 text-xs font-mono">
              <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-950">
                <dt className="text-slate-500">Mouth State</dt>
                <dd className="mt-1 text-base font-bold text-slate-950 dark:text-white">
                  {mouthMetrics.detected ? mouthMetrics.action : 'No face'}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-950">
                <dt className="text-slate-500">Aperture Ratio</dt>
                <dd className="mt-1 text-base font-bold text-indigo-600 dark:text-indigo-400 tabular-nums">
                  {mouthMetrics.apertureRatio}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-950">
                <dt className="text-slate-500">Width / Velocity</dt>
                <dd className="mt-1 font-semibold text-slate-900 dark:text-white tabular-nums">
                  {mouthMetrics.widthRatio} / {mouthMetrics.lipVelocity}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3 dark:bg-slate-950">
                <dt className="text-slate-500">Cycles / Hold Time</dt>
                <dd className="mt-1 font-semibold text-slate-900 dark:text-white tabular-nums">
                  {mouthMetrics.openCycles} · {mouthMetrics.durationMs}ms
                </dd>
              </div>
            </dl>
            {mouthMetrics.confirmedPhrase && (
              <div className="mt-3 text-xs text-emerald-700 dark:text-emerald-400">
                Last confirmed mouth shortcut: <strong>{mouthMetrics.confirmedPhrase}</strong>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h2 className="font-display text-sm font-semibold text-slate-950 dark:text-white">
              Configurable Mouth Shortcut Rules
            </h2>
            <div className="mt-3 divide-y divide-slate-100 text-xs dark:divide-slate-800">
              {mouthRules.map((rule) => (
                <div key={rule.id} className="flex items-center justify-between gap-3 py-2.5">
                  <div>
                    <div className="font-semibold text-slate-900 dark:text-white">{rule.name}</div>
                    <div className="text-slate-500 dark:text-slate-400">{rule.description}</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => onToggleRule(rule.id)}
                    className={`rounded-md px-2.5 py-1 font-medium shrink-0 ${
                      rule.enabled
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200 dark:bg-emerald-950/40 dark:border-emerald-800 dark:text-emerald-300'
                        : 'bg-slate-100 text-slate-600 border border-slate-200 dark:bg-slate-800 dark:border-slate-700 dark:text-slate-400'
                    }`}
                  >
                    {rule.enabled ? 'Enabled' : 'Disabled'}
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
