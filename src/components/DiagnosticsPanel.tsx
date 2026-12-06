import { useEffect, useState } from 'react';
import { CheckCircle2, Play, RefreshCw, XCircle } from 'lucide-react';
import { formatNaturalEnglish } from '../data/islDictionary';
import {
  verifyLocalMediaPipeAssets,
  type LocalAssetCheckResult,
} from '../hooks/useHandTracker';
import { LIP_READING_STATUS } from '../services/faceHeadMouthEngine';
import {
  analyzeTemporalMotion,
  classifyGeometricSign,
  extractFeatureVector,
  FEATURE_VECTOR_LENGTH,
  SYNTHETIC_POSE_PRESETS,
} from '../services/handFeatures';
import { neuralClassifier } from '../services/neuralClassifier';
import { RecognitionController } from '../services/recognitionController';
import { isSpeechSynthesisSupported, type SpeechSnapshot } from '../services/speechService';
import { checkIndexedDbHealth } from '../services/storageService';
import type {
  AppSettings,
  CustomGestureRule,
  FusionRule,
  LandmarkPoint,
  PipelineEvaluationState,
  TrackingDiagnostics,
  TrainedModelMeta,
} from '../types/signova';

interface DiagnosticsPanelProps {
  diagnostics: TrackingDiagnostics;
  evaluation: PipelineEvaluationState;
  speechSnapshot: SpeechSnapshot;
  modelMeta: TrainedModelMeta | null;
  settings: AppSettings;
  customRules: CustomGestureRule[];
  fusionRules: FusionRule[];
  onInitLandmarker: () => Promise<unknown>;
}

interface VerificationCheck {
  id: string;
  name: string;
  status: 'pass' | 'fail' | 'untested';
  detail: string;
}

export function DiagnosticsPanel({
  diagnostics,
  evaluation,
  speechSnapshot,
  modelMeta,
  settings,
  customRules,
  fusionRules,
  onInitLandmarker,
}: DiagnosticsPanelProps) {
  const [assets, setAssets] = useState<LocalAssetCheckResult | null>(null);
  const [idbHealth, setIdbHealth] = useState<{ ok: boolean; detail: string } | null>(null);
  const [checks, setChecks] = useState<VerificationCheck[]>([]);
  const [running, setRunning] = useState(false);

  const refreshSystemHealth = async () => {
    const [assetRes, idbRes] = await Promise.all([
      verifyLocalMediaPipeAssets(),
      checkIndexedDbHealth(),
    ]);
    setAssets(assetRes);
    setIdbHealth(idbRes);
  };

  useEffect(() => {
    void refreshSystemHealth();
  }, []);

  const runFullSuite = async () => {
    setRunning(true);
    const out: VerificationCheck[] = [];

    // 1. Local Assets & Landmarker initialization
    const assetRes = await verifyLocalMediaPipeAssets();
    setAssets(assetRes);
    const allAssetsOk =
      assetRes.handAssetOk && assetRes.faceAssetOk && assetRes.poseAssetOk && assetRes.wasmAssetOk;

    let landmarkerInitDetail = '';
    let landmarkerOk = false;
    try {
      await onInitLandmarker();
      landmarkerOk = true;
      landmarkerInitDetail = 'HandLandmarker + FaceLandmarker + PoseLandmarker initialized locally';
    } catch (err) {
      landmarkerInitDetail = err instanceof Error ? err.message : 'Init failed';
    }
    out.push({
      id: 'assets',
      name: 'Self-Hosted /mediapipe/ Assets & Tasks Vision Init',
      status: allAssetsOk && landmarkerOk ? 'pass' : 'fail',
      detail: `Hand:${assetRes.handAssetOk ? 'OK' : 'Miss'} Face:${assetRes.faceAssetOk ? 'OK' : 'Miss'} Pose:${assetRes.poseAssetOk ? 'OK' : 'Miss'} WASM:${assetRes.wasmAssetOk ? 'OK' : 'Miss'} · ${landmarkerInitDetail}`,
    });

    // 2. Hand & 2-Hand Baseline Classification + Feature Normalization
    const yesPreset = SYNTHETIC_POSE_PRESETS.find((p) => p.id === 'preset_yes');
    const namastePreset = SYNTHETIC_POSE_PRESETS.find((p) => p.id === 'preset_namaste');
    const helpPreset = SYNTHETIC_POSE_PRESETS.find((p) => p.id === 'preset_help');
    const vecYes = yesPreset ? extractFeatureVector(yesPreset.hands) : null;
    const pYes = yesPreset ? classifyGeometricSign(yesPreset.hands)[0]?.label : null;
    const pNamaste = namastePreset ? classifyGeometricSign(namastePreset.hands)[0]?.label : null;
    const pHelp = helpPreset ? classifyGeometricSign(helpPreset.hands)[0]?.label : null;
    out.push({
      id: 'hand_baseline',
      name: '1-Hand & 2-Hand Geometric Baselines + 107-Dim Normalization',
      status:
        vecYes?.length === FEATURE_VECTOR_LENGTH &&
        pYes === 'YES' &&
        pNamaste === 'NAMASTE' &&
        pHelp === 'HELP'
          ? 'pass'
          : 'fail',
      detail: `Vec:${vecYes?.length ?? 0}d · YES:${pYes} · NAMASTE:${pNamaste} · HELP:${pHelp}`,
    });

    // 3. Dynamic HELLO wave + duplicate cooldown lock
    const fivePreset = SYNTHETIC_POSE_PRESETS.find((p) => p.id === 'preset_five');
    let helloPass = false;
    let helloDetail = 'Missing preset_five';
    if (fivePreset) {
      const ctrl = new RecognitionController();
      const offsets = [-0.08, 0.08, -0.09, 0.09, -0.07, 0.08, -0.06, 0.07];
      let commits = 0;
      for (let i = 0; i < offsets.length; i++) {
        const shifted: LandmarkPoint[] = fivePreset.hands[0].landmarks.map((pt) => ({
          ...pt,
          x: pt.x + offsets[i],
        }));
        const res = ctrl.processFrame(
          { hands: [{ ...fivePreset.hands[0], landmarks: shifted }] },
          1000 + i * 110,
          {
            engineMode: 'geometric',
            confidenceThreshold: 0.7,
            stabilityFramesRequired: 3,
            dwellMs: 150,
            cooldownMs: 1200,
            autoCommitPaused: false,
            isSimulatedInput: false,
          }
        );
        if (res.newlyCommitted?.label === 'HELLO') commits += 1;
      }
      const motion = analyzeTemporalMotion(
        offsets.map((dx, i) => ({
          hands: [
            {
              ...fivePreset.hands[0],
              landmarks: fivePreset.hands[0].landmarks.map((p) => ({ ...p, x: p.x + dx })),
            },
          ],
          timestamp: 1000 + i * 110,
        }))
      );
      helloPass = commits === 1 && motion.motionDirection === 'wave';
      helloDetail = `Motion:${motion.motionDirection} (${motion.directionReversalsX} rev) · Commits:${commits}`;
    }
    out.push({
      id: 'hello_wave',
      name: 'Dynamic HELLO Wave Sequence & Anti-Duplicate Lock',
      status: helloPass ? 'pass' : 'fail',
      detail: helloDetail,
    });

    // 4. Multimodal Head/Face/Mouth + Fusion & Conflict
    const ctrlMulti = new RecognitionController();
    const resHeadDown = ctrlMulti.processFrame(
      {
        hands: [],
        head: {
          detected: true,
          pitchDeg: -19,
          yawDeg: 0,
          rollDeg: 0,
          direction: 'down',
          motionAction: 'head_down',
          durationMs: 360,
          neutralResetComplete: true,
          confidence: 0.9,
          lastConfirmedMovement: null,
        },
      },
      2000,
      {
        engineMode: 'hybrid',
        confidenceThreshold: 0.72,
        stabilityFramesRequired: 5,
        dwellMs: 400,
        cooldownMs: 1200,
        autoCommitPaused: false,
        isSimulatedInput: false,
        customRules,
        fusionRules,
      }
    );

    const waterPreset = SYNTHETIC_POSE_PRESETS.find((p) => p.id === 'preset_water');
    const resFusion = ctrlMulti.processFrame(
      {
        hands: waterPreset?.hands ?? [],
        mouth: {
          detected: true,
          apertureRatio: 0.36,
          widthRatio: 0.62,
          lipVelocity: 0.1,
          action: 'open',
          openCycles: 1,
          durationMs: 700,
          confidence: 0.91,
          candidatePhrase: 'Mouth open',
          confirmedPhrase: null,
        },
      },
      4500,
      {
        engineMode: 'hybrid',
        confidenceThreshold: 0.72,
        stabilityFramesRequired: 1,
        dwellMs: 0,
        cooldownMs: 1200,
        autoCommitPaused: false,
        isSimulatedInput: false,
        customRules,
        fusionRules,
      }
    );

    out.push({
      id: 'multimodal_fusion',
      name: 'Head Tilt YES + Multimodal Fusion (WATER + Mouth → I want water, please.)',
      status:
        resHeadDown.newlyCommitted?.spokenText === 'Yes' &&
        resFusion.newlyCommitted?.spokenText === 'I want water, please.'
          ? 'pass'
          : 'fail',
      detail: `HeadDown→"${resHeadDown.newlyCommitted?.spokenText ?? 'None'}" · Fusion→"${resFusion.newlyCommitted?.spokenText ?? 'None'}"`,
    });

    // 5. Phrase Construction Engine
    const built = formatNaturalEnglish(['HELLO', 'MY', 'NAME', 'MANOJ'], true);
    out.push({
      id: 'phrase_builder',
      name: 'Phrase Construction Engine (HELLO → MY → NAME → MANOJ)',
      status: built === 'Hello, my name is MANOJ.' ? 'pass' : 'fail',
      detail: `Output: "${built}"`,
    });

    // 6. IndexedDB & Speech & Camera
    const idbRes = await checkIndexedDbHealth();
    setIdbHealth(idbRes);
    out.push({
      id: 'storage',
      name: 'IndexedDB Local Sample Store',
      status: idbRes.ok ? 'pass' : 'fail',
      detail: idbRes.detail,
    });

    out.push({
      id: 'speech',
      name: 'Browser SpeechSynthesis Engine',
      status: isSpeechSynthesisSupported() ? 'pass' : 'fail',
      detail: `Supported: ${isSpeechSynthesisSupported()} · Voices: ${speechSnapshot.voiceCount} · State: ${speechSnapshot.state}`,
    });

    out.push({
      id: 'camera',
      name: 'Webcam Hardware Stream (Honest Live Check)',
      status: diagnostics.cameraStatus === 'active' ? 'pass' : 'untested',
      detail:
        diagnostics.cameraStatus === 'active'
          ? `Active (${diagnostics.resolution} @ ${diagnostics.fps} fps)`
          : `Camera status: ${diagnostics.cameraStatus} (requires physical camera permission)`,
    });

    setChecks(out);
    setRunning(false);
  };

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-3 border-b border-slate-200 pb-5 dark:border-slate-800 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            System Diagnostics &amp; Verification
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Truthful runtime status of self-hosted MediaPipe models, WASM assets, TF.js backend, IndexedDB, SpeechSynthesis, and live tests.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={refreshSystemHealth}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Refresh Checks</span>
          </button>
          <button
            type="button"
            disabled={running}
            onClick={runFullSuite}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{running ? 'Running Tests...' : 'Run Acceptance Test Suite'}</span>
          </button>
        </div>
      </div>

      {/* Live Subsystem Matrix */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs text-slate-500 dark:text-slate-400">Webcam &amp; Mobile Stream</div>
          <div className="mt-1 font-mono text-sm font-bold text-slate-950 dark:text-white">
            {diagnostics.cameraStatus.toUpperCase()} · {diagnostics.facingModeActive}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            {diagnostics.resolution} · {diagnostics.fps} fps · {diagnostics.cameraOrientation} · {diagnostics.mirroringStatus}
          </div>
          <div className="mt-0.5 text-[11px] font-mono text-indigo-600 dark:text-indigo-400 tabular-nums">
            Stability {diagnostics.landmarkStability}% · {diagnostics.recognitionReadiness}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs text-slate-500 dark:text-slate-400">MediaPipe Local Models</div>
          <div className="mt-1 font-mono text-xs font-semibold text-slate-950 dark:text-white space-y-0.5">
            <div>Hand: {diagnostics.handModelStatus} ({assets?.handAssetOk ? 'asset OK' : 'check'})</div>
            <div>Face: {diagnostics.faceModelStatus} ({assets?.faceAssetOk ? 'asset OK' : 'check'})</div>
            <div>Pose: {diagnostics.poseModelStatus} ({assets?.poseAssetOk ? 'asset OK' : 'check'})</div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs text-slate-500 dark:text-slate-400">TF.js &amp; IndexedDB</div>
          <div className="mt-1 font-mono text-xs font-semibold text-slate-950 dark:text-white">
            {neuralClassifier.getBackendInfo()}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Model: {modelMeta ? `Trained (${modelMeta.labels.length} cls)` : 'NOT TRAINED'} · IDB:{' '}
            {idbHealth ? (idbHealth.ok ? 'Connected' : idbHealth.detail) : 'Checking...'}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="text-xs text-slate-500 dark:text-slate-400">Speech &amp; Lip Adapter</div>
          <div className="mt-1 font-mono text-xs font-semibold text-slate-950 dark:text-white">
            {speechSnapshot.state} ({speechSnapshot.voiceCount} voices)
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Lip-reading model: {LIP_READING_STATUS.modelLoaded ? 'Loaded' : 'Not loaded (shortcut only)'}
          </div>
        </div>
      </div>

      {/* Live 5-Stage Engine Inspector + Config Summary */}
      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Active Engine Pipeline State
          </h2>
          <dl className="mt-3 divide-y divide-slate-100 text-xs dark:divide-slate-800">
            <div className="flex justify-between py-2">
              <dt className="text-slate-500">Recognition Mode</dt>
              <dd className="font-mono font-semibold">{settings.engineMode.toUpperCase()}</dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-500">Tab Visibility / Inference</dt>
              <dd className="font-mono font-semibold">
                {diagnostics.tabVisible ? 'Visible (Active)' : 'Backgrounded (Paused)'}
              </dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-500">Stage 1 · Landmarks</dt>
              <dd className="font-mono">{evaluation.stages.landmarkDetected ? 'Detected' : 'None'}</dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-500">Stage 2 · Movement</dt>
              <dd className="font-mono">{evaluation.stages.movementDetected ? 'Active' : 'Stationary'}</dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-500">Stage 3 · Candidate</dt>
              <dd className="font-mono">{evaluation.stages.candidateGesture ?? '—'}</dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-500">Stage 4 · Confirmed</dt>
              <dd className="font-mono">{evaluation.stages.confirmedGesture ?? '—'}</dd>
            </div>
          </dl>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Acceptance Verification Results
          </h2>
          {checks.length === 0 ? (
            <div className="mt-4 rounded-lg border border-dashed border-slate-200 px-4 py-10 text-center text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
              Click “Run Acceptance Test Suite” to execute deterministic tests across self-hosted assets, hand/head/mouth pipelines, multimodal fusion, sentence construction, IndexedDB, and speech synthesis.
            </div>
          ) : (
            <div className="mt-3 divide-y divide-slate-100 text-xs dark:divide-slate-800">
              {checks.map((chk) => (
                <div key={chk.id} className="flex items-start justify-between gap-3 py-2.5">
                  <div>
                    <div className="font-semibold text-slate-900 dark:text-white">{chk.name}</div>
                    <div className="mt-0.5 text-slate-500 dark:text-slate-400">{chk.detail}</div>
                  </div>
                  <span
                    className={`inline-flex items-center gap-1 font-mono font-semibold shrink-0 ${
                      chk.status === 'pass'
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : chk.status === 'fail'
                          ? 'text-rose-600 dark:text-rose-400'
                          : 'text-amber-600 dark:text-amber-400'
                    }`}
                  >
                    {chk.status === 'pass' && <CheckCircle2 className="h-3.5 w-3.5" />}
                    {chk.status === 'fail' && <XCircle className="h-3.5 w-3.5" />}
                    <span>{chk.status.toUpperCase()}</span>
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
