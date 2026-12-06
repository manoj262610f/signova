import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  FaceLandmarkerResult,
  NormalizedLandmark,
  PoseLandmarkerResult,
} from '@mediapipe/tasks-vision';
import type {
  ChannelSwitches,
  FaceMetrics,
  HeadPoseMetrics,
  LandmarkPoint,
  MouthMetrics,
  PersonalCalibration,
  TrackedHand,
  TrackingDiagnostics,
  UpperBodyMetrics,
} from '../types/signova';
import {
  EMPTY_UPPER_BODY_METRICS,
  UPPER_BODY_CONNECTIONS,
  UpperBodyPoseEngine,
} from '../services/bodyPoseEngine';
import {
  EMPTY_FACE_METRICS,
  EMPTY_HEAD_METRICS,
  EMPTY_MOUTH_METRICS,
  FaceHeadMouthEngine,
} from '../services/faceHeadMouthEngine';
import { HAND_CONNECTIONS, SYNTHETIC_POSE_PRESETS } from '../services/handFeatures';
import { mediaPipeService } from '../services/mediaPipeService';
import { DEFAULT_CALIBRATION } from '../services/storageService';

export interface CameraDevice {
  deviceId: string;
  label: string;
}

export interface UseHandTrackerOptions {
  mirrored: boolean;
  preferredFacingMode: 'user' | 'environment';
  showSkeleton: boolean;
  showFaceOverlay: boolean;
  showPoseOverlay: boolean;
  showLandmarkIndices: boolean;
  gestureSensitivity: number;
  channels: ChannelSwitches;
  calibration: PersonalCalibration;
}

export interface LiveTelemetrySnapshot {
  trackedHands: TrackedHand[];
  lastRawHandedness: 'Left' | 'Right' | null;
  faceMetrics: FaceMetrics;
  headMetrics: HeadPoseMetrics;
  mouthMetrics: MouthMetrics;
  upperBodyMetrics: UpperBodyMetrics;
  diagnostics: TrackingDiagnostics;
  timestampMs: number;
}

export type FrameSubscriber = (snapshot: LiveTelemetrySnapshot) => void;

export interface LocalAssetCheckResult {
  handAssetOk: boolean;
  faceAssetOk: boolean;
  poseAssetOk: boolean;
  wasmAssetOk: boolean;
}

export async function verifyLocalMediaPipeAssets(): Promise<LocalAssetCheckResult> {
  const headCheck = async (url: string) => {
    try {
      const res = await fetch(url, { method: 'HEAD' });
      return res.ok;
    } catch {
      return false;
    }
  };
  const [handAssetOk, faceAssetOk, poseAssetOk, wasmAssetOk] = await Promise.all([
    headCheck('/mediapipe/hand_landmarker.task'),
    headCheck('/mediapipe/face_landmarker.task'),
    headCheck('/mediapipe/pose_landmarker_lite.task'),
    headCheck('/mediapipe/wasm/vision_wasm_internal.wasm'),
  ]);
  return { handAssetOk, faceAssetOk, poseAssetOk, wasmAssetOk };
}

const SMOOTHING_ALPHA = 0.58;
const UI_FLUSH_INTERVAL_MS = 110; // ~9 Hz React UI sync while RAF runs at full camera cadence
const EMPTY_HANDS: TrackedHand[] = [];

interface SquareFrameProjection {
  canvas: HTMLCanvasElement;
  padX: number;
  padY: number;
  drawW: number;
  drawH: number;
}

/**
 * Renders a non-square video frame letterboxed/pillarboxed onto a square offscreen canvas
 * so MediaPipe Tasks Vision always receives a square ROI (avoiding NORM_RECT without
 * IMAGE_DIMENSIONS warnings across desktop landscape and Android portrait cameras).
 */
function prepareSquareVideoFrame(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement
): SquareFrameProjection | null {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (vw <= 0 || vh <= 0) return null;

  const maxDim = Math.max(vw, vh);
  const targetSize = Math.min(512, maxDim);
  if (canvas.width !== targetSize || canvas.height !== targetSize) {
    canvas.width = targetSize;
    canvas.height = targetSize;
  }

  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) return null;

  const drawW = vw / maxDim;
  const drawH = vh / maxDim;
  const padX = (1 - drawW) * 0.5;
  const padY = (1 - drawH) * 0.5;

  const dx = padX * targetSize;
  const dy = padY * targetSize;
  const dw = drawW * targetSize;
  const dh = drawH * targetSize;

  ctx.fillStyle = '#000000';
  if (padY > 0.001) {
    ctx.fillRect(0, 0, targetSize, Math.ceil(dy) + 1);
    ctx.fillRect(0, Math.floor(dy + dh) - 1, targetSize, targetSize - Math.floor(dy + dh) + 1);
  } else if (padX > 0.001) {
    ctx.fillRect(0, 0, Math.ceil(dx) + 1, targetSize);
    ctx.fillRect(Math.floor(dx + dw) - 1, 0, targetSize - Math.floor(dx + dw) + 1, targetSize);
  }
  ctx.drawImage(video, dx, dy, dw, dh);

  return { canvas, padX, padY, drawW, drawH };
}

function unmapLandmark(
  pt: { x: number; y: number; z: number },
  proj: SquareFrameProjection
): LandmarkPoint {
  return {
    x: (pt.x - proj.padX) / proj.drawW,
    y: (pt.y - proj.padY) / proj.drawH,
    z: pt.z / proj.drawW,
  };
}

function unmapFaceResult(
  raw: FaceLandmarkerResult,
  proj: SquareFrameProjection
): FaceLandmarkerResult {
  if (!raw.faceLandmarks || raw.faceLandmarks.length === 0) {
    return raw;
  }
  return {
    ...raw,
    faceLandmarks: raw.faceLandmarks.map((face) =>
      face.map((pt): NormalizedLandmark => ({
        x: (pt.x - proj.padX) / proj.drawW,
        y: (pt.y - proj.padY) / proj.drawH,
        z: pt.z / proj.drawW,
        visibility: pt.visibility ?? 1,
      }))
    ),
  };
}

function unmapPoseResult(
  raw: PoseLandmarkerResult,
  proj: SquareFrameProjection
): PoseLandmarkerResult {
  if (!raw.landmarks || raw.landmarks.length === 0) {
    return raw;
  }
  return {
    landmarks: raw.landmarks.map((pose) =>
      pose.map((pt): NormalizedLandmark => ({
        x: (pt.x - proj.padX) / proj.drawW,
        y: (pt.y - proj.padY) / proj.drawH,
        z: pt.z / proj.drawW,
        visibility: pt.visibility ?? 1,
      }))
    ),
    worldLandmarks: raw.worldLandmarks,
    segmentationMasks: raw.segmentationMasks,
    close: () => raw.close(),
  };
}

function smoothHands(
  prevHands: TrackedHand[],
  nextHands: TrackedHand[]
): { smoothed: TrackedHand[]; stabilityScore: number } {
  if (nextHands.length === 0) return { smoothed: EMPTY_HANDS, stabilityScore: 0 };
  if (prevHands.length === 0) return { smoothed: nextHands, stabilityScore: 85 };

  let totalJitter = 0;
  let jitterCount = 0;

  const smoothed = nextHands.map((nextHand, idx) => {
    const prev =
      prevHands.find((p) => p.handedness === nextHand.handedness) ?? prevHands[idx];
    if (!prev || prev.landmarks.length !== nextHand.landmarks.length) {
      return nextHand;
    }
    const smoothedLm: LandmarkPoint[] = nextHand.landmarks.map((pt, i) => {
      const old = prev.landmarks[i];
      if (i === 0 || i === 9 || i === 8) {
        totalJitter += Math.hypot(pt.x - old.x, pt.y - old.y);
        jitterCount += 1;
      }
      return {
        x: old.x + SMOOTHING_ALPHA * (pt.x - old.x),
        y: old.y + SMOOTHING_ALPHA * (pt.y - old.y),
        z: old.z + SMOOTHING_ALPHA * (pt.z - old.z),
      };
    });
    return { ...nextHand, landmarks: smoothedLm };
  });

  const avgDelta = jitterCount > 0 ? totalJitter / jitterCount : 0;
  const stabilityScore = Math.max(15, Math.min(99, Math.round(100 - avgDelta * 1300)));
  return { smoothed, stabilityScore };
}

function estimateLighting(
  video: HTMLVideoElement,
  sampleCanvas: HTMLCanvasElement
): TrackingDiagnostics['lightingStatus'] {
  const ctx = sampleCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx || video.videoWidth === 0 || video.videoHeight === 0) return 'unknown';
  ctx.drawImage(video, 0, 0, sampleCanvas.width, sampleCanvas.height);
  const data = ctx.getImageData(0, 0, sampleCanvas.width, sampleCanvas.height).data;
  let sum = 0;
  const pixels = data.length / 4;
  for (let i = 0; i < data.length; i += 4) {
    sum += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
  }
  const avg = sum / Math.max(1, pixels);
  if (avg < 45) return 'low_light';
  if (avg > 225) return 'overexposed';
  return 'good';
}

export function drawHandsOnCanvas(
  canvas: HTMLCanvasElement,
  hands: TrackedHand[],
  options: {
    mirrored: boolean;
    showSkeleton: boolean;
    showFaceOverlay?: boolean;
    showPoseOverlay?: boolean;
    showIndices: boolean;
    isTestBench?: boolean;
    face?: FaceMetrics;
    upperBody?: UpperBodyMetrics;
  }
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (options.isTestBench) {
    ctx.save();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    const step = 40;
    for (let x = step; x < w; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = step; y < h; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  const mapPt = (pt: LandmarkPoint) => ({
    x: (options.mirrored && !options.isTestBench ? 1 - pt.x : pt.x) * w,
    y: pt.y * h,
  });

  if (
    options.showPoseOverlay &&
    options.upperBody?.detected &&
    options.upperBody.landmarks.length >= 25
  ) {
    const poseLm = options.upperBody.landmarks;
    ctx.save();
    ctx.strokeStyle = 'rgba(14, 165, 233, 0.55)';
    ctx.lineWidth = 2.5;
    for (const [aIdx, bIdx] of UPPER_BODY_CONNECTIONS) {
      const a = poseLm[aIdx];
      const b = poseLm[bIdx];
      if (!a || !b) continue;
      const pa = mapPt(a);
      const pb = mapPt(b);
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
    }
    [11, 12, 13, 14, 15, 16].forEach((idx) => {
      const p = poseLm[idx];
      if (!p) return;
      const pt = mapPt(p);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = '#38BDF8';
      ctx.fill();
    });
    ctx.restore();
  }

  if (
    options.showFaceOverlay &&
    options.face?.detected &&
    options.face.landmarks.length >= 400
  ) {
    const fLm = options.face.landmarks;
    ctx.save();
    const lipRing = [
      61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61,
    ];
    ctx.strokeStyle = '#F59E0B';
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    lipRing.forEach((idx, i) => {
      const p = mapPt(fLm[idx]);
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.stroke();

    const eyeRings = [
      [33, 160, 158, 133, 153, 144, 33],
      [362, 385, 387, 263, 373, 380, 362],
    ];
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.78)';
    ctx.lineWidth = 1.25;
    for (const ring of eyeRings) {
      ctx.beginPath();
      ring.forEach((idx, i) => {
        const p = mapPt(fLm[idx]);
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.stroke();
    }

    const browPts = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 1];
    ctx.fillStyle = 'rgba(251, 191, 36, 0.85)';
    for (const idx of browPts) {
      const p = mapPt(fLm[idx]);
      ctx.beginPath();
      ctx.arc(p.x, p.y, 2.3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  if (!options.showSkeleton || hands.length === 0) return;

  hands.forEach((hand, handIdx) => {
    const colorLine = handIdx === 0 ? '#6366F1' : '#10B981';
    const colorDot = handIdx === 0 ? '#EEF2FF' : '#ECFDF5';
    const colorRing = handIdx === 0 ? '#4338CA' : '#047857';

    const mapped = hand.landmarks.map(mapPt);

    ctx.save();
    ctx.strokeStyle = colorLine;
    ctx.lineWidth = 2.75;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = mapped[startIdx];
      const b = mapped[endIdx];
      if (!a || !b) continue;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    let minX = w;
    let minY = h;
    let maxX = 0;
    let maxY = 0;
    for (const p of mapped) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
    const pad = 16;
    minX = Math.max(4, minX - pad);
    minY = Math.max(4, minY - pad);
    maxX = Math.min(w - 4, maxX + pad);
    maxY = Math.min(h - 4, maxY + pad);

    ctx.strokeStyle = colorLine;
    ctx.globalAlpha = 0.5;
    ctx.lineWidth = 1.25;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(minX, minY, maxX - minX, maxY - minY);
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    const tagText = `${hand.handedness} · ${Math.round(hand.score * 100)}%`;
    ctx.font = '600 11px "JetBrains Mono", monospace';
    const textWidth = ctx.measureText(tagText).width;
    const tagY = Math.max(18, minY - 6);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
    ctx.fillRect(minX, tagY - 15, textWidth + 12, 18);
    ctx.fillStyle = '#F8FAFC';
    ctx.fillText(tagText, minX + 6, tagY - 2);

    mapped.forEach((p, idx) => {
      const isTip = idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20;
      const radius = isTip ? 5.2 : idx === 0 ? 5.5 : 3.6;

      ctx.beginPath();
      ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
      ctx.fillStyle = colorDot;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = colorRing;
      ctx.stroke();

      if (options.showIndices) {
        ctx.font = '500 10px "JetBrains Mono", monospace';
        ctx.fillStyle = '#FFFFFF';
        ctx.strokeStyle = '#0F172A';
        ctx.lineWidth = 2.5;
        ctx.strokeText(String(idx), p.x + 7, p.y + 3);
        ctx.fillText(String(idx), p.x + 7, p.y + 3);
      }
    });

    ctx.restore();
  });
}

function detectViewportOrientation(): 'portrait' | 'landscape' {
  if (typeof window === 'undefined') return 'landscape';
  return window.innerHeight > window.innerWidth ? 'portrait' : 'landscape';
}

const INITIAL_DIAGNOSTICS: TrackingDiagnostics = {
  cameraStatus: 'idle',
  mediapipeStatus: 'idle',
  handModelStatus: 'idle',
  faceModelStatus: 'idle',
  poseModelStatus: 'idle',
  handsDetected: 0,
  faceDetected: false,
  poseDetected: false,
  landmarkCount: 0,
  faceLandmarkCount: 0,
  poseLandmarkCount: 0,
  trackingConfidence: 0,
  handIdentitySummary: 'None',
  landmarkStability: 0,
  cameraOrientation: detectViewportOrientation(),
  mirroringStatus: 'mirrored_selfie',
  recognitionReadiness: 'waiting_for_subject',
  facingModeActive: 'user',
  inferenceTimeMs: 0,
  fps: 0,
  resolution: '—',
  lightingStatus: 'unknown',
  handPresenceEvent: 'none',
  tabVisible: true,
};

function diagnosticsUiChanged(prev: TrackingDiagnostics, next: TrackingDiagnostics): boolean {
  return (
    prev.cameraStatus !== next.cameraStatus ||
    prev.mediapipeStatus !== next.mediapipeStatus ||
    prev.handModelStatus !== next.handModelStatus ||
    prev.faceModelStatus !== next.faceModelStatus ||
    prev.poseModelStatus !== next.poseModelStatus ||
    prev.handsDetected !== next.handsDetected ||
    prev.faceDetected !== next.faceDetected ||
    prev.poseDetected !== next.poseDetected ||
    prev.landmarkCount !== next.landmarkCount ||
    prev.trackingConfidence !== next.trackingConfidence ||
    prev.landmarkStability !== next.landmarkStability ||
    prev.cameraOrientation !== next.cameraOrientation ||
    prev.mirroringStatus !== next.mirroringStatus ||
    prev.recognitionReadiness !== next.recognitionReadiness ||
    prev.facingModeActive !== next.facingModeActive ||
    prev.fps !== next.fps ||
    prev.resolution !== next.resolution ||
    prev.lightingStatus !== next.lightingStatus ||
    prev.handPresenceEvent !== next.handPresenceEvent ||
    prev.tabVisible !== next.tabVisible ||
    Math.abs(prev.inferenceTimeMs - next.inferenceTimeMs) >= 1.5
  );
}

export function useHandTracker(options: UseHandTrackerOptions) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lightSampleCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const squareInputCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const mountedRef = useRef<boolean>(true);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const loopSessionRef = useRef<number>(0);
  const cameraStartTokenRef = useRef<number>(0);
  const cameraDesiredRef = useRef<boolean>(false);

  const lastVideoTimeRef = useRef<number>(-1);
  const lastDetectTimestampMsRef = useRef<number>(0);
  const smoothedHandsRef = useRef<TrackedHand[]>(EMPTY_HANDS);
  const prevHandsCountRef = useRef<number>(0);
  const selectedDeviceIdRef = useRef<string>('');
  const activeFacingModeRef = useRef<'user' | 'environment'>(options.preferredFacingMode);
  const testBenchPresetIdRef = useRef<string | null>(null);
  const tabVisibleRef = useRef<boolean>(true);

  const faceHeadMouthEngineRef = useRef(new FaceHeadMouthEngine());
  const upperBodyEngineRef = useRef(new UpperBodyPoseEngine());
  const latestUpperBodyRef = useRef<UpperBodyMetrics>(EMPTY_UPPER_BODY_METRICS);

  const frameSubscribersRef = useRef<Set<FrameSubscriber>>(new Set());
  const lastUiFlushMsRef = useRef<number>(0);
  const lastFlushedHadSubjectRef = useRef<boolean>(false);

  const fpsCounterRef = useRef<{ frames: number; lastStamp: number; frameIndex: number }>({
    frames: 0,
    lastStamp: performance.now(),
    frameIndex: 0,
  });

  const initialDiagnostics = useMemo<TrackingDiagnostics>(() => {
    const mpStatus = mediaPipeService.getStatus();
    return {
      ...INITIAL_DIAGNOSTICS,
      mediapipeStatus: mpStatus.mediapipeStatus,
      handModelStatus: mpStatus.handModelStatus,
      faceModelStatus: mpStatus.faceModelStatus,
      poseModelStatus: mpStatus.poseModelStatus,
      mirroringStatus: options.mirrored ? 'mirrored_selfie' : 'standard_unmirrored',
      facingModeActive: options.preferredFacingMode,
    };
  }, []);

  const latestTelemetryRef = useRef<LiveTelemetrySnapshot>({
    trackedHands: EMPTY_HANDS,
    lastRawHandedness: null,
    faceMetrics: EMPTY_FACE_METRICS,
    headMetrics: EMPTY_HEAD_METRICS,
    mouthMetrics: EMPTY_MOUTH_METRICS,
    upperBodyMetrics: EMPTY_UPPER_BODY_METRICS,
    diagnostics: initialDiagnostics,
    timestampMs: 0,
  });
  const lastFlushedDiagnosticsRef = useRef<TrackingDiagnostics>(initialDiagnostics);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [trackerError, setTrackerError] = useState<string | null>(null);
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [selectedDeviceId, setSelectedDeviceIdState] = useState<string>('');
  const [trackedHands, setTrackedHands] = useState<TrackedHand[]>(EMPTY_HANDS);
  const [lastRawHandedness, setLastRawHandedness] = useState<'Left' | 'Right' | null>(null);
  const [faceMetrics, setFaceMetrics] = useState<FaceMetrics>(EMPTY_FACE_METRICS);
  const [headMetrics, setHeadMetrics] = useState<HeadPoseMetrics>(EMPTY_HEAD_METRICS);
  const [mouthMetrics, setMouthMetrics] = useState<MouthMetrics>(EMPTY_MOUTH_METRICS);
  const [upperBodyMetrics, setUpperBodyMetrics] = useState<UpperBodyMetrics>(
    EMPTY_UPPER_BODY_METRICS
  );
  const [diagnostics, setDiagnostics] = useState<TrackingDiagnostics>(initialDiagnostics);
  const [testBenchPresetId, setTestBenchPresetId] = useState<string | null>(null);

  const optionsRef = useRef(options);
  optionsRef.current = options;

  const subscribeFrame = useCallback((listener: FrameSubscriber) => {
    frameSubscribersRef.current.add(listener);
    return () => {
      frameSubscribersRef.current.delete(listener);
    };
  }, []);

  const getLatestTelemetry = useCallback((): LiveTelemetrySnapshot => {
    return latestTelemetryRef.current;
  }, []);

  const emitTelemetryToSubscribers = useCallback((snap: LiveTelemetrySnapshot) => {
    latestTelemetryRef.current = snap;
    frameSubscribersRef.current.forEach((fn) => fn(snap));
  }, []);

  const flushUiSnapshot = useCallback((snap: LiveTelemetrySnapshot, force = false) => {
    if (!mountedRef.current) return;

    const hasSubject =
      snap.trackedHands.length > 0 ||
      snap.faceMetrics.detected ||
      snap.upperBodyMetrics.detected;

    // Update React UI states cleanly without allocating redundant empty arrays/objects
    if (hasSubject || lastFlushedHadSubjectRef.current || force) {
      setTrackedHands(snap.trackedHands.length > 0 ? snap.trackedHands : EMPTY_HANDS);
      setLastRawHandedness((prev) =>
        prev === snap.lastRawHandedness ? prev : snap.lastRawHandedness
      );
      setFaceMetrics(snap.faceMetrics.detected ? snap.faceMetrics : EMPTY_FACE_METRICS);
      setHeadMetrics(snap.headMetrics.detected ? snap.headMetrics : EMPTY_HEAD_METRICS);
      setMouthMetrics(snap.mouthMetrics.detected ? snap.mouthMetrics : EMPTY_MOUTH_METRICS);
      setUpperBodyMetrics(
        snap.upperBodyMetrics.detected ? snap.upperBodyMetrics : EMPTY_UPPER_BODY_METRICS
      );
      lastFlushedHadSubjectRef.current = hasSubject;
    }

    lastFlushedDiagnosticsRef.current = snap.diagnostics;
    setDiagnostics((prev) => {
      const merged: TrackingDiagnostics = {
        ...prev,
        ...snap.diagnostics,
      };
      if (!force && !diagnosticsUiChanged(prev, merged)) {
        return prev;
      }
      return merged;
    });
  }, []);

  const setSelectedDeviceId = useCallback((id: string) => {
    selectedDeviceIdRef.current = id;
    setSelectedDeviceIdState(id);
  }, []);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      if (!mountedRef.current) return;
      const cams = list
        .filter((d) => d.kind === 'videoinput')
        .map((d, i) => ({
          deviceId: d.deviceId,
          label: d.label || `Camera ${i + 1}`,
        }));
      setDevices(cams);
      if (cams.length > 0 && !selectedDeviceIdRef.current) {
        const frontMatch = cams.find((c) => /front|user|selfie|facetime/i.test(c.label));
        if (frontMatch) {
          selectedDeviceIdRef.current = frontMatch.deviceId;
          setSelectedDeviceIdState(frontMatch.deviceId);
        }
      }
    } catch (err) {
      console.warn('Could not enumerate camera devices:', err);
    }
  }, []);

  const initLandmarker = useCallback(async () => {
    if (mountedRef.current) {
      setTrackerError(null);
    }
    const { handLandmarker } = await mediaPipeService.ensureInitialized();
    return handLandmarker;
  }, []);

  const stopCamera = useCallback(() => {
    cameraDesiredRef.current = false;
    cameraStartTokenRef.current += 1;
    loopSessionRef.current += 1;

    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    lastVideoTimeRef.current = -1;
    smoothedHandsRef.current = EMPTY_HANDS;
    prevHandsCountRef.current = 0;
    faceHeadMouthEngineRef.current.reset();
    latestUpperBodyRef.current = EMPTY_UPPER_BODY_METRICS;

    if (canvasRef.current && !testBenchPresetIdRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }

    const mpStatus = mediaPipeService.getStatus();
    const idleDiagnostics: TrackingDiagnostics = {
      ...latestTelemetryRef.current.diagnostics,
      mediapipeStatus: mpStatus.mediapipeStatus,
      handModelStatus: mpStatus.handModelStatus,
      faceModelStatus: mpStatus.faceModelStatus,
      poseModelStatus: mpStatus.poseModelStatus,
      cameraStatus: 'idle',
      handsDetected: 0,
      faceDetected: false,
      poseDetected: false,
      landmarkCount: 0,
      faceLandmarkCount: 0,
      poseLandmarkCount: 0,
      trackingConfidence: 0,
      handIdentitySummary: 'None',
      landmarkStability: 0,
      recognitionReadiness: 'waiting_for_subject',
      inferenceTimeMs: 0,
      fps: 0,
      resolution: '—',
      lightingStatus: 'unknown',
      handPresenceEvent: 'none',
    };

    if (!testBenchPresetIdRef.current) {
      const resetSnap: LiveTelemetrySnapshot = {
        trackedHands: EMPTY_HANDS,
        lastRawHandedness: null,
        faceMetrics: EMPTY_FACE_METRICS,
        headMetrics: EMPTY_HEAD_METRICS,
        mouthMetrics: EMPTY_MOUTH_METRICS,
        upperBodyMetrics: EMPTY_UPPER_BODY_METRICS,
        diagnostics: idleDiagnostics,
        timestampMs: performance.now(),
      };
      emitTelemetryToSubscribers(resetSnap);
      if (mountedRef.current) {
        flushUiSnapshot(resetSnap, true);
      }
    } else if (mountedRef.current) {
      setDiagnostics(idleDiagnostics);
    }

    if (mountedRef.current) {
      setCameraActive(false);
    }
  }, [emitTelemetryToSubscribers, flushUiSnapshot]);

  const startLoop = useCallback(() => {
    const sessionId = ++loopSessionRef.current;
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    if (!lightSampleCanvasRef.current && typeof document !== 'undefined') {
      const c = document.createElement('canvas');
      c.width = 32;
      c.height = 18;
      lightSampleCanvasRef.current = c;
    }
    if (!squareInputCanvasRef.current && typeof document !== 'undefined') {
      const sq = document.createElement('canvas');
      sq.width = 640;
      sq.height = 640;
      squareInputCanvasRef.current = sq;
    }

    const step = () => {
      if (!mountedRef.current) return;
      if (loopSessionRef.current !== sessionId) return;
      if (!streamRef.current) return;
      if (!tabVisibleRef.current) {
        rafRef.current = null;
        return;
      }

      const video = videoRef.current;
      const canvas = canvasRef.current;
      const handLm = mediaPipeService.getHandLandmarker();
      const faceLm = mediaPipeService.getFaceLandmarker();
      const poseLm = mediaPipeService.getPoseLandmarker();

      if (
        video &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        video.videoHeight > 0 &&
        !video.paused &&
        !video.ended
      ) {
        if (canvas && (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight)) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        if (handLm && video.currentTime !== lastVideoTimeRef.current) {
          lastVideoTimeRef.current = video.currentTime;
          const t0 = performance.now();
          const detectStamp = Math.max(t0, lastDetectTimestampMsRef.current + 0.1);
          lastDetectTimestampMsRef.current = detectStamp;

          const squareProj = squareInputCanvasRef.current
            ? prepareSquareVideoFrame(video, squareInputCanvasRef.current)
            : null;
          const inferSource: HTMLCanvasElement | HTMLVideoElement = squareProj
            ? squareProj.canvas
            : video;

          const ch = optionsRef.current.channels;
          const cal = optionsRef.current.calibration ?? DEFAULT_CALIBRATION;
          const isMirroredSelfie =
            optionsRef.current.mirrored && activeFacingModeRef.current === 'user';

          let smoothed: TrackedHand[] = EMPTY_HANDS;
          let stabilityScore = 0;
          let rawHandedness: 'Left' | 'Right' | null = null;

          // A. Hand Landmarker
          if (ch.hand || ch.twoHand) {
            const handRes = handLm.detectForVideo(inferSource, detectStamp);
            const rawList = handRes.landmarks ?? [];
            if (rawList.length > 0) {
              const firstRawCat = handRes.handedness?.[0]?.[0]?.categoryName;
              rawHandedness = firstRawCat === 'Left' ? 'Left' : 'Right';
            }

            const rawHands: TrackedHand[] = rawList.map((lmList, idx) => {
              const cat = handRes.handedness?.[idx]?.[0];
              const rawName: 'Left' | 'Right' = cat?.categoryName === 'Left' ? 'Left' : 'Right';
              const shouldSwap =
                activeFacingModeRef.current === 'user' && cal.swapHandedness;
              const canonicalHandedness: 'Left' | 'Right' = shouldSwap
                ? rawName === 'Left'
                  ? 'Right'
                  : 'Left'
                : rawName;

              return {
                landmarks: lmList.map((p) =>
                  squareProj ? unmapLandmark(p, squareProj) : { x: p.x, y: p.y, z: p.z }
                ),
                worldLandmarks: (handRes.worldLandmarks?.[idx] ?? []).map((p) => ({
                  x: p.x,
                  y: p.y,
                  z: p.z,
                })),
                handedness: canonicalHandedness,
                score: cat?.score ?? 0,
              };
            });

            const res = smoothHands(smoothedHandsRef.current, rawHands);
            smoothed = res.smoothed;
            stabilityScore = res.stabilityScore;
            smoothedHandsRef.current = smoothed;
          } else {
            smoothedHandsRef.current = EMPTY_HANDS;
          }

          // B. Face, Head Pose & Mouth Landmarker
          let nextFace = EMPTY_FACE_METRICS;
          let nextHead = EMPTY_HEAD_METRICS;
          let nextMouth = EMPTY_MOUTH_METRICS;
          if (faceLm && (ch.face || ch.head || ch.mouth)) {
            const rawFaceRes = faceLm.detectForVideo(inferSource, detectStamp);
            const faceRes = squareProj ? unmapFaceResult(rawFaceRes, squareProj) : rawFaceRes;
            const analyzed = faceHeadMouthEngineRef.current.process(
              faceRes,
              detectStamp,
              optionsRef.current.gestureSensitivity,
              cal,
              isMirroredSelfie
            );
            nextFace = ch.face ? analyzed.face : EMPTY_FACE_METRICS;
            nextHead = ch.head ? analyzed.head : EMPTY_HEAD_METRICS;
            nextMouth = ch.mouth ? analyzed.mouth : EMPTY_MOUTH_METRICS;
          }

          // C. Upper-Body Pose Landmarker (staggered every 2nd frame for mobile smoothness)
          let nextPose = latestUpperBodyRef.current;
          if (!ch.pose) {
            nextPose = EMPTY_UPPER_BODY_METRICS;
          } else if (poseLm && fpsCounterRef.current.frameIndex % 2 === 0) {
            const rawPoseRes = poseLm.detectForVideo(inferSource, detectStamp);
            const poseRes = squareProj ? unmapPoseResult(rawPoseRes, squareProj) : rawPoseRes;
            nextPose = upperBodyEngineRef.current.process(poseRes, smoothed);
          }
          latestUpperBodyRef.current = nextPose;

          const inferMs = Math.round((performance.now() - t0) * 10) / 10;

          // Draw full-rate canvas overlay directly without triggering React renders
          if (canvas) {
            drawHandsOnCanvas(canvas, smoothed, {
              mirrored: optionsRef.current.mirrored,
              showSkeleton: optionsRef.current.showSkeleton,
              showFaceOverlay: optionsRef.current.showFaceOverlay,
              showPoseOverlay: optionsRef.current.showPoseOverlay,
              showIndices: optionsRef.current.showLandmarkIndices,
              isTestBench: false,
              face: nextFace,
              upperBody: nextPose,
            });
          }

          const prevCount = prevHandsCountRef.current;
          const nextCount = smoothed.length;
          prevHandsCountRef.current = nextCount;

          let presenceEvent: TrackingDiagnostics['handPresenceEvent'] = 'none';
          if (prevCount === 0 && nextCount > 0) presenceEvent = 'entered';
          else if (nextCount > 0) presenceEvent = 'tracking';
          else if (prevCount > 0 && nextCount === 0) presenceEvent = 'left';

          const avgConfidence =
            nextCount > 0
              ? Math.round(
                  (smoothed.reduce((acc, h) => acc + h.score, 0) / nextCount) * 100
                ) / 100
              : nextFace.detected
                ? nextFace.confidence
                : 0;

          const handIdentitySummary =
            nextCount > 0
              ? smoothed
                  .map((h) => `${h.handedness} (${Math.round(h.score * 100)}%)`)
                  .join(', ')
              : 'No hand';

          const landmarkCount = smoothed.reduce((acc, h) => acc + h.landmarks.length, 0);

          fpsCounterRef.current.frames += 1;
          fpsCounterRef.current.frameIndex += 1;

          let nextLighting = latestTelemetryRef.current.diagnostics.lightingStatus;
          if (fpsCounterRef.current.frameIndex % 25 === 1 && lightSampleCanvasRef.current) {
            nextLighting = estimateLighting(video, lightSampleCanvasRef.current);
          }

          const nowMs = performance.now();
          const elapsed = nowMs - fpsCounterRef.current.lastStamp;
          let computedFps = latestTelemetryRef.current.diagnostics.fps;
          if (elapsed >= 600) {
            computedFps = Math.round((fpsCounterRef.current.frames * 1000) / elapsed);
            fpsCounterRef.current.frames = 0;
            fpsCounterRef.current.lastStamp = nowMs;
          }

          const streamOrient: 'portrait' | 'landscape' =
            video.videoHeight > video.videoWidth ? 'portrait' : 'landscape';

          const readiness: TrackingDiagnostics['recognitionReadiness'] =
            nextCount > 0 || nextFace.detected ? 'ready' : 'waiting_for_subject';

          const mpStatus = mediaPipeService.getStatus();
          const nextDiagnostics: TrackingDiagnostics = {
            ...latestTelemetryRef.current.diagnostics,
            mediapipeStatus: mpStatus.mediapipeStatus,
            handModelStatus: mpStatus.handModelStatus,
            faceModelStatus: mpStatus.faceModelStatus,
            poseModelStatus: mpStatus.poseModelStatus,
            cameraStatus: 'active',
            handsDetected: nextCount,
            faceDetected: nextFace.detected,
            poseDetected: nextPose.detected,
            landmarkCount,
            faceLandmarkCount: nextFace.landmarkCount,
            poseLandmarkCount: nextPose.landmarkCount,
            trackingConfidence: avgConfidence,
            handIdentitySummary,
            landmarkStability: nextCount > 0 ? stabilityScore : nextFace.detected ? 92 : 0,
            cameraOrientation: streamOrient,
            mirroringStatus: optionsRef.current.mirrored
              ? 'mirrored_selfie'
              : 'standard_unmirrored',
            recognitionReadiness: readiness,
            facingModeActive: activeFacingModeRef.current,
            inferenceTimeMs: inferMs,
            fps: computedFps,
            resolution: `${video.videoWidth}×${video.videoHeight}`,
            lightingStatus: nextLighting,
            handPresenceEvent: presenceEvent,
            tabVisible: true,
          };

          const snapshot: LiveTelemetrySnapshot = {
            trackedHands: smoothed,
            lastRawHandedness: rawHandedness,
            faceMetrics: nextFace,
            headMetrics: nextHead,
            mouthMetrics: nextMouth,
            upperBodyMetrics: nextPose,
            diagnostics: nextDiagnostics,
            timestampMs: detectStamp,
          };

          // 1. Always push full-rate snapshot to RecognitionPipeline ref subscribers
          emitTelemetryToSubscribers(snapshot);

          // 2. Throttle React UI state updates (~9 Hz or immediately on discrete presence events)
          const presenceChanged =
            presenceEvent === 'entered' ||
            presenceEvent === 'left' ||
            prevDiagnosticsChanged(
              lastFlushedDiagnosticsRef.current,
              nextDiagnostics,
              lastUiFlushMsRef.current,
              nowMs
            );
          if (presenceChanged) {
            lastUiFlushMsRef.current = nowMs;
            flushUiSnapshot(snapshot, false);
          }
        }
      }

      if (mountedRef.current && loopSessionRef.current === sessionId && streamRef.current && tabVisibleRef.current) {
        rafRef.current = requestAnimationFrame(step);
      }
    };

    rafRef.current = requestAnimationFrame(step);
  }, [emitTelemetryToSubscribers, flushUiSnapshot]);

  const startCamera = useCallback(
    async (overrideDeviceId?: string, overrideFacingMode?: 'user' | 'environment') => {
      if (!mountedRef.current) return;
      const startToken = ++cameraStartTokenRef.current;
      cameraDesiredRef.current = true;

      setCameraError(null);
      testBenchPresetIdRef.current = null;
      setTestBenchPresetId(null);
      setDiagnostics((prev) => ({
        ...prev,
        cameraStatus: 'starting',
        recognitionReadiness: 'warming_up',
      }));

      if (!navigator.mediaDevices?.getUserMedia) {
        setDiagnostics((prev) => ({
          ...prev,
          cameraStatus: 'error',
          recognitionReadiness: 'error',
        }));
        setCameraError('Webcam API (getUserMedia) is unavailable in this browser context.');
        return;
      }

      try {
        await initLandmarker();
        if (!mountedRef.current || cameraStartTokenRef.current !== startToken || !cameraDesiredRef.current) {
          return;
        }

        if (streamRef.current) {
          streamRef.current.getTracks().forEach((t) => t.stop());
          streamRef.current = null;
        }

        const facing = overrideFacingMode ?? optionsRef.current.preferredFacingMode ?? 'user';
        activeFacingModeRef.current = facing;

        const targetDeviceId =
          overrideFacingMode !== undefined
            ? undefined
            : overrideDeviceId || selectedDeviceIdRef.current;

        const videoConstraints: MediaTrackConstraints = targetDeviceId
          ? {
              deviceId: { ideal: targetDeviceId },
              width: { ideal: 960, max: 1280 },
              height: { ideal: 720, max: 960 },
              frameRate: { ideal: 30, max: 30 },
            }
          : {
              facingMode: { ideal: facing },
              width: { ideal: 960, max: 1280 },
              height: { ideal: 720, max: 960 },
              frameRate: { ideal: 30, max: 30 },
            };

        let stream: MediaStream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: videoConstraints,
            audio: false,
          });
        } catch {
          stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: facing },
            audio: false,
          });
        }

        if (!mountedRef.current || cameraStartTokenRef.current !== startToken || !cameraDesiredRef.current) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        streamRef.current = stream;
        if (overrideDeviceId) {
          selectedDeviceIdRef.current = overrideDeviceId;
          setSelectedDeviceIdState(overrideDeviceId);
        }

        const vTrack = stream.getVideoTracks()[0];
        const trackSettings = vTrack?.getSettings?.();
        if (trackSettings?.facingMode === 'environment' || trackSettings?.facingMode === 'user') {
          activeFacingModeRef.current = trackSettings.facingMode;
        }

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch((err) => {
            console.warn('Video play retry deferred until loadedmetadata:', err);
          });
        }

        if (!mountedRef.current || cameraStartTokenRef.current !== startToken || !cameraDesiredRef.current) {
          return;
        }

        setCameraActive(true);
        setDiagnostics((prev) => ({
          ...prev,
          cameraStatus: 'active',
          facingModeActive: activeFacingModeRef.current,
          recognitionReadiness: 'waiting_for_subject',
        }));
        await refreshDevices();
        if (mountedRef.current && cameraStartTokenRef.current === startToken && cameraDesiredRef.current) {
          startLoop();
        }
      } catch (err) {
        if (!mountedRef.current || cameraStartTokenRef.current !== startToken) return;
        const msg =
          err instanceof Error
            ? err.message
            : 'Camera access was denied or no webcam device was found.';
        const denied =
          msg.toLowerCase().includes('permission') ||
          msg.toLowerCase().includes('denied') ||
          msg.toLowerCase().includes('notallowed');
        setDiagnostics((prev) => ({
          ...prev,
          cameraStatus: denied ? 'permission_denied' : 'error',
          recognitionReadiness: 'error',
        }));
        setCameraError(
          denied
            ? 'Camera permission denied. Allow camera access in your browser address bar and retry.'
            : msg
        );
        setCameraActive(false);
      }
    },
    [initLandmarker, refreshDevices, startLoop]
  );

  const activateTestBenchPose = useCallback(
    (presetId: string | null) => {
      if (streamRef.current) {
        stopCamera();
      }
      testBenchPresetIdRef.current = presetId;
      setTestBenchPresetId(presetId);

      if (!presetId) {
        const emptySnap: LiveTelemetrySnapshot = {
          trackedHands: EMPTY_HANDS,
          lastRawHandedness: null,
          faceMetrics: EMPTY_FACE_METRICS,
          headMetrics: EMPTY_HEAD_METRICS,
          mouthMetrics: EMPTY_MOUTH_METRICS,
          upperBodyMetrics: EMPTY_UPPER_BODY_METRICS,
          diagnostics: {
            ...latestTelemetryRef.current.diagnostics,
            handsDetected: 0,
            landmarkCount: 0,
            trackingConfidence: 0,
            handIdentitySummary: 'None',
            landmarkStability: 0,
            handPresenceEvent: 'none',
          },
          timestampMs: performance.now(),
        };
        emitTelemetryToSubscribers(emptySnap);
        flushUiSnapshot(emptySnap, true);
        if (canvasRef.current) {
          const ctx = canvasRef.current.getContext('2d');
          ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
        }
        return;
      }

      const preset = SYNTHETIC_POSE_PRESETS.find((p) => p.id === presetId);
      if (!preset) return;

      const simSnap: LiveTelemetrySnapshot = {
        trackedHands: preset.hands,
        lastRawHandedness: preset.hands[0]?.handedness ?? null,
        faceMetrics: EMPTY_FACE_METRICS,
        headMetrics: EMPTY_HEAD_METRICS,
        mouthMetrics: EMPTY_MOUTH_METRICS,
        upperBodyMetrics: EMPTY_UPPER_BODY_METRICS,
        diagnostics: {
          ...latestTelemetryRef.current.diagnostics,
          handsDetected: preset.hands.length,
          landmarkCount: preset.hands.reduce((acc, h) => acc + h.landmarks.length, 0),
          trackingConfidence: 0.99,
          handIdentitySummary: preset.hands.map((h) => `${h.handedness} (Simulated)`).join(', '),
          landmarkStability: 100,
          recognitionReadiness: 'ready',
          handPresenceEvent: 'tracking',
        },
        timestampMs: performance.now(),
      };
      emitTelemetryToSubscribers(simSnap);
      flushUiSnapshot(simSnap, true);

      if (canvasRef.current) {
        if (canvasRef.current.width === 0) {
          canvasRef.current.width = 960;
          canvasRef.current.height = 540;
        }
        drawHandsOnCanvas(canvasRef.current, preset.hands, {
          mirrored: false,
          showSkeleton: optionsRef.current.showSkeleton,
          showIndices: optionsRef.current.showLandmarkIndices,
          isTestBench: true,
        });
      }
    },
    [emitTelemetryToSubscribers, flushUiSnapshot, stopCamera]
  );

  const markHeadMovementCommitted = useCallback(() => {
    faceHeadMouthEngineRef.current.markHeadMovementCommitted();
  }, []);

  const recordChannelConfirmation = useCallback(
    (channel: 'face' | 'head' | 'mouth', text: string) => {
      faceHeadMouthEngineRef.current.setConfirmedFeedback(channel, text);
    },
    []
  );

  useEffect(() => {
    if (testBenchPresetId && !cameraActive && canvasRef.current) {
      const preset = SYNTHETIC_POSE_PRESETS.find((p) => p.id === testBenchPresetId);
      if (preset) {
        drawHandsOnCanvas(canvasRef.current, preset.hands, {
          mirrored: false,
          showSkeleton: options.showSkeleton,
          showIndices: options.showLandmarkIndices,
          isTestBench: true,
        });
      }
    }
  }, [testBenchPresetId, cameraActive, options.showSkeleton, options.showLandmarkIndices]);

  const attachVideoElement = useCallback((el: HTMLVideoElement | null) => {
    videoRef.current = el;
    if (el && streamRef.current) {
      el.srcObject = streamRef.current;
      void el.play().catch((err) => {
        console.warn('Video element play failed on attach:', err);
      });
    }
  }, []);

  const attachCanvasElement = useCallback((el: HTMLCanvasElement | null) => {
    canvasRef.current = el;
    if (el && testBenchPresetIdRef.current && !streamRef.current) {
      el.width = 960;
      el.height = 540;
      const preset = SYNTHETIC_POSE_PRESETS.find(
        (p) => p.id === testBenchPresetIdRef.current
      );
      if (preset) {
        drawHandsOnCanvas(el, preset.hands, {
          mirrored: false,
          showSkeleton: optionsRef.current.showSkeleton,
          showIndices: optionsRef.current.showLandmarkIndices,
          isTestBench: true,
        });
      }
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void refreshDevices();

    const unsubMp = mediaPipeService.subscribe((mpSnap) => {
      if (!mountedRef.current) return;
      if (mpSnap.error) {
        setTrackerError(mpSnap.error);
      }
      setDiagnostics((prev) => {
        if (
          prev.mediapipeStatus === mpSnap.mediapipeStatus &&
          prev.handModelStatus === mpSnap.handModelStatus &&
          prev.faceModelStatus === mpSnap.faceModelStatus &&
          prev.poseModelStatus === mpSnap.poseModelStatus
        ) {
          return prev;
        }
        return {
          ...prev,
          mediapipeStatus: mpSnap.mediapipeStatus,
          handModelStatus: mpSnap.handModelStatus,
          faceModelStatus: mpSnap.faceModelStatus,
          poseModelStatus: mpSnap.poseModelStatus,
          recognitionReadiness:
            mpSnap.mediapipeStatus === 'error'
              ? 'error'
              : mpSnap.mediapipeStatus === 'initializing'
                ? 'warming_up'
                : prev.recognitionReadiness,
        };
      });
    });

    const onOrientationOrResize = () => {
      if (!mountedRef.current) return;
      const nextOrient = detectViewportOrientation();
      setDiagnostics((prev) =>
        prev.cameraOrientation === nextOrient ? prev : { ...prev, cameraOrientation: nextOrient }
      );
    };

    const onVisibilityChange = () => {
      if (!mountedRef.current) return;
      const visible = document.visibilityState === 'visible';
      tabVisibleRef.current = visible;
      if (!visible) {
        if (rafRef.current !== null) {
          cancelAnimationFrame(rafRef.current);
          rafRef.current = null;
        }
        setDiagnostics((prev) => ({
          ...prev,
          tabVisible: false,
          recognitionReadiness: 'paused',
        }));
      } else {
        const track = streamRef.current?.getVideoTracks()[0];
        if (cameraDesiredRef.current && (!streamRef.current || !track || track.readyState === 'ended')) {
          void startCamera(selectedDeviceIdRef.current, activeFacingModeRef.current);
        } else if (cameraDesiredRef.current && streamRef.current) {
          setDiagnostics((prev) => ({
            ...prev,
            tabVisible: true,
            recognitionReadiness: 'waiting_for_subject',
          }));
          startLoop();
        } else {
          setDiagnostics((prev) => ({
            ...prev,
            tabVisible: true,
            recognitionReadiness: 'waiting_for_subject',
          }));
        }
      }
    };

    window.addEventListener('resize', onOrientationOrResize);
    window.addEventListener('orientationchange', onOrientationOrResize);
    document.addEventListener('visibilitychange', onVisibilityChange);

    return () => {
      mountedRef.current = false;
      unsubMp();
      window.removeEventListener('resize', onOrientationOrResize);
      window.removeEventListener('orientationchange', onOrientationOrResize);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      cameraDesiredRef.current = false;
      cameraStartTokenRef.current += 1;
      loopSessionRef.current += 1;
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      // Shared MediaPipe graphs are retained in mediaPipeService for fast reuse across views
    };
  }, [refreshDevices, startCamera, startLoop]);

  return useMemo(
    () => ({
      attachVideoElement,
      attachCanvasElement,
      initLandmarker,
      cameraActive,
      cameraError,
      trackerError,
      devices,
      selectedDeviceId,
      setSelectedDeviceId,
      trackedHands,
      lastRawHandedness,
      faceMetrics,
      headMetrics,
      mouthMetrics,
      upperBodyMetrics,
      diagnostics,
      testBenchPresetId,
      startCamera,
      stopCamera,
      activateTestBenchPose,
      markHeadMovementCommitted,
      recordChannelConfirmation,
      subscribeFrame,
      getLatestTelemetry,
    }),
    [
      attachVideoElement,
      attachCanvasElement,
      initLandmarker,
      cameraActive,
      cameraError,
      trackerError,
      devices,
      selectedDeviceId,
      setSelectedDeviceId,
      trackedHands,
      lastRawHandedness,
      faceMetrics,
      headMetrics,
      mouthMetrics,
      upperBodyMetrics,
      diagnostics,
      testBenchPresetId,
      startCamera,
      stopCamera,
      activateTestBenchPose,
      markHeadMovementCommitted,
      recordChannelConfirmation,
      subscribeFrame,
      getLatestTelemetry,
    ]
  );
}

function prevDiagnosticsChanged(
  prev: TrackingDiagnostics,
  next: TrackingDiagnostics,
  lastUiFlushMs: number,
  nowMs: number
): boolean {
  if (prev.recognitionReadiness !== next.recognitionReadiness) return true;
  if (prev.resolution !== next.resolution) return true;
  if (prev.handsDetected !== next.handsDetected) return true;
  if (prev.faceDetected !== next.faceDetected) return true;
  if (prev.poseDetected !== next.poseDetected) return true;
  if (nowMs - lastUiFlushMs < UI_FLUSH_INTERVAL_MS) return false;
  return diagnosticsUiChanged(prev, next);
}
