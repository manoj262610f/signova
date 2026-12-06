import type {
  FaceMetrics,
  FaceProximityZone,
  FingerStateSummary,
  HandMovementSemantic,
  HandSequenceTelemetry,
  HeadPoseMetrics,
  InputChannel,
  LandmarkPoint,
  MotionDirection,
  MouthMetrics,
  PersonalCalibration,
  RecognitionPrediction,
  TemporalMotionSummary,
  TrackedHand,
  UpperBodyMetrics,
} from '../types/signova';

export const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [0, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [0, 13], [13, 14], [14, 15], [15, 16],// Ring
  [0, 17], [17, 18], [18, 19], [19, 20],// Pinky
  [5, 9], [9, 13], [13, 17],            // Palm bridge
];

export const HAND_FEATURE_DIM = 91;
export const MULTIMODAL_CONTEXT_DIM = 16;
export const FEATURE_VECTOR_LENGTH = HAND_FEATURE_DIM + MULTIMODAL_CONTEXT_DIM; // 107 dims

export interface TemporalFrame {
  hands: TrackedHand[];
  timestamp: number;
}

export interface MultimodalFeatureContext {
  face?: FaceMetrics;
  head?: HeadPoseMetrics;
  mouth?: MouthMetrics;
  upperBody?: UpperBodyMetrics;
}

export interface ExtensibleGestureRule {
  id: string;
  label: string;
  spokenText: string;
  channel: InputChannel;
  gestureType: 'static' | 'dynamic';
  evaluate: (
    hands: TrackedHand[],
    fingers: FingerStateSummary,
    motion: TemporalMotionSummary
  ) => { confidence: number; reasoning: string } | null;
}

const CUSTOM_REGISTRY_RULES: ExtensibleGestureRule[] = [];

export function registerGestureRule(rule: ExtensibleGestureRule): void {
  const idx = CUSTOM_REGISTRY_RULES.findIndex((r) => r.id === rule.id);
  if (idx >= 0) CUSTOM_REGISTRY_RULES[idx] = rule;
  else CUSTOM_REGISTRY_RULES.push(rule);
}

export function getRegisteredGestureRules(): ExtensibleGestureRule[] {
  return [...CUSTOM_REGISTRY_RULES];
}

function dist3D(a: LandmarkPoint, b: LandmarkPoint): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z ?? 0) - (b.z ?? 0);
  return Math.hypot(dx, dy, dz);
}

function dist2D(a: LandmarkPoint, b: LandmarkPoint): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function jointCosine(a: LandmarkPoint, b: LandmarkPoint, c: LandmarkPoint): number {
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v1z = (a.z ?? 0) - (b.z ?? 0);

  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const v2z = (c.z ?? 0) - (b.z ?? 0);

  const mag1 = Math.hypot(v1x, v1y, v1z) || 1e-6;
  const mag2 = Math.hypot(v2x, v2y, v2z) || 1e-6;

  return (v1x * v2x + v1y * v2y + v1z * v2z) / (mag1 * mag2);
}

function computeHandRollRad(lm: LandmarkPoint[]): number {
  const dx = lm[9].x - lm[0].x;
  const dy = lm[9].y - lm[0].y;
  return Math.atan2(dx, -dy);
}

function normalizeHandRotationAndScale(lm: LandmarkPoint[]): {
  points: LandmarkPoint[];
  palmScale: number;
  rollRad: number;
} {
  const wrist = lm[0];
  const palmScale = Math.max(dist3D(wrist, lm[9]), 0.04);
  const rollRad = computeHandRollRad(lm);
  const cosA = Math.cos(-rollRad);
  const sinA = Math.sin(-rollRad);

  const points: LandmarkPoint[] = lm.map((p) => {
    const dx = (p.x - wrist.x) / palmScale;
    const dy = (p.y - wrist.y) / palmScale;
    const dz = ((p.z ?? 0) - (wrist.z ?? 0)) / palmScale;
    return {
      x: dx * cosA - dy * sinA,
      y: dx * sinA + dy * cosA,
      z: dz,
    };
  });

  return { points, palmScale, rollRad };
}

function encodeContextDims(ctx?: MultimodalFeatureContext): number[] {
  if (!ctx) return new Array<number>(MULTIMODAL_CONTEXT_DIM).fill(0);
  const f = ctx.face;
  const h = ctx.head;
  const m = ctx.mouth;
  const b = ctx.upperBody;
  return [
    h?.detected ? h.pitchDeg / 60 : 0,
    h?.detected ? h.yawDeg / 60 : 0,
    h?.detected ? h.rollDeg / 60 : 0,
    f?.detected ? f.smileScore : 0,
    f?.detected ? f.eyebrowRaiseScore : 0,
    f?.detected ? f.eyebrowFurrowScore : 0,
    f?.detected ? f.eyeCloseScore : 0,
    m?.detected ? Math.min(1, m.apertureRatio * 2) : 0,
    m?.detected ? Math.min(1, m.widthRatio) : 0,
    m?.detected ? Math.min(1, m.lipVelocity) : 0,
    f?.detected ? Math.min(1, f.cheekRaiseScore) : 0,
    b?.detected && b.leftArmRaised ? 1 : 0,
    b?.detected && b.rightArmRaised ? 1 : 0,
    b?.detected && b.handsNearChest ? 1 : 0,
    b?.detected && b.handsNearFace ? 1 : 0,
    b?.detected ? (b.torsoLean === 'left' ? -1 : b.torsoLean === 'right' ? 1 : 0) : 0,
  ];
}

/**
 * Extracts 107 normalized multimodal features (91 hand + motion dims, 16 face/head/mouth/pose dims).
 * Supports hand-only frames, multimodal frames, or face/head/mouth frames when no hand is visible.
 */
export function extractFeatureVector(
  hands: TrackedHand[],
  motionFeatures?: number[],
  context?: MultimodalFeatureContext
): number[] | null {
  const hasHand = Boolean(hands && hands.length > 0 && hands[0].landmarks?.length >= 21);
  const hasFaceOrPose = Boolean(
    context?.face?.detected || context?.head?.detected || context?.mouth?.detected || context?.upperBody?.detected
  );

  if (!hasHand && !hasFaceOrPose) return null;

  const features: number[] = [];

  if (hasHand) {
    const lm = hands[0].landmarks;
    const { points, rollRad } = normalizeHandRotationAndScale(lm);

    for (let i = 0; i < 21; i++) {
      features.push(points[i].x, points[i].y, points[i].z);
    }

    const tips = [4, 8, 12, 16, 20];
    for (const tipIdx of tips) {
      features.push(dist3D(points[tipIdx], points[0]));
    }

    const jointTriplets: Array<[number, number, number]> = [
      [2, 3, 4],
      [5, 6, 8],
      [9, 10, 12],
      [13, 14, 16],
      [17, 18, 20],
    ];
    for (const [a, b, c] of jointTriplets) {
      features.push(jointCosine(points[a], points[b], points[c]));
    }

    features.push(dist3D(points[4], points[8]));
    features.push(dist3D(points[8], points[12]));
    features.push(dist3D(points[12], points[16]));
    features.push(dist3D(points[16], points[20]));

    features.push(dist3D(points[4], points[12]));
    features.push(dist3D(points[4], points[16]));
    features.push(dist3D(points[4], points[20]));
    features.push(dist3D(points[4], points[9]));

    features.push(hands[0].handedness === 'Right' ? 1 : -1);
    features.push(Math.sin(rollRad));

    if (motionFeatures && motionFeatures.length === 8) {
      features.push(...motionFeatures);
    } else {
      features.push(0, 0, 0, 0, 0, 0, 0, 0);
    }
  } else {
    for (let i = 0; i < HAND_FEATURE_DIM; i++) {
      features.push(0);
    }
  }

  features.push(...encodeContextDims(context));
  return features;
}

export function extractDynamicSequenceFeatures(
  frames: TemporalFrame[],
  context?: MultimodalFeatureContext
): number[] | null {
  const valid = frames.filter((f) => f.hands.length > 0);
  if (valid.length < 3) {
    // Allow non-hand temporal sample capture if face/head/mouth context is active
    return context ? extractFeatureVector([], undefined, context) : null;
  }

  const poseVectors: number[][] = [];
  for (const f of valid) {
    const vec = extractFeatureVector(f.hands, undefined, context);
    if (vec) poseVectors.push(vec);
  }
  if (poseVectors.length < 3) return null;

  const meanPose = new Array<number>(83).fill(0);
  for (const v of poseVectors) {
    for (let i = 0; i < 83; i++) {
      meanPose[i] += v[i];
    }
  }
  for (let i = 0; i < 83; i++) {
    meanPose[i] /= poseVectors.length;
  }

  const motion = analyzeTemporalMotion(valid);
  const firstWrist = valid[0].hands[0].landmarks[0];
  const lastWrist = valid[valid.length - 1].hands[0].landmarks[0];
  const avgScale = Math.max(
    valid.reduce(
      (acc, f) => acc + dist2D(f.hands[0].landmarks[0], f.hands[0].landmarks[9]),
      0
    ) / valid.length,
    0.04
  );

  const netDx = (lastWrist.x - firstWrist.x) / avgScale;
  const netDy = (lastWrist.y - firstWrist.y) / avgScale;

  const motionDims = [
    motion.horizontalSpan,
    motion.verticalSpan,
    Math.min(1, motion.directionReversalsX / 4),
    motion.motionDirection === 'wave' ? 1 : 0,
    Math.min(3, motion.motionSpeed) / 3,
    motion.isDynamicMotion ? 1 : 0,
    netDx,
    netDy,
  ];

  return [...meanPose, ...motionDims, ...encodeContextDims(context)];
}

export function analyzeTemporalMotion(frames: TemporalFrame[]): TemporalMotionSummary {
  const valid = frames.filter((f) => f.hands.length > 0);
  if (valid.length < 3) {
    return {
      frameCount: valid.length,
      durationMs: 0,
      motionDirection: 'stationary',
      motionSpeed: 0,
      horizontalSpan: 0,
      verticalSpan: 0,
      directionReversalsX: 0,
      isDynamicMotion: false,
    };
  }

  const durationMs = Math.max(1, valid[valid.length - 1].timestamp - valid[0].timestamp);
  const avgPalmScale = Math.max(
    valid.reduce((acc, f) => {
      const lm = f.hands[0].landmarks;
      return acc + dist2D(lm[0], lm[9]);
    }, 0) / valid.length,
    0.04
  );

  const pts = valid.map((f) => {
    const lm = f.hands[0].landmarks;
    return {
      x: ((lm[0].x + lm[9].x) * 0.5) / avgPalmScale,
      y: ((lm[0].y + lm[9].y) * 0.5) / avgPalmScale,
      t: f.timestamp,
    };
  });

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let totalPath = 0;

  for (let i = 0; i < pts.length; i++) {
    if (pts[i].x < minX) minX = pts[i].x;
    if (pts[i].x > maxX) maxX = pts[i].x;
    if (pts[i].y < minY) minY = pts[i].y;
    if (pts[i].y > maxY) maxY = pts[i].y;
    if (i > 0) {
      totalPath += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    }
  }

  const horizontalSpan = maxX - minX;
  const verticalSpan = maxY - minY;
  const motionSpeed = totalPath / (durationMs / 1000);

  let reversalsX = 0;
  let lastDirX: -1 | 0 | 1 = 0;
  let anchorX = pts[0].x;
  for (let i = 1; i < pts.length; i++) {
    const delta = pts[i].x - anchorX;
    if (Math.abs(delta) >= 0.09) {
      const dir: -1 | 1 = delta > 0 ? 1 : -1;
      if (lastDirX !== 0 && dir !== lastDirX) {
        reversalsX += 1;
      }
      lastDirX = dir;
      anchorX = pts[i].x;
    }
  }

  const netDx = pts[pts.length - 1].x - pts[0].x;
  const netDy = pts[pts.length - 1].y - pts[0].y;

  let motionDirection: MotionDirection = 'stationary';
  const isDynamicMotion =
    reversalsX >= 2 || horizontalSpan > 0.42 || verticalSpan > 0.42 || motionSpeed > 1.35;

  if (reversalsX >= 2 && horizontalSpan >= 0.36) {
    motionDirection = 'wave';
  } else if (isDynamicMotion) {
    if (Math.abs(netDx) >= Math.abs(netDy)) {
      motionDirection = netDx >= 0 ? 'right' : 'left';
    } else {
      motionDirection = netDy >= 0 ? 'down' : 'up';
    }
  }

  return {
    frameCount: valid.length,
    durationMs,
    motionDirection,
    motionSpeed: Number(motionSpeed.toFixed(2)),
    horizontalSpan: Number(horizontalSpan.toFixed(2)),
    verticalSpan: Number(verticalSpan.toFixed(2)),
    directionReversalsX: reversalsX,
    isDynamicMotion,
  };
}

export function analyzeFingerStates(landmarks: LandmarkPoint[]): FingerStateSummary {
  const { points, rollRad } = normalizeHandRotationAndScale(landmarks);
  const wrist = points[0];
  const indexMcp = points[5];
  const pinkyMcp = points[17];

  const isFingerExtended = (mcp: number, pip: number, dip: number, tip: number): boolean => {
    const tipToWrist = dist2D(points[tip], wrist);
    const pipToWrist = dist2D(points[pip], wrist);
    const cosPip = jointCosine(points[mcp], points[pip], points[tip]);
    const cosDip = jointCosine(points[pip], points[dip], points[tip]);
    return tipToWrist > pipToWrist * 1.07 && cosPip < -0.28 && cosDip < -0.18;
  };

  const index = isFingerExtended(5, 6, 7, 8);
  const middle = isFingerExtended(9, 10, 11, 12);
  const ring = isFingerExtended(13, 14, 15, 16);
  const pinky = isFingerExtended(17, 18, 19, 20);

  const thumbTip = points[4];
  const thumbMcp = points[2];
  const thumbIp = points[3];
  const thumbToIndexMcp = dist2D(thumbTip, indexMcp);
  const thumbToPinkyMcp = dist2D(thumbTip, pinkyMcp);
  const thumbCos = jointCosine(thumbMcp, thumbIp, thumbTip);
  const thumb = thumbCos < -0.32 && thumbToPinkyMcp > 0.7 && thumbToIndexMcp > 0.4;

  const pinchDist = dist2D(thumbTip, points[8]);
  const pinchThumbIndex = pinchDist < 0.36;

  const rawPalmScale = Math.max(dist2D(landmarks[0], landmarks[9]), 0.04);
  const rawThumbDy = (landmarks[4].y - landmarks[2].y) / rawPalmScale;
  const thumbDirection: 'up' | 'down' | 'side' =
    rawThumbDy < -0.35 ? 'up' : rawThumbDy > 0.35 ? 'down' : 'side';

  const rawDx = landmarks[9].x - landmarks[0].x;
  const rawDy = landmarks[9].y - landmarks[0].y;
  const palmOrientation: 'upright' | 'sideways' | 'downward' =
    rawDy < -Math.abs(rawDx) * 0.72
      ? 'upright'
      : rawDy > Math.abs(rawDx) * 0.72
        ? 'downward'
        : 'sideways';

  const palmWidth = Math.max(dist2D(indexMcp, pinkyMcp), 0.25);
  const spreadRatio = dist2D(points[8], points[20]) / palmWidth;

  return {
    thumb,
    index,
    middle,
    ring,
    pinky,
    pinchThumbIndex,
    thumbDirection,
    palmOrientation,
    spreadRatio,
    handRollDeg: Math.round((rollRad * 180) / Math.PI),
  };
}

function palmCenter(lm: LandmarkPoint[]): LandmarkPoint {
  return {
    x: (lm[0].x + lm[5].x + lm[9].x + lm[17].x) / 4,
    y: (lm[0].y + lm[5].y + lm[9].y + lm[17].y) / 4,
    z: ((lm[0].z ?? 0) + (lm[5].z ?? 0) + (lm[9].z ?? 0) + (lm[17].z ?? 0)) / 4,
  };
}

export function classifyGeometricSign(
  hands: TrackedHand[],
  temporalMotion?: TemporalMotionSummary,
  options?: { allowSingleHand?: boolean; allowTwoHand?: boolean; waveCyclesRequired?: number }
): RecognitionPrediction[] {
  if (!hands || hands.length === 0) return [];

  const allowSingle = options?.allowSingleHand ?? true;
  const allowTwoHand = options?.allowTwoHand ?? true;
  const now = Date.now();
  const candidates: RecognitionPrediction[] = [];
  const motion = temporalMotion ?? {
    frameCount: 1,
    durationMs: 0,
    motionDirection: 'stationary',
    motionSpeed: 0,
    horizontalSpan: 0,
    verticalSpan: 0,
    directionReversalsX: 0,
    isDynamicMotion: false,
  };

  // 1. Two-hand gesture recognition engine
  let matchedTwoHand = false;
  if (allowTwoHand && hands.length >= 2) {
    const hA = hands[0].landmarks;
    const hB = hands[1].landmarks;
    const sA = analyzeFingerStates(hA);
    const sB = analyzeFingerStates(hB);
    const cA = palmCenter(hA);
    const cB = palmCenter(hB);
    const scaleA = Math.max(dist2D(hA[0], hA[9]), 0.04);
    const scaleB = Math.max(dist2D(hB[0], hB[9]), 0.04);
    const avgScale = (scaleA + scaleB) / 2;
    const centerDist = dist2D(cA, cB) / avgScale;

    const extCountA = [sA.index, sA.middle, sA.ring, sA.pinky].filter(Boolean).length;
    const extCountB = [sB.index, sB.middle, sB.ring, sB.pinky].filter(Boolean).length;

    if (
      centerDist < 1.6 &&
      extCountA >= 3 &&
      extCountB >= 3 &&
      sA.palmOrientation === 'upright' &&
      sB.palmOrientation === 'upright'
    ) {
      matchedTwoHand = true;
      const proxScore = Math.max(0.86, Math.min(0.96, 0.98 - centerDist * 0.06));
      candidates.push({
        id: 'namaste',
        label: 'NAMASTE',
        spokenText: 'Namaste',
        confidence: Number(proxScore.toFixed(2)),
        gestureType: 'static',
        channel: 'two_hand',
        modelSource: 'geometric_baseline',
        verificationStatus: 'validated_isl_reference',
        reasoning: `2 upright palms proximate (${centerDist.toFixed(2)}x palm)`,
        timestamp: now,
      });
    }

    const aIsFist = extCountA <= 1 && !sA.thumb;
    const bIsFist = extCountB <= 1 && !sB.thumb;
    const aIsOpen = extCountA >= 3;
    const bIsOpen = extCountB >= 3;

    if (((aIsFist && bIsOpen) || (bIsFist && aIsOpen)) && centerDist < 1.9) {
      matchedTwoHand = true;
      const conf = Math.max(0.84, Math.min(0.95, 0.97 - centerDist * 0.07));
      candidates.push({
        id: 'help',
        label: 'HELP',
        spokenText: 'I need help',
        confidence: Number(conf.toFixed(2)),
        gestureType: 'static',
        channel: 'two_hand',
        modelSource: 'geometric_baseline',
        verificationStatus: 'validated_baseline',
        reasoning: 'Closed fist paired near open supporting palm',
        timestamp: now,
      });
    }
  }

  if (!allowSingle) {
    return candidates.sort((a, b) => b.confidence - a.confidence).slice(0, 3);
  }

  // 2. Single-hand static + dynamic baseline signs
  const primary = hands[0].landmarks;
  const f = analyzeFingerStates(primary);
  const fourUp = f.index && f.middle && f.ring && f.pinky;

  // Dynamic HELLO Wave
  const requiredWaveCycles = Math.max(1, options?.waveCyclesRequired ?? 2);
  if (
    fourUp &&
    f.palmOrientation === 'upright' &&
    motion.motionDirection === 'wave' &&
    motion.directionReversalsX >= requiredWaveCycles &&
    motion.horizontalSpan >= 0.34
  ) {
    const waveScore = Math.min(
      0.96,
      0.78 +
        Math.min(0.12, motion.horizontalSpan * 0.15) +
        Math.min(0.06, motion.directionReversalsX * 0.02)
    );
    candidates.push({
      id: 'hello_wave',
      label: 'HELLO',
      spokenText: 'Hello',
      confidence: Number(waveScore.toFixed(2)),
      gestureType: 'dynamic',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: `Open upright palm waving (${motion.directionReversalsX} reversals, ${motion.horizontalSpan}x span)`,
      timestamp: now,
    });
  }

  if (f.pinchThumbIndex && f.middle && f.ring && f.pinky) {
    candidates.push({
      id: 'ok',
      label: 'OK',
      spokenText: 'Okay',
      confidence: 0.92,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: 'Thumb & index pinched with 3 outer fingers raised',
      timestamp: now,
    });
  }

  if (f.thumb && f.thumbDirection === 'up' && !f.index && !f.middle && !f.ring && !f.pinky) {
    candidates.push({
      id: 'yes_good',
      label: 'YES',
      spokenText: 'Yes',
      confidence: 0.93,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: 'Thumb pointing upward, 4 fingers curled',
      timestamp: now,
    });
  }

  if (f.thumb && !f.index && !f.middle && !f.ring && f.pinky) {
    candidates.push({
      id: 'call_phone',
      label: 'CALL',
      spokenText: 'Please call someone',
      confidence: 0.9,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: 'Thumb and pinky extended, middle 3 curled',
      timestamp: now,
    });
  }

  if (f.thumb && f.index && !f.middle && !f.ring && f.pinky) {
    candidates.push({
      id: 'love_ily',
      label: 'LOVE',
      spokenText: 'I love you',
      confidence: 0.91,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: 'Thumb, index, and pinky extended; middle & ring curled',
      timestamp: now,
    });
  }

  if (!f.thumb && f.index && f.middle && f.ring && !f.pinky) {
    candidates.push({
      id: 'water',
      label: 'WATER',
      spokenText: 'I want water',
      confidence: 0.91,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: 'Index, middle, and ring raised in W-shape',
      timestamp: now,
    });
  }

  if (f.thumb && f.index && f.middle && !f.ring && !f.pinky) {
    candidates.push({
      id: 'three_thumb',
      label: 'THREE',
      spokenText: 'Three',
      confidence: 0.87,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: 'Thumb, index, and middle fingers extended',
      timestamp: now,
    });
  }

  if (!f.thumb && f.index && f.middle && !f.ring && !f.pinky) {
    candidates.push({
      id: 'peace_two',
      label: 'TWO',
      spokenText: 'Two',
      confidence: 0.91,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_isl_reference',
      reasoning: 'Index and middle fingers extended in V-shape',
      timestamp: now,
    });
  }

  if (!f.thumb && f.index && !f.middle && !f.ring && !f.pinky && !f.pinchThumbIndex) {
    candidates.push({
      id: 'one_you',
      label: 'ONE',
      spokenText: 'One',
      confidence: 0.9,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_isl_reference',
      reasoning: 'Index finger extended alone',
      timestamp: now,
    });
  }

  if (f.thumb && f.index && !f.middle && !f.ring && !f.pinky && !f.pinchThumbIndex) {
    candidates.push({
      id: 'who_l',
      label: 'WHO',
      spokenText: 'Who?',
      confidence: 0.88,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: 'Thumb and index extended in L-shape',
      timestamp: now,
    });
  }

  if (!f.thumb && !f.index && !f.middle && !f.ring && f.pinky) {
    candidates.push({
      id: 'i_me',
      label: 'I / ME',
      spokenText: 'I',
      confidence: 0.89,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: 'Pinky finger extended alone',
      timestamp: now,
    });
  }

  if (
    !matchedTwoHand &&
    !f.thumb &&
    fourUp &&
    f.palmOrientation === 'upright' &&
    motion.motionDirection !== 'wave'
  ) {
    candidates.push({
      id: 'thank_you',
      label: 'THANK YOU',
      spokenText: 'Thank you',
      confidence: 0.84,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: '4 upright fingers extended with thumb tucked',
      timestamp: now,
    });
  }

  if (
    !matchedTwoHand &&
    f.thumb &&
    fourUp &&
    f.palmOrientation === 'upright' &&
    motion.motionDirection !== 'wave' &&
    motion.horizontalSpan < 0.36
  ) {
    if (f.spreadRatio > 1.38) {
      candidates.push({
        id: 'five',
        label: 'FIVE',
        spokenText: 'Five',
        confidence: 0.89,
        gestureType: 'static',
        channel: 'hand',
        modelSource: 'geometric_baseline',
        verificationStatus: 'validated_isl_reference',
        reasoning: `Stationary wide-spread 5 fingers (${f.spreadRatio.toFixed(2)}x palm)`,
        timestamp: now,
      });
    } else {
      candidates.push({
        id: 'stop_no',
        label: 'STOP',
        spokenText: 'Stop',
        confidence: 0.88,
        gestureType: 'static',
        channel: 'hand',
        modelSource: 'geometric_baseline',
        verificationStatus: 'validated_baseline',
        reasoning: `Stationary compact upright palm (${f.spreadRatio.toFixed(2)}x palm)`,
        timestamp: now,
      });
    }
  }

  if (
    !matchedTwoHand &&
    !f.thumb &&
    !f.index &&
    !f.middle &&
    !f.ring &&
    !f.pinky &&
    !f.pinchThumbIndex
  ) {
    candidates.push({
      id: 'no_fist',
      label: 'NO',
      spokenText: 'No',
      confidence: 0.86,
      gestureType: 'static',
      channel: 'hand',
      modelSource: 'geometric_baseline',
      verificationStatus: 'validated_baseline',
      reasoning: 'All 5 digits closed into steady fist',
      timestamp: now,
    });
  }

  // Evaluate dynamically registered gesture rules
  for (const rule of CUSTOM_REGISTRY_RULES) {
    const res = rule.evaluate(hands, f, motion);
    if (res) {
      candidates.push({
        id: rule.id,
        label: rule.label,
        spokenText: rule.spokenText,
        confidence: res.confidence,
        gestureType: rule.gestureType,
        channel: rule.channel,
        modelSource: 'geometric_baseline',
        verificationStatus: 'experimental',
        reasoning: res.reasoning,
        timestamp: now,
      });
    }
  }

  return candidates.sort((a, b) => b.confidence - a.confidence).slice(0, 3);
}

// ---------- Synthetic 21-Landmark Pose Generator for Pose Test Bench ----------

function buildHandPose(opts: {
  xOffset?: number;
  yOffset?: number;
  mirrorX?: boolean;
  thumb: 'up' | 'side' | 'curled' | 'pinch';
  index: 'up' | 'curled' | 'pinch';
  middle: 'up' | 'curled';
  ring: 'up' | 'curled';
  pinky: 'up' | 'curled';
  spread?: number;
}): LandmarkPoint[] {
  const xOff = opts.xOffset ?? 0.5;
  const yOff = opts.yOffset ?? 0.78;
  const m = opts.mirrorX ? -1 : 1;
  const sp = opts.spread ?? 1.0;

  const pt = (dx: number, dy: number, dz = 0): LandmarkPoint => ({
    x: xOff + dx * m,
    y: yOff + dy,
    z: dz,
  });

  const wrist = pt(0, 0, 0);

  let thumbPts: LandmarkPoint[];
  if (opts.thumb === 'up') {
    thumbPts = [
      pt(-0.045, -0.04, -0.01),
      pt(-0.065, -0.1, -0.015),
      pt(-0.068, -0.17, -0.02),
      pt(-0.068, -0.24, -0.025),
    ];
  } else if (opts.thumb === 'side') {
    thumbPts = [
      pt(-0.045, -0.04, -0.01),
      pt(-0.085, -0.08, -0.015),
      pt(-0.125, -0.11, -0.02),
      pt(-0.165, -0.135, -0.025),
    ];
  } else if (opts.thumb === 'pinch') {
    thumbPts = [
      pt(-0.04, -0.04, -0.01),
      pt(-0.06, -0.09, -0.02),
      pt(-0.055, -0.145, -0.03),
      pt(-0.042, -0.195, -0.035),
    ];
  } else {
    thumbPts = [
      pt(-0.04, -0.035, -0.01),
      pt(-0.045, -0.08, -0.02),
      pt(-0.015, -0.105, -0.03),
      pt(0.015, -0.11, -0.035),
    ];
  }

  const makeFinger = (
    baseX: number,
    tipSpreadX: number,
    len: number,
    mode: 'up' | 'curled' | 'pinch'
  ): LandmarkPoint[] => {
    const mcp = pt(baseX, -0.17, 0);
    if (mode === 'up') {
      return [
        mcp,
        pt(baseX + tipSpreadX * 0.35 * sp, -0.17 - len * 0.38, -0.005),
        pt(baseX + tipSpreadX * 0.7 * sp, -0.17 - len * 0.72, -0.01),
        pt(baseX + tipSpreadX * sp, -0.17 - len, -0.015),
      ];
    }
    if (mode === 'pinch') {
      return [
        mcp,
        pt(-0.05, -0.21, -0.02),
        pt(-0.046, -0.215, -0.03),
        pt(-0.04, -0.198, -0.035),
      ];
    }
    return [
      mcp,
      pt(baseX, -0.185, -0.025),
      pt(baseX * 0.9, -0.145, -0.04),
      pt(baseX * 0.85, -0.11, -0.035),
    ];
  };

  return [
    wrist,
    ...thumbPts,
    ...makeFinger(-0.052, -0.028, 0.19, opts.index),
    ...makeFinger(-0.015, -0.006, 0.215, opts.middle),
    ...makeFinger(0.022, 0.015, 0.195, opts.ring),
    ...makeFinger(0.056, 0.035, 0.16, opts.pinky),
  ];
}

export interface SyntheticPosePreset {
  id: string;
  name: string;
  subtitle: string;
  hands: TrackedHand[];
}

export const SYNTHETIC_POSE_PRESETS: SyntheticPosePreset[] = [
  {
    id: 'preset_namaste',
    name: 'NAMASTE',
    subtitle: '2 upright palms',
    hands: [
      {
        handedness: 'Right',
        score: 0.99,
        landmarks: buildHandPose({
          xOffset: 0.42,
          yOffset: 0.76,
          thumb: 'side',
          index: 'up',
          middle: 'up',
          ring: 'up',
          pinky: 'up',
          spread: 0.4,
        }),
        worldLandmarks: [],
      },
      {
        handedness: 'Left',
        score: 0.99,
        landmarks: buildHandPose({
          xOffset: 0.58,
          yOffset: 0.76,
          mirrorX: true,
          thumb: 'side',
          index: 'up',
          middle: 'up',
          ring: 'up',
          pinky: 'up',
          spread: 0.4,
        }),
        worldLandmarks: [],
      },
    ],
  },
  {
    id: 'preset_yes',
    name: 'YES',
    subtitle: 'Thumbs up',
    hands: [
      {
        handedness: 'Right',
        score: 0.99,
        landmarks: buildHandPose({
          thumb: 'up',
          index: 'curled',
          middle: 'curled',
          ring: 'curled',
          pinky: 'curled',
        }),
        worldLandmarks: [],
      },
    ],
  },
  {
    id: 'preset_water',
    name: 'WATER',
    subtitle: 'W-handshape',
    hands: [
      {
        handedness: 'Right',
        score: 0.99,
        landmarks: buildHandPose({
          thumb: 'curled',
          index: 'up',
          middle: 'up',
          ring: 'up',
          pinky: 'curled',
          spread: 1.2,
        }),
        worldLandmarks: [],
      },
    ],
  },
  {
    id: 'preset_ok',
    name: 'OK',
    subtitle: 'Thumb-index ring',
    hands: [
      {
        handedness: 'Right',
        score: 0.99,
        landmarks: buildHandPose({
          thumb: 'pinch',
          index: 'pinch',
          middle: 'up',
          ring: 'up',
          pinky: 'up',
          spread: 1.1,
        }),
        worldLandmarks: [],
      },
    ],
  },
  {
    id: 'preset_help',
    name: 'HELP',
    subtitle: 'Fist on open palm',
    hands: [
      {
        handedness: 'Right',
        score: 0.99,
        landmarks: buildHandPose({
          xOffset: 0.43,
          yOffset: 0.72,
          thumb: 'curled',
          index: 'curled',
          middle: 'curled',
          ring: 'curled',
          pinky: 'curled',
        }),
        worldLandmarks: [],
      },
      {
        handedness: 'Left',
        score: 0.99,
        landmarks: buildHandPose({
          xOffset: 0.56,
          yOffset: 0.78,
          mirrorX: true,
          thumb: 'side',
          index: 'up',
          middle: 'up',
          ring: 'up',
          pinky: 'up',
          spread: 0.6,
        }),
        worldLandmarks: [],
      },
    ],
  },
  {
    id: 'preset_peace',
    name: 'TWO',
    subtitle: 'V-sign',
    hands: [
      {
        handedness: 'Right',
        score: 0.99,
        landmarks: buildHandPose({
          thumb: 'curled',
          index: 'up',
          middle: 'up',
          ring: 'curled',
          pinky: 'curled',
          spread: 1.4,
        }),
        worldLandmarks: [],
      },
    ],
  },
  {
    id: 'preset_ily',
    name: 'LOVE',
    subtitle: 'ILY handshape',
    hands: [
      {
        handedness: 'Right',
        score: 0.99,
        landmarks: buildHandPose({
          thumb: 'side',
          index: 'up',
          middle: 'curled',
          ring: 'curled',
          pinky: 'up',
          spread: 1.2,
        }),
        worldLandmarks: [],
      },
    ],
  },
  {
    id: 'preset_five',
    name: 'FIVE',
    subtitle: 'Wide open hand',
    hands: [
      {
        handedness: 'Right',
        score: 0.99,
        landmarks: buildHandPose({
          thumb: 'side',
          index: 'up',
          middle: 'up',
          ring: 'up',
          pinky: 'up',
          spread: 1.85,
        }),
        worldLandmarks: [],
      },
    ],
  },
];

export const EMPTY_HAND_SEQUENCE: HandSequenceTelemetry = {
  detectedHand: 'None',
  handsInvolved: 0,
  handShape: 'None',
  palmDirection: 'none',
  movementDirection: 'stationary',
  movementSequence: 'Waiting for hand in frame',
  faceProximity: 'unknown',
  mouthDistanceRatio: null,
  faceDistanceRatio: null,
  speed: 0,
  durationMs: 0,
  waveCycles: 0,
  startPos: null,
  endPos: null,
  handRaisedHigh: false,
  pointingToSelf: false,
  eatingShapeDetected: false,
  shushIndexPose: false,
};

function describeHandShape(f: FingerStateSummary, handsCount: number): string {
  if (handsCount >= 2) return 'Two-Hand Posture';
  if (f.index && f.middle && f.ring && f.pinky && f.thumb) return 'Open Palm (5 Fingers)';
  if (f.index && f.middle && f.ring && f.pinky) return 'Open Palm (4 Fingers)';
  if (f.pinchThumbIndex && f.middle && f.ring && f.pinky) return 'Pinched Ring (OK)';
  if (f.pinchThumbIndex && !f.middle && !f.ring && !f.pinky) return 'Bunched / Eating Shape';
  if (f.index && !f.middle && !f.ring && !f.pinky) return 'Single Index Finger';
  if (f.thumb && f.thumbDirection === 'up' && !f.index && !f.middle) return 'Thumb Up';
  if (f.index && f.middle && f.ring && !f.pinky) return 'Three Fingers (W-Shape)';
  if (f.index && f.middle && !f.ring && !f.pinky) return 'Two Fingers (V-Shape)';
  if (!f.thumb && !f.index && !f.middle && !f.ring && !f.pinky) return 'Closed Fist';
  return 'Custom Finger Configuration';
}

export function computeHandSequenceTelemetry(
  temporalWindow: TemporalFrame[],
  hands: TrackedHand[],
  face: FaceMetrics,
  upperBody: UpperBodyMetrics,
  calibration: PersonalCalibration,
  mirroredSelfie = true
): HandSequenceTelemetry {
  if (!hands || hands.length === 0) return EMPTY_HAND_SEQUENCE;

  const primary = hands[0];
  const lm = primary.landmarks;
  if (!lm || lm.length < 21) return EMPTY_HAND_SEQUENCE;

  const f = analyzeFingerStates(lm);
  const motion = analyzeTemporalMotion(temporalWindow);
  const handShape = describeHandShape(f, hands.length);

  const detectedHand: HandSequenceTelemetry['detectedHand'] =
    hands.length >= 2 ? 'Both' : primary.handedness;
  const handsInvolved: 0 | 1 | 2 = hands.length >= 2 ? 2 : 1;

  // Hand center & index tip
  const handCenter = palmCenter(lm);
  const indexTip = lm[8];
  const thumbTip = lm[4];

  // Eating hand shape (explicitly NOT 4/5 open fingers, NOT ring/pinky extended, NOT curled fist)
  const palmLen = Math.max(dist2D(lm[0], lm[9]), 0.04);
  const thumbIndexDist = dist2D(thumbTip, indexTip) / palmLen;
  const tipsAboveKnuckles =
    dist2D(indexTip, lm[0]) > dist2D(lm[5], lm[0]) * 1.02 &&
    dist2D(thumbTip, lm[0]) > dist2D(lm[2], lm[0]) * 1.05;
  const eatingShapeDetected =
    !(f.index && f.middle && f.ring && f.pinky) &&
    !f.ring &&
    !f.pinky &&
    tipsAboveKnuckles &&
    (f.pinchThumbIndex ||
      thumbIndexDist < 0.48 ||
      (f.thumb && f.index && f.middle && thumbIndexDist < 0.68));

  // Mouth / Face / Chest proximity normalized by inter-ocular distance (or palm scale fallback)
  let mouthDistanceRatio: number | null = null;
  let faceDistanceRatio: number | null = null;
  let faceProximity: FaceProximityZone = 'unknown';

  const eyeL = face.detected ? face.landmarks[33] : undefined;
  const eyeR = face.detected ? face.landmarks[263] : undefined;
  const lipTop = face.detected ? face.landmarks[13] : undefined;
  const lipBot = face.detected ? face.landmarks[14] : undefined;
  const nose = face.detected ? face.landmarks[1] : undefined;

  if (face.detected && eyeL && eyeR && lipTop && lipBot) {
    const eyeSpan = Math.max(dist2D(eyeL, eyeR), 0.04);
    const mouthCenter = {
      x: (lipTop.x + lipBot.x) * 0.5,
      y: (lipTop.y + lipBot.y) * 0.5,
      z: ((lipTop.z ?? 0) + (lipBot.z ?? 0)) * 0.5,
    };
    const tipToMouth = dist2D(indexTip, mouthCenter) / eyeSpan;
    const centerToMouth = dist2D(handCenter, mouthCenter) / eyeSpan;
    mouthDistanceRatio = Number(Math.min(tipToMouth, centerToMouth).toFixed(2));
    if (nose) {
      faceDistanceRatio = Number((dist2D(handCenter, nose) / eyeSpan).toFixed(2));
    }

    if (mouthDistanceRatio <= calibration.shushMouthDistanceThreshold * 4.2) {
      faceProximity = 'near_lips';
    } else if (mouthDistanceRatio <= calibration.handMouthReachThreshold * 4.5) {
      faceProximity = 'near_mouth';
    } else if (faceDistanceRatio !== null && faceDistanceRatio <= 2.4) {
      faceProximity = 'near_face';
    } else {
      faceProximity = 'far';
    }
  } else if (upperBody.detected && upperBody.handsNearChest) {
    faceProximity = 'near_chest';
  }

  // Track start & end position over temporal window
  const validFrames = temporalWindow.filter((fr) => fr.hands.length > 0);
  const startHand = validFrames[0]?.hands[0]?.landmarks;
  const endHand = validFrames[validFrames.length - 1]?.hands[0]?.landmarks ?? lm;
  const startCenter = startHand ? palmCenter(startHand) : handCenter;
  const endCenter = palmCenter(endHand);

  let movementDirection: HandMovementSemantic = 'stationary';
  if (motion.motionDirection === 'wave') {
    movementDirection = 'side_to_side';
  } else if (motion.motionDirection === 'left') {
    movementDirection = mirroredSelfie ? 'right' : 'left';
  } else if (motion.motionDirection === 'right') {
    movementDirection = mirroredSelfie ? 'left' : 'right';
  } else if (motion.motionDirection === 'up') {
    movementDirection = 'up';
  } else if (motion.motionDirection === 'down') {
    movementDirection = 'down';
  }

  // Approach-towards-mouth detection across window (rejects static face touch!)
  let approachingMouth = false;
  if (face.detected && lipTop && lipBot && validFrames.length >= 3 && startHand) {
    const mouthCenter = {
      x: (lipTop.x + lipBot.x) * 0.5,
      y: (lipTop.y + lipBot.y) * 0.5,
      z: 0,
    };
    const startDist = dist2D(palmCenter(startHand), mouthCenter);
    const endDist = dist2D(endCenter, mouthCenter);
    if (startDist - endDist > 0.035 && (mouthDistanceRatio ?? 9) <= 1.85) {
      approachingMouth = true;
      movementDirection = 'towards_mouth';
    } else if (endDist - startDist > 0.045) {
      movementDirection = 'away_from_face';
    }
  }

  // Approach chest / away from body / two hands together
  if (hands.length >= 2) {
    const dNow = dist2D(palmCenter(hands[0].landmarks), palmCenter(hands[1].landmarks));
    const first2 = validFrames.find((fr) => fr.hands.length >= 2);
    if (first2) {
      const dStart = dist2D(
        palmCenter(first2.hands[0].landmarks),
        palmCenter(first2.hands[1].landmarks)
      );
      if (dStart - dNow > 0.045 || dNow < 0.22) {
        movementDirection = 'hands_together';
      }
    }
  } else if (upperBody.detected) {
    const shL = upperBody.landmarks[11];
    const shR = upperBody.landmarks[12];
    if (shL && shR) {
      const chest = { x: (shL.x + shR.x) * 0.5, y: (shL.y + shR.y) * 0.5 + 0.06, z: 0 };
      const dStart = dist2D(startCenter, chest);
      const dEnd = dist2D(endCenter, chest);
      if (!approachingMouth && dStart - dEnd > 0.05 && dEnd < 0.24) {
        movementDirection = 'towards_chest';
        faceProximity = 'near_chest';
      } else if (!approachingMouth && dEnd - dStart > 0.075 && motion.motionSpeed > 0.7) {
        movementDirection = 'away_from_body';
      }
    }
  }

  // Strict shush pose: single upright index finger near lips + low velocity (held stably, not passing)
  const isStrictIndex =
    f.index && !f.middle && !f.ring && !f.pinky && !f.pinchThumbIndex && f.palmOrientation === 'upright';
  const lipDistCheck =
    face.detected && lipTop && lipBot && eyeL && eyeR
      ? dist2D(indexTip, { x: (lipTop.x + lipBot.x) * 0.5, y: (lipTop.y + lipBot.y) * 0.5, z: 0 }) /
          Math.max(dist2D(eyeL, eyeR), 0.04) <=
        calibration.shushMouthDistanceThreshold * 4.8
      : false;
  const shushIndexPose = isStrictIndex && lipDistCheck && motion.motionSpeed < 0.95;

  // Raised & held high (for "I have a question")
  const handRaisedHigh =
    (f.index || (f.middle && f.ring && f.pinky)) &&
    lm[9].y < 0.42 &&
    motion.motionSpeed < 0.5;

  // Pointing to self (index extended, horizontal or inward toward chest)
  const pointingToSelf =
    f.index &&
    !f.middle &&
    !f.ring &&
    !f.pinky &&
    !shushIndexPose &&
    (upperBody.detected ? upperBody.handsNearChest : handCenter.y > 0.55);

  // Human-readable sequence string
  let movementSequence = 'Holding hand steady';
  if (movementDirection === 'side_to_side') {
    movementSequence = `${handShape} · Left-right wave (${motion.directionReversalsX} cycles)`;
  } else if (movementDirection === 'towards_mouth' || (eatingShapeDetected && faceProximity === 'near_mouth')) {
    movementSequence = `${handShape} approaching mouth · Eating sequence`;
  } else if (shushIndexPose) {
    movementSequence = 'Index finger · Stable shushing pose near lips';
  } else if (movementDirection === 'hands_together') {
    movementSequence = 'Two hands moving together';
  } else if (movementDirection === 'towards_chest') {
    movementSequence = `${handShape} moving towards chest`;
  } else if (movementDirection === 'away_from_body') {
    movementSequence = `${handShape} moving away from body`;
  } else if (movementDirection !== 'stationary') {
    movementSequence = `Moving ${movementDirection.replace(/_/g, ' ')}`;
  }

  return {
    detectedHand,
    handsInvolved,
    handShape,
    palmDirection: f.palmOrientation,
    movementDirection,
    movementSequence,
    faceProximity,
    mouthDistanceRatio,
    faceDistanceRatio,
    speed: motion.motionSpeed,
    durationMs: motion.durationMs,
    waveCycles: motion.directionReversalsX,
    startPos: { x: Number(startCenter.x.toFixed(2)), y: Number(startCenter.y.toFixed(2)) },
    endPos: { x: Number(endCenter.x.toFixed(2)), y: Number(endCenter.y.toFixed(2)) },
    handRaisedHigh,
    pointingToSelf,
    eatingShapeDetected,
    shushIndexPose,
  };
}
