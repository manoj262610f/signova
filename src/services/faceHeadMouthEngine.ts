import type { FaceLandmarkerResult } from '@mediapipe/tasks-vision';
import { DEFAULT_CALIBRATION } from './storageService';
import type {
  CustomGestureRule,
  FaceActionType,
  FaceMetrics,
  HeadDirection,
  HeadMotionAction,
  HeadPoseMetrics,
  LandmarkPoint,
  MouthActionType,
  MouthMetrics,
  PersonalCalibration,
  SmartExpressionItem,
} from '../types/signova';

export const EMPTY_FACE_METRICS: FaceMetrics = {
  detected: false,
  landmarkCount: 0,
  landmarks: [],
  eyeAspectRatio: 0,
  eyebrowEyeDistance: 0,
  smileScore: 0,
  eyebrowRaiseScore: 0,
  eyebrowFurrowScore: 0,
  eyeCloseScore: 0,
  blinkDetected: false,
  naturalBlinkCount: 0,
  deliberateBlinkDurationMs: 0,
  mouthOpenRatio: 0,
  mouthWidthRatio: 0,
  lipMovementScore: 0,
  cheekRaiseScore: 0,
  currentAction: 'neutral',
  actionDurationMs: 0,
  confidence: 0,
  lastConfirmedAction: null,
};

export const EMPTY_HEAD_METRICS: HeadPoseMetrics = {
  detected: false,
  pitchDeg: 0,
  yawDeg: 0,
  rollDeg: 0,
  direction: 'forward',
  motionAction: 'neutral',
  durationMs: 0,
  neutralResetComplete: true,
  confidence: 0,
  lastConfirmedMovement: null,
};

export const EMPTY_MOUTH_METRICS: MouthMetrics = {
  detected: false,
  apertureRatio: 0,
  widthRatio: 0,
  lipVelocity: 0,
  action: 'closed',
  openCycles: 0,
  durationMs: 0,
  confidence: 0,
  candidatePhrase: null,
  confirmedPhrase: null,
};

export interface LipReadingAdapterStatus {
  modelLoaded: boolean;
  architectureReady: boolean;
  note: string;
}

export const LIP_READING_STATUS: LipReadingAdapterStatus = {
  modelLoaded: false,
  architectureReady: true,
  note: 'No trained lip-reading video dataset/model is bundled. Mouth tracking detects open, closed, and movement shortcuts only and does not claim general sentence lip-reading.',
};

function dist2D(a: LandmarkPoint, b: LandmarkPoint): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function getBlendshape(
  categories: Array<{ categoryName: string; score: number }> | undefined,
  name: string
): number {
  if (!categories) return 0;
  const hit = categories.find((c) => c.categoryName === name);
  return hit ? hit.score : 0;
}

function computeEyeAspectRatio(lm: LandmarkPoint[]): number {
  // Left eye: outer 33, upper 160, 158, inner 133, lower 153, 144
  // Right eye: inner 362, upper 385, 387, outer 263, lower 373, 380
  const lOut = lm[33];
  const lIn = lm[133];
  const lUp1 = lm[160];
  const lUp2 = lm[158];
  const lLo1 = lm[144];
  const lLo2 = lm[153];

  const rIn = lm[362];
  const rOut = lm[263];
  const rUp1 = lm[385];
  const rUp2 = lm[387];
  const rLo1 = lm[380];
  const rLo2 = lm[373];

  let sum = 0;
  let count = 0;
  if (lOut && lIn && lUp1 && lUp2 && lLo1 && lLo2) {
    const horiz = Math.max(dist2D(lOut, lIn), 1e-4);
    const earL = (dist2D(lUp1, lLo1) + dist2D(lUp2, lLo2)) / (2 * horiz);
    sum += earL;
    count += 1;
  }
  if (rOut && rIn && rUp1 && rUp2 && rLo1 && rLo2) {
    const horiz = Math.max(dist2D(rOut, rIn), 1e-4);
    const earR = (dist2D(rUp1, rLo1) + dist2D(rUp2, rLo2)) / (2 * horiz);
    sum += earR;
    count += 1;
  }
  return count > 0 ? Number((sum / count).toFixed(3)) : 0.28;
}

/**
 * Extracts pitch, yaw, roll (degrees) from MediaPipe 4x4 facial transformation matrix
 * with geometric landmark fallback.
 */
function extractHeadAngles(
  landmarks: LandmarkPoint[],
  matrixData?: number[]
): { pitchDeg: number; yawDeg: number; rollDeg: number } {
  if (matrixData && matrixData.length >= 16) {
    const r00 = matrixData[0];
    const r10 = matrixData[1];
    const r20 = matrixData[2];
    const r21 = matrixData[6];
    const r22 = matrixData[10];

    const sy = Math.hypot(r00, r10);
    let pitch = 0;
    let yaw = 0;
    let roll = 0;
    if (sy > 1e-5) {
      pitch = Math.atan2(r21, r22);
      yaw = Math.atan2(-r20, sy);
      roll = Math.atan2(r10, r00);
    } else {
      pitch = Math.atan2(-matrixData[9], matrixData[5]);
      yaw = Math.atan2(-r20, sy);
      roll = 0;
    }

    const toDeg = (r: number) => Math.max(-65, Math.min(65, Math.round((r * 180) / Math.PI)));
    return {
      pitchDeg: toDeg(pitch),
      yawDeg: toDeg(yaw),
      rollDeg: toDeg(roll),
    };
  }

  const nose = landmarks[1];
  const forehead = landmarks[10];
  const chin = landmarks[152];
  const leftCheek = landmarks[234];
  const rightCheek = landmarks[454];
  const leftEye = landmarks[33];
  const rightEye = landmarks[263];

  if (!nose || !forehead || !chin || !leftCheek || !rightCheek || !leftEye || !rightEye) {
    return { pitchDeg: 0, yawDeg: 0, rollDeg: 0 };
  }

  const faceHeight = Math.max(dist2D(forehead, chin), 0.05);
  const midEyeY = (leftEye.y + rightEye.y) * 0.5;
  const noseOffsetRatio = (nose.y - (midEyeY + chin.y) * 0.5) / faceHeight;
  const pitchDeg = Math.round(-noseOffsetRatio * 140);

  const cheekSpan = Math.max(dist2D(leftCheek, rightCheek), 0.05);
  const midCheekX = (leftCheek.x + rightCheek.x) * 0.5;
  const yawDeg = Math.round(((nose.x - midCheekX) / cheekSpan) * 140);

  const rollDeg = Math.round(
    (Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x) * 180) / Math.PI
  );

  return { pitchDeg, yawDeg, rollDeg };
}

export class FaceHeadMouthEngine {
  private lastFaceAction: FaceActionType = 'neutral';
  private faceActionStartMs = 0;

  private lastHeadAction: HeadMotionAction = 'neutral';
  private headActionStartMs = 0;
  private neutralResetDone = true;

  private lastMouthRatio = 0;
  private lastMouthStamp = 0;
  private mouthAction: MouthActionType = 'closed';
  private mouthActionStartMs = 0;
  private mouthWasOpen = false;
  private openCycleTimestamps: number[] = [];

  // Blink vs Eyes Closed state machine
  private eyesClosedStartMs = 0;
  private wasEyesClosed = false;
  private naturalBlinkCount = 0;
  private deliberateBlinkReadyUntilMs = 0;
  private deliberateBlinkDurationMs = 0;
  private lastDeliberateBlinkCommitMs = -Infinity;

  private lastConfirmedFaceAction: string | null = null;
  private lastConfirmedHeadMovement: string | null = null;
  private lastConfirmedMouthPhrase: string | null = null;

  public reset(): void {
    this.lastFaceAction = 'neutral';
    this.faceActionStartMs = 0;
    this.lastHeadAction = 'neutral';
    this.headActionStartMs = 0;
    this.neutralResetDone = true;
    this.lastMouthRatio = 0;
    this.lastMouthStamp = 0;
    this.mouthAction = 'closed';
    this.mouthActionStartMs = 0;
    this.mouthWasOpen = false;
    this.openCycleTimestamps = [];
    this.eyesClosedStartMs = 0;
    this.wasEyesClosed = false;
    this.naturalBlinkCount = 0;
    this.deliberateBlinkReadyUntilMs = 0;
    this.deliberateBlinkDurationMs = 0;
    this.lastDeliberateBlinkCommitMs = -Infinity;
  }

  public setConfirmedFeedback(channel: 'face' | 'head' | 'mouth', text: string): void {
    if (channel === 'face') this.lastConfirmedFaceAction = text;
    if (channel === 'head') this.lastConfirmedHeadMovement = text;
    if (channel === 'mouth') this.lastConfirmedMouthPhrase = text;
  }

  public process(
    result: FaceLandmarkerResult | null,
    nowMs: number,
    sensitivity = 1.0,
    calibration: PersonalCalibration = DEFAULT_CALIBRATION,
    mirroredSelfie = true
  ): {
    face: FaceMetrics;
    head: HeadPoseMetrics;
    mouth: MouthMetrics;
  } {
    if (!result || !result.faceLandmarks || result.faceLandmarks.length === 0) {
      this.faceActionStartMs = nowMs;
      this.headActionStartMs = nowMs;
      this.mouthActionStartMs = nowMs;
      this.wasEyesClosed = false;
      this.eyesClosedStartMs = 0;
      return {
        face: { ...EMPTY_FACE_METRICS, lastConfirmedAction: this.lastConfirmedFaceAction },
        head: { ...EMPTY_HEAD_METRICS, lastConfirmedMovement: this.lastConfirmedHeadMovement },
        mouth: { ...EMPTY_MOUTH_METRICS, confirmedPhrase: this.lastConfirmedMouthPhrase },
      };
    }

    const lm: LandmarkPoint[] = result.faceLandmarks[0].map((p) => ({
      x: p.x,
      y: p.y,
      z: p.z,
    }));
    const blendshapes = result.faceBlendshapes?.[0]?.categories;
    const matrix = result.facialTransformationMatrixes?.[0]?.data;

    const leftEyeOuter = lm[33];
    const rightEyeOuter = lm[263];
    const eyeSpan =
      leftEyeOuter && rightEyeOuter ? Math.max(dist2D(leftEyeOuter, rightEyeOuter), 0.04) : 0.14;

    // 1. Mouth metrics (inner lips: 13 upper, 14 lower; corners: 61, 291)
    const upperLip = lm[13];
    const lowerLip = lm[14];
    const leftMouth = lm[61];
    const rightMouth = lm[291];

    const rawAperture = upperLip && lowerLip ? dist2D(upperLip, lowerLip) / eyeSpan : 0;
    const geomWidth = leftMouth && rightMouth ? dist2D(leftMouth, rightMouth) / eyeSpan : 0;
    const bsJawOpen = getBlendshape(blendshapes, 'jawOpen');
    const apertureRatio = Number(Math.max(rawAperture, bsJawOpen * 0.65).toFixed(3));
    const widthRatio = Number(geomWidth.toFixed(3));

    const dtSec = this.lastMouthStamp > 0 ? Math.max(0.016, (nowMs - this.lastMouthStamp) / 1000) : 0.033;
    const lipVelocity = Number((Math.abs(apertureRatio - this.lastMouthRatio) / dtSec).toFixed(2));
    this.lastMouthRatio = apertureRatio;
    this.lastMouthStamp = nowMs;

    const baseMouthOpen = Math.max(0.03, calibration.baselineMouthAperture);
    const mouthOpenThreshold = Math.max(baseMouthOpen + 0.14, 0.22 / Math.max(0.65, sensitivity));
    const isMouthOpen = apertureRatio >= mouthOpenThreshold;

    if (isMouthOpen && !this.mouthWasOpen) {
      this.openCycleTimestamps.push(nowMs);
    }
    this.mouthWasOpen = isMouthOpen;
    this.openCycleTimestamps = this.openCycleTimestamps.filter((t) => nowMs - t <= 2200);

    let nextMouthAction: MouthActionType = 'closed';
    if (this.openCycleTimestamps.length >= 2 && lipVelocity > 0.28) {
      nextMouthAction = 'repeated_open';
    } else if (isMouthOpen) {
      nextMouthAction = 'open';
    } else if (lipVelocity > 0.32) {
      nextMouthAction = 'opening_closing';
    } else if (lipVelocity > 0.16) {
      nextMouthAction = 'lip_movement';
    }

    if (nextMouthAction !== this.mouthAction) {
      this.mouthAction = nextMouthAction;
      this.mouthActionStartMs = nowMs;
    }
    const mouthDurationMs = Math.max(0, Math.round(nowMs - this.mouthActionStartMs));
    const mouthConfidence = Number(
      Math.min(0.98, Math.max(0.55, isMouthOpen ? 0.6 + apertureRatio * 0.9 : 0.78)).toFixed(2)
    );

    const mouth: MouthMetrics = {
      detected: true,
      apertureRatio,
      widthRatio,
      lipVelocity,
      action: this.mouthAction,
      openCycles: this.openCycleTimestamps.length,
      durationMs: mouthDurationMs,
      confidence: mouthConfidence,
      candidatePhrase: isMouthOpen ? 'Mouth open shortcut ready' : null,
      confirmedPhrase: this.lastConfirmedMouthPhrase,
    };

    // 2. Eye Aspect Ratio (EAR) & Deliberate Blink State Machine
    const eyeAspectRatio = computeEyeAspectRatio(lm);
    const bsEyeBlink =
      (getBlendshape(blendshapes, 'eyeBlinkLeft') +
        getBlendshape(blendshapes, 'eyeBlinkRight')) /
      2;

    const baseEar = Math.max(0.18, calibration.baselineEyeAspectRatio);
    const earCloseThreshold = baseEar * 0.62;
    const geomEyeClosed = Math.max(
      0,
      Math.min(1, ((earCloseThreshold + 0.03 - eyeAspectRatio) / 0.11))
    );
    const eyeCloseScore = Number(Math.max(bsEyeBlink, geomEyeClosed).toFixed(2));
    const eyesCurrentlyClosed = eyeAspectRatio < earCloseThreshold || bsEyeBlink >= 0.62;

    if (eyesCurrentlyClosed && !this.wasEyesClosed) {
      this.eyesClosedStartMs = nowMs;
      this.wasEyesClosed = true;
    } else if (!eyesCurrentlyClosed && this.wasEyesClosed) {
      const closedDuration = nowMs - this.eyesClosedStartMs;
      this.wasEyesClosed = false;
      if (closedDuration < calibration.blinkMinCloseMs) {
        // Natural quick blink — tracked accurately, ignored as intentional shortcut
        this.naturalBlinkCount += 1;
      } else if (
        closedDuration >= calibration.blinkMinCloseMs &&
        closedDuration <= calibration.blinkMaxCloseMs &&
        nowMs - this.lastDeliberateBlinkCommitMs > 1200
      ) {
        // Deliberate blink sequence completed cleanly upon eye reopen!
        this.deliberateBlinkDurationMs = Math.round(closedDuration);
        this.deliberateBlinkReadyUntilMs = nowMs + 750;
        this.lastDeliberateBlinkCommitMs = nowMs;
      }
    }

    const sustainedClosureMs = this.wasEyesClosed ? nowMs - this.eyesClosedStartMs : 0;
    const blinkDetected = nowMs <= this.deliberateBlinkReadyUntilMs;

    // 3. Facial Expression Scores calibrated against personal neutral baseline
    const bsSmile =
      (getBlendshape(blendshapes, 'mouthSmileLeft') +
        getBlendshape(blendshapes, 'mouthSmileRight')) /
      2;
    const midLipY = upperLip && lowerLip ? (upperLip.y + lowerLip.y) * 0.5 : 0;
    const cornerAvgY = leftMouth && rightMouth ? (leftMouth.y + rightMouth.y) * 0.5 : 0;
    const rawSmileLift = (midLipY - cornerAvgY) / eyeSpan;
    const smileDelta = Math.max(0, rawSmileLift - calibration.baselineSmileRatio * 0.35);
    const geomSmileWidth = Math.max(0, (geomWidth - (calibration.baselineMouthWidth + 0.02)) * 2.4);
    const smileScore = Number(
      Math.min(1, Math.max(bsSmile, (smileDelta * 3.8 + geomSmileWidth) * 0.5)).toFixed(2)
    );

    const bsBrowUp = Math.max(
      getBlendshape(blendshapes, 'browInnerUp'),
      (getBlendshape(blendshapes, 'browOuterUpLeft') +
        getBlendshape(blendshapes, 'browOuterUpRight')) /
        2
    );
    const bsBrowDown =
      (getBlendshape(blendshapes, 'browDownLeft') +
        getBlendshape(blendshapes, 'browDownRight')) /
      2;
    const bsCheek =
      (getBlendshape(blendshapes, 'cheekSquintLeft') +
        getBlendshape(blendshapes, 'cheekSquintRight')) /
      2;

    const leftBrow = lm[105];
    const leftEyeTop = lm[159];
    const rightBrow = lm[334];
    const rightEyeTop = lm[386];
    const distL = leftBrow && leftEyeTop ? dist2D(leftBrow, leftEyeTop) / eyeSpan : calibration.baselineBrowEyeDist;
    const distR = rightBrow && rightEyeTop ? dist2D(rightBrow, rightEyeTop) / eyeSpan : calibration.baselineBrowEyeDist;
    const eyebrowEyeDistance = Number(((distL + distR) * 0.5).toFixed(3));

    const browRaiseDelta = eyebrowEyeDistance - calibration.baselineBrowEyeDist;
    const geomBrowUp = Math.max(0, Math.min(1, (browRaiseDelta - 0.024) * 14));
    const geomBrowDown = Math.max(0, Math.min(1, (-browRaiseDelta - 0.02) * 16));
    const eyebrowRaiseScore = Number(Math.max(bsBrowUp, geomBrowUp).toFixed(2));
    const eyebrowFurrowScore = Number(Math.max(bsBrowDown, geomBrowDown).toFixed(2));

    // Cheeks raised (blendshape + subtle cheek-to-eye geometry)
    const leftCheekPuff = lm[50];
    const leftEyeBottom = lm[145];
    const cheekGeo =
      leftCheekPuff && leftEyeBottom
        ? Math.max(0, Math.min(1, (0.28 - dist2D(leftCheekPuff, leftEyeBottom) / eyeSpan) * 8))
        : 0;
    const cheekRaiseScore = Number(Math.max(bsCheek, cheekGeo * 0.7).toFixed(2));

    const smileThresh = 0.56 / Math.max(0.7, sensitivity);
    const browUpThresh = 0.54 / Math.max(0.7, sensitivity);
    const browDownThresh = 0.5 / Math.max(0.7, sensitivity);

    let currentFaceAction: FaceActionType = 'neutral';
    let faceConf = 0.88;
    if (blinkDetected) {
      currentFaceAction = 'eye_blink';
      faceConf = 0.91;
    } else if (eyesCurrentlyClosed && sustainedClosureMs >= calibration.blinkMaxCloseMs) {
      currentFaceAction = 'eyes_closed';
      faceConf = Math.min(0.95, 0.65 + eyeCloseScore * 0.3);
    } else if (isMouthOpen && apertureRatio >= mouthOpenThreshold + 0.03) {
      currentFaceAction = 'mouth_open';
      faceConf = mouthConfidence;
    } else if (smileScore >= smileThresh) {
      currentFaceAction = 'smile';
      faceConf = Math.min(0.97, 0.56 + smileScore * 0.41);
    } else if (eyebrowRaiseScore >= browUpThresh) {
      currentFaceAction = 'eyebrow_raise';
      faceConf = Math.min(0.95, 0.56 + eyebrowRaiseScore * 0.39);
    } else if (eyebrowFurrowScore >= browDownThresh) {
      currentFaceAction = 'eyebrow_lower';
      faceConf = Math.min(0.94, 0.56 + eyebrowFurrowScore * 0.38);
    } else if (lipVelocity > 0.22) {
      currentFaceAction = 'lip_movement';
      faceConf = 0.75;
    }

    if (currentFaceAction !== this.lastFaceAction) {
      this.lastFaceAction = currentFaceAction;
      this.faceActionStartMs = nowMs;
    }

    const face: FaceMetrics = {
      detected: true,
      landmarkCount: lm.length,
      landmarks: lm,
      eyeAspectRatio,
      eyebrowEyeDistance,
      smileScore,
      eyebrowRaiseScore,
      eyebrowFurrowScore,
      eyeCloseScore,
      blinkDetected,
      naturalBlinkCount: this.naturalBlinkCount,
      deliberateBlinkDurationMs: this.deliberateBlinkDurationMs,
      mouthOpenRatio: apertureRatio,
      mouthWidthRatio: widthRatio,
      lipMovementScore: Math.min(1, lipVelocity),
      cheekRaiseScore,
      currentAction: currentFaceAction,
      actionDurationMs: Math.max(0, Math.round(nowMs - this.faceActionStartMs)),
      confidence: Number(faceConf.toFixed(2)),
      lastConfirmedAction: this.lastConfirmedFaceAction,
    };

    // 4. Head Pose metrics calibrated to neutral baseline & mirror-consistent wearer direction
    const rawAngles = extractHeadAngles(lm, matrix);
    const pitchDeg = rawAngles.pitchDeg - calibration.baselinePitchDeg;
    const rawYaw = rawAngles.yawDeg - calibration.baselineYawDeg;
    const rawRoll = rawAngles.rollDeg - calibration.baselineRollDeg;
    // Separate camera mirror display from user's true physical left vs right
    const yawDeg = mirroredSelfie ? -rawYaw : rawYaw;
    const rollDeg = mirroredSelfie ? -rawRoll : rawRoll;

    const pitchTrigger = 12.5 / Math.max(0.75, sensitivity);
    const yawTrigger = 16 / Math.max(0.75, sensitivity);
    const rollTrigger = 13.5 / Math.max(0.75, sensitivity);

    let direction: HeadDirection = 'forward';
    let motionAction: HeadMotionAction = 'neutral';

    if (pitchDeg <= -pitchTrigger) {
      direction = 'down';
      motionAction = 'head_down';
    } else if (pitchDeg >= pitchTrigger) {
      direction = 'up';
      motionAction = 'head_up';
    } else if (rollDeg <= -rollTrigger || yawDeg <= -yawTrigger) {
      direction = 'left';
      motionAction = Math.abs(rollDeg) >= rollTrigger ? 'head_tilt_left' : 'head_left';
    } else if (rollDeg >= rollTrigger || yawDeg >= yawTrigger) {
      direction = 'right';
      motionAction = Math.abs(rollDeg) >= rollTrigger ? 'head_tilt_right' : 'head_right';
    }

    const isNeutralZone =
      Math.abs(pitchDeg) < 7 && Math.abs(yawDeg) < 9 && Math.abs(rollDeg) < 8;
    if (isNeutralZone) {
      this.neutralResetDone = true;
    }

    if (motionAction !== this.lastHeadAction) {
      this.lastHeadAction = motionAction;
      this.headActionStartMs = nowMs;
    }

    const maxAngle = Math.max(Math.abs(pitchDeg), Math.abs(yawDeg), Math.abs(rollDeg));
    const headConf =
      motionAction === 'neutral'
        ? 0.9
        : Math.min(0.96, 0.66 + (maxAngle - 9) * 0.018);

    const head: HeadPoseMetrics = {
      detected: true,
      pitchDeg: Math.round(pitchDeg),
      yawDeg: Math.round(yawDeg),
      rollDeg: Math.round(rollDeg),
      direction,
      motionAction,
      durationMs: Math.max(0, Math.round(nowMs - this.headActionStartMs)),
      neutralResetComplete: this.neutralResetDone,
      confidence: Number(Math.max(0.55, headConf).toFixed(2)),
      lastConfirmedMovement: this.lastConfirmedHeadMovement,
    };

    return { face, head, mouth };
  }

  public markHeadMovementCommitted(): void {
    this.neutralResetDone = false;
  }
}

/**
 * Generates mutually coherent status entries for all 15 facial, eye, head, and mouth indicators
 * for the SMART FACE EXPRESSIONS panel. Never marks all expressions active simultaneously.
 */
export function buildSmartFaceExpressions(
  face: FaceMetrics,
  head: HeadPoseMetrics,
  mouth: MouthMetrics,
  customRules: CustomGestureRule[],
  activePredictionChannel: string | undefined,
  activePredictionLabel: string | undefined,
  evaluationStatus: string
): SmartExpressionItem[] {
  const findMeaning = (triggers: CustomGestureRule['triggerAction'][]): string | null => {
    const match = customRules.find((r) => triggers.includes(r.triggerAction) && r.enabled);
    if (match) return match.phrase.toUpperCase();
    const disabledMatch = customRules.find((r) => triggers.includes(r.triggerAction));
    return disabledMatch ? `${disabledMatch.phrase.toUpperCase()} (Disabled)` : null;
  };

  const resolveStatus = (
    detected: boolean,
    meaning: string | null,
    channel: 'face' | 'head' | 'mouth',
    matchText?: string
  ): SmartExpressionItem['status'] => {
    if (!detected) return meaning ? 'Waiting' : 'Display Only';
    if (!meaning || meaning.endsWith('(Disabled)')) return 'Display Only';
    if (
      activePredictionChannel === channel &&
      (evaluationStatus === 'confirmed' || evaluationStatus === 'cooldown') &&
      (!matchText || activePredictionLabel?.toUpperCase().includes(matchText.toUpperCase()))
    ) {
      return 'Confirmed';
    }
    return 'Candidate';
  };

  const fDet = face.detected;
  const hDet = head.detected;
  const mDet = mouth.detected;

  const isSmiling = fDet && face.currentAction === 'smile';
  const isBrowsUp = fDet && face.currentAction === 'eyebrow_raise';
  const isBrowsDown = fDet && face.currentAction === 'eyebrow_lower';
  const isBlinking = fDet && face.blinkDetected;
  const isEyesClosed = fDet && face.currentAction === 'eyes_closed';
  const isEyesOpen = fDet && !isBlinking && !isEyesClosed && face.eyeCloseScore < 0.55;
  const isHeadLeft =
    hDet && (head.motionAction === 'head_left' || head.motionAction === 'head_tilt_left');
  const isHeadRight =
    hDet && (head.motionAction === 'head_right' || head.motionAction === 'head_tilt_right');
  const isHeadUp = hDet && head.motionAction === 'head_up';
  const isHeadDown = hDet && head.motionAction === 'head_down';
  const isMouthOpen = mDet && (mouth.action === 'open' || mouth.action === 'repeated_open');
  const isMouthClosed = mDet && !isMouthOpen && mouth.lipVelocity < 0.16;
  const isLipsMoving =
    mDet && (mouth.action === 'lip_movement' || mouth.action === 'opening_closing');
  const isCheeksRaised = fDet && face.cheekRaiseScore >= 0.46;
  const isNeutralFace =
    fDet &&
    face.currentAction === 'neutral' &&
    (!hDet || head.motionAction === 'neutral') &&
    !isMouthOpen;

  const smileMeaning = findMeaning(['smile']);
  const blinkMeaning = findMeaning(['deliberate_blink']);
  const browUpMeaning = findMeaning(['eyebrow_raise']);
  const eyesClosedMeaning = findMeaning(['eyes_closed']);
  const headLeftMeaning = findMeaning(['head_left', 'head_tilt']);
  const headRightMeaning = findMeaning(['head_right', 'head_tilt']);
  const headUpMeaning = findMeaning(['head_up']);
  const headDownMeaning = findMeaning(['head_down']);
  const mouthOpenMeaning = findMeaning(['mouth_open']);

  return [
    {
      id: 'smile',
      name: 'SMILE',
      detected: isSmiling,
      confidence: fDet ? Number(face.smileScore.toFixed(2)) : 0,
      explanation: fDet
        ? `Smile lift ${Math.round(face.smileScore * 100)}% (${face.actionDurationMs}ms)`
        : 'Face not in frame',
      meaning: smileMeaning,
      status: resolveStatus(isSmiling, smileMeaning, 'face', 'THANK YOU'),
      channel: 'face',
    },
    {
      id: 'neutral',
      name: 'NEUTRAL FACE',
      detected: isNeutralFace,
      confidence: isNeutralFace ? face.confidence : 0,
      explanation: isNeutralFace ? 'Baseline neutral posture' : fDet ? 'Active expression present' : 'Waiting for face',
      meaning: null,
      status: 'Display Only',
      channel: 'face',
    },
    {
      id: 'eyebrows_raised',
      name: 'EYEBROWS RAISED',
      detected: isBrowsUp,
      confidence: fDet ? Number(face.eyebrowRaiseScore.toFixed(2)) : 0,
      explanation: fDet ? `Brow distance ${face.eyebrowEyeDistance}` : 'Face not in frame',
      meaning: browUpMeaning,
      status: resolveStatus(isBrowsUp, browUpMeaning, 'face', 'QUESTION'),
      channel: 'face',
    },
    {
      id: 'eyebrows_lowered',
      name: 'EYEBROWS LOWERED',
      detected: isBrowsDown,
      confidence: fDet ? Number(face.eyebrowFurrowScore.toFixed(2)) : 0,
      explanation: fDet ? `Furrow ${Math.round(face.eyebrowFurrowScore * 100)}%` : 'Face not in frame',
      meaning: null,
      status: 'Display Only',
      channel: 'face',
    },
    {
      id: 'eyes_blinking',
      name: 'BLINK',
      detected: isBlinking,
      confidence: isBlinking ? 0.91 : fDet ? Number(face.eyeCloseScore.toFixed(2)) : 0,
      explanation: isBlinking
        ? `Deliberate blink (${face.deliberateBlinkDurationMs}ms)`
        : fDet
          ? `Natural blinks ignored: ${face.naturalBlinkCount}`
          : 'Waiting for face',
      meaning: blinkMeaning,
      status: resolveStatus(isBlinking, blinkMeaning, 'face'),
      channel: 'face',
    },
    {
      id: 'eyes_closed',
      name: 'EYES CLOSED',
      detected: isEyesClosed,
      confidence: fDet ? Number(face.eyeCloseScore.toFixed(2)) : 0,
      explanation: isEyesClosed
        ? `Sustained closure (${face.actionDurationMs}ms)`
        : fDet
          ? `EAR ${face.eyeAspectRatio}`
          : 'Waiting for face',
      meaning: eyesClosedMeaning,
      status: resolveStatus(isEyesClosed, eyesClosedMeaning, 'face', 'WAIT'),
      channel: 'face',
    },
    {
      id: 'eyes_opened',
      name: 'EYES OPENED',
      detected: isEyesOpen,
      confidence: isEyesOpen ? Number(Math.max(0.7, 1 - face.eyeCloseScore).toFixed(2)) : 0,
      explanation: fDet ? `Eye aspect ratio ${face.eyeAspectRatio}` : 'Waiting for face',
      meaning: null,
      status: 'Display Only',
      channel: 'face',
    },
    {
      id: 'head_left',
      name: 'HEAD LEFT',
      detected: isHeadLeft,
      confidence: isHeadLeft ? head.confidence : 0,
      explanation: hDet ? `Roll ${head.rollDeg}° · Yaw ${head.yawDeg}°` : 'Waiting for face',
      meaning: headLeftMeaning,
      status: resolveStatus(isHeadLeft, headLeftMeaning, 'head', headLeftMeaning ?? undefined),
      channel: 'head',
    },
    {
      id: 'head_right',
      name: 'HEAD RIGHT',
      detected: isHeadRight,
      confidence: isHeadRight ? head.confidence : 0,
      explanation: hDet ? `Roll ${head.rollDeg}° · Yaw ${head.yawDeg}°` : 'Waiting for face',
      meaning: headRightMeaning,
      status: resolveStatus(isHeadRight, headRightMeaning, 'head', headRightMeaning ?? undefined),
      channel: 'head',
    },
    {
      id: 'head_up',
      name: 'HEAD UPWARD',
      detected: isHeadUp,
      confidence: isHeadUp ? head.confidence : 0,
      explanation: hDet ? `Pitch ${head.pitchDeg}°` : 'Waiting for face',
      meaning: headUpMeaning,
      status: resolveStatus(isHeadUp, headUpMeaning, 'head', 'NO'),
      channel: 'head',
    },
    {
      id: 'head_down',
      name: 'HEAD DOWNWARD',
      detected: isHeadDown,
      confidence: isHeadDown ? head.confidence : 0,
      explanation: hDet ? `Pitch ${head.pitchDeg}°` : 'Waiting for face',
      meaning: headDownMeaning,
      status: resolveStatus(isHeadDown, headDownMeaning, 'head', 'YES'),
      channel: 'head',
    },
    {
      id: 'mouth_opened',
      name: 'MOUTH OPEN',
      detected: isMouthOpen,
      confidence: isMouthOpen ? mouth.confidence : 0,
      explanation: mDet ? `Aperture ${mouth.apertureRatio} (${mouth.durationMs}ms)` : 'Waiting for face',
      meaning: mouthOpenMeaning,
      status: resolveStatus(isMouthOpen, mouthOpenMeaning, 'mouth', 'FOOD'),
      channel: 'mouth',
    },
    {
      id: 'mouth_closed',
      name: 'MOUTH CLOSED',
      detected: isMouthClosed,
      confidence: isMouthClosed ? 0.88 : 0,
      explanation: mDet ? `Aperture ${mouth.apertureRatio}` : 'Waiting for face',
      meaning: null,
      status: 'Display Only',
      channel: 'mouth',
    },
    {
      id: 'lips_moving',
      name: 'LIPS MOVING',
      detected: isLipsMoving,
      confidence: isLipsMoving ? Number(Math.min(0.95, 0.55 + mouth.lipVelocity * 0.6).toFixed(2)) : 0,
      explanation: mDet ? `Lip velocity ${mouth.lipVelocity}` : 'Waiting for face',
      meaning: null,
      status: 'Display Only',
      channel: 'mouth',
    },
    {
      id: 'cheeks_raised',
      name: 'CHEEKS RAISED',
      detected: isCheeksRaised,
      confidence: fDet ? Number(face.cheekRaiseScore.toFixed(2)) : 0,
      explanation: fDet ? `Cheek lift ${Math.round(face.cheekRaiseScore * 100)}%` : 'Waiting for face',
      meaning: null,
      status: 'Display Only',
      channel: 'face',
    },
  ];
}
