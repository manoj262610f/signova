import type { PoseLandmarkerResult } from '@mediapipe/tasks-vision';
import type { LandmarkPoint, TrackedHand, UpperBodyMetrics } from '../types/signova';

export const EMPTY_UPPER_BODY_METRICS: UpperBodyMetrics = {
  detected: false,
  landmarkCount: 0,
  landmarks: [],
  shoulderSlopeDeg: 0,
  leftArmRaised: false,
  rightArmRaised: false,
  handsNearChest: false,
  handsNearFace: false,
  torsoLean: 'upright',
  confidence: 0,
};

export const UPPER_BODY_CONNECTIONS: Array<[number, number]> = [
  [11, 12], // Shoulders
  [11, 13],
  [13, 15], // Left arm
  [12, 14],
  [14, 16], // Right arm
  [11, 23],
  [12, 24], // Torso sides
  [23, 24], // Hips
];

export class UpperBodyPoseEngine {
  public process(
    result: PoseLandmarkerResult | null,
    trackedHands: TrackedHand[]
  ): UpperBodyMetrics {
    if (!result || !result.landmarks || result.landmarks.length === 0) {
      return EMPTY_UPPER_BODY_METRICS;
    }

    const lm: LandmarkPoint[] = result.landmarks[0].map((p) => ({
      x: p.x,
      y: p.y,
      z: p.z,
    }));

    const nose = lm[0];
    const leftShoulder = lm[11];
    const rightShoulder = lm[12];
    const leftWrist = lm[15];
    const rightWrist = lm[16];
    const leftHip = lm[23];
    const rightHip = lm[24];

    if (!leftShoulder || !rightShoulder) {
      return EMPTY_UPPER_BODY_METRICS;
    }

    const shoulderSlopeDeg = Math.round(
      (Math.atan2(rightShoulder.y - leftShoulder.y, rightShoulder.x - leftShoulder.x) * 180) /
        Math.PI
    );

    const shoulderWidth = Math.max(
      Math.hypot(rightShoulder.x - leftShoulder.x, rightShoulder.y - leftShoulder.y),
      0.08
    );

    const leftArmRaised = Boolean(leftWrist && leftWrist.y < leftShoulder.y - 0.04);
    const rightArmRaised = Boolean(rightWrist && rightWrist.y < rightShoulder.y - 0.04);

    const chestCenter = {
      x: (leftShoulder.x + rightShoulder.x) * 0.5,
      y: (leftShoulder.y + rightShoulder.y) * 0.5 + shoulderWidth * 0.38,
    };

    const handWrists =
      trackedHands.length > 0
        ? trackedHands.map((h) => h.landmarks[0])
        : [leftWrist, rightWrist].filter(Boolean);

    const handsNearChest = handWrists.some(
      (w) => Math.hypot(w.x - chestCenter.x, w.y - chestCenter.y) < shoulderWidth * 0.85
    );
    const handsNearFace = Boolean(
      nose && handWrists.some((w) => Math.hypot(w.x - nose.x, w.y - nose.y) < shoulderWidth * 0.65)
    );

    let torsoLean: UpperBodyMetrics['torsoLean'] = 'upright';
    if (leftHip && rightHip) {
      const midShoulderX = (leftShoulder.x + rightShoulder.x) * 0.5;
      const midHipX = (leftHip.x + rightHip.x) * 0.5;
      const leanDx = (midShoulderX - midHipX) / shoulderWidth;
      if (leanDx < -0.18) torsoLean = 'left';
      else if (leanDx > 0.18) torsoLean = 'right';
    }

    return {
      detected: true,
      landmarkCount: lm.length,
      landmarks: lm,
      shoulderSlopeDeg,
      leftArmRaised,
      rightArmRaised,
      handsNearChest,
      handsNearFace,
      torsoLean,
      confidence: 0.88,
    };
  }
}
