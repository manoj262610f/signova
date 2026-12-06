import type {
  ChannelSwitches,
  CustomGestureRule,
  FaceMetrics,
  FusionRule,
  HeadPoseMetrics,
  MouthMetrics,
  PersonalCalibration,
  PipelineEvaluationState,
  RecognitionEngineMode,
  RecognitionPrediction,
  TemporalMotionSummary,
  TrackedHand,
  UpperBodyMetrics,
} from '../types/signova';
import {
  EMPTY_FACE_METRICS,
  EMPTY_HEAD_METRICS,
  EMPTY_MOUTH_METRICS,
} from './faceHeadMouthEngine';
import { EMPTY_UPPER_BODY_METRICS } from './bodyPoseEngine';
import {
  analyzeTemporalMotion,
  classifyGeometricSign,
  computeHandSequenceTelemetry,
  EMPTY_HAND_SEQUENCE,
  type MultimodalFeatureContext,
  type TemporalFrame,
} from './handFeatures';
import { MultimodalFusionEngine } from './multimodalFusionEngine';
import { neuralClassifier } from './neuralClassifier';
import { DEFAULT_CALIBRATION } from './storageService';

export interface RecognitionConfig {
  engineMode: RecognitionEngineMode;
  confidenceThreshold: number;
  stabilityFramesRequired: number;
  dwellMs: number;
  cooldownMs: number;
  waveCyclesRequired: number;
  mirroredSelfie: boolean;
  calibration: PersonalCalibration;
  autoCommitPaused: boolean;
  manualConfirmationMode: boolean;
  isSimulatedInput: boolean;
  channels: ChannelSwitches;
  customRules: CustomGestureRule[];
  fusionRules: FusionRule[];
}

export interface MultimodalFrameInput {
  hands: TrackedHand[];
  face?: FaceMetrics;
  head?: HeadPoseMetrics;
  mouth?: MouthMetrics;
  upperBody?: UpperBodyMetrics;
}

export interface ProcessFrameOutput {
  evaluation: PipelineEvaluationState;
  newlyCommitted: RecognitionPrediction | null;
  headMovementCommitted: boolean;
}

const EMPTY_MOTION: TemporalMotionSummary = {
  frameCount: 0,
  durationMs: 0,
  motionDirection: 'stationary',
  motionSpeed: 0,
  horizontalSpan: 0,
  verticalSpan: 0,
  directionReversalsX: 0,
  isDynamicMotion: false,
};

export class RecognitionController {
  private temporalWindow: TemporalFrame[] = [];
  private fusionEngine = new MultimodalFusionEngine();
  private candidateId: string | null = null;
  private candidateStartMs = 0;
  private stableFrames = 0;
  private cooldownUntilMs = 0;
  private lastCommittedSign: RecognitionPrediction | null = null;
  private sameSignHoldLockId: string | null = null;

  public reset(): void {
    this.temporalWindow = [];
    this.fusionEngine.reset();
    this.candidateId = null;
    this.candidateStartMs = 0;
    this.stableFrames = 0;
    this.cooldownUntilMs = 0;
    this.sameSignHoldLockId = null;
  }

  public clearTemporalWindow(): void {
    this.temporalWindow = [];
  }

  public processFrame(
    handsOrInput: TrackedHand[] | MultimodalFrameInput,
    nowMs: number,
    config: Partial<RecognitionConfig> & {
      engineMode: RecognitionEngineMode;
      confidenceThreshold: number;
      stabilityFramesRequired: number;
      dwellMs: number;
      cooldownMs: number;
      autoCommitPaused: boolean;
      isSimulatedInput: boolean;
    }
  ): ProcessFrameOutput {
    const input: MultimodalFrameInput = Array.isArray(handsOrInput)
      ? { hands: handsOrInput }
      : handsOrInput;

    const hands = input.hands ?? [];
    const face = input.face ?? EMPTY_FACE_METRICS;
    const head = input.head ?? EMPTY_HEAD_METRICS;
    const mouth = input.mouth ?? EMPTY_MOUTH_METRICS;
    const upperBody = input.upperBody ?? EMPTY_UPPER_BODY_METRICS;
    const calibration = config.calibration ?? DEFAULT_CALIBRATION;
    const waveCyclesRequired = config.waveCyclesRequired ?? 2;
    const mirroredSelfie = config.mirroredSelfie ?? true;

    const channels: ChannelSwitches = config.channels ?? {
      hand: true,
      twoHand: true,
      face: true,
      head: true,
      mouth: true,
      pose: true,
      fusion: true,
    };
    const customRules = config.customRules ?? [];
    const fusionRules = config.fusionRules ?? [];
    const manualConfirm = config.manualConfirmationMode ?? false;

    const anyLandmarkDetected =
      hands.length > 0 || face.detected || head.detected || mouth.detected || upperBody.detected;

    if (!anyLandmarkDetected) {
      this.temporalWindow = [];
      this.candidateId = null;
      this.stableFrames = 0;
      this.sameSignHoldLockId = null;
      return {
        evaluation: {
          status: 'no_hand',
          activePrediction: null,
          topCandidates: [],
          pendingConfirmation: null,
          conflictCandidates: [],
          activeFusionCandidates: [],
          fusionMissing: [],
          handSequence: EMPTY_HAND_SEQUENCE,
          stableFrames: 0,
          requiredFrames: config.stabilityFramesRequired,
          stabilityProgress: 0,
          cooldownRemainingMs: 0,
          temporalMotion: EMPTY_MOTION,
          lastCommittedSign: this.lastCommittedSign,
          stages: {
            landmarkDetected: false,
            movementDetected: false,
            candidateGesture: null,
            confirmedGesture: this.lastCommittedSign?.label ?? null,
            translatedPhrase: this.lastCommittedSign?.spokenText ?? '',
          },
        },
        newlyCommitted: null,
        headMovementCommitted: false,
      };
    }

    // 1. Update rolling temporal window (separating raw camera coordinates cleanly)
    if (hands.length > 0) {
      if (!config.isSimulatedInput) {
        this.temporalWindow.push({ hands, timestamp: nowMs });
        const cutoff = nowMs - 1400;
        while (this.temporalWindow.length > 0 && this.temporalWindow[0].timestamp < cutoff) {
          this.temporalWindow.shift();
        }
        if (this.temporalWindow.length > 42) {
          this.temporalWindow.shift();
        }
      } else {
        this.temporalWindow = [{ hands, timestamp: nowMs }];
      }
    } else {
      this.temporalWindow = [];
    }

    const temporalMotion = analyzeTemporalMotion(this.temporalWindow);
    const handSequence = computeHandSequenceTelemetry(
      this.temporalWindow,
      hands,
      face,
      upperBody,
      calibration,
      mirroredSelfie
    );

    const movementDetected =
      temporalMotion.isDynamicMotion ||
      handSequence.movementDirection !== 'stationary' ||
      head.motionAction !== 'neutral' ||
      mouth.action !== 'closed' ||
      face.currentAction !== 'neutral';

    // 2. Hand geometric + TF.js classification
    const multimodalCtx: MultimodalFeatureContext = { face, head, mouth, upperBody };
    const handPredictions =
      channels.hand || channels.twoHand
        ? this.classifyHandAndTrained(
            hands,
            config.engineMode,
            channels,
            multimodalCtx,
            waveCyclesRequired
          )
        : [];

    if (
      handPredictions.length === 0 &&
      (config.engineMode === 'neural' || config.engineMode === 'hybrid') &&
      neuralClassifier.isTrained()
    ) {
      const nonHandPreds = neuralClassifier.predict([], undefined, multimodalCtx);
      handPredictions.push(...nonHandPreds);
    }

    // 3. Multimodal Fusion & Custom Sequence Shortcuts
    const fusion = this.fusionEngine.evaluate(
      {
        hands,
        face: channels.face ? face : EMPTY_FACE_METRICS,
        head: channels.head ? head : EMPTY_HEAD_METRICS,
        mouth: channels.mouth ? mouth : EMPTY_MOUTH_METRICS,
        upperBody: channels.pose ? upperBody : EMPTY_UPPER_BODY_METRICS,
        handPredictions,
        handSequence,
        calibration,
        waveCyclesRequired,
      },
      customRules,
      fusionRules,
      channels,
      nowMs,
      config.cooldownMs
    );

    if (fusion.conflicts.length >= 2) {
      return {
        evaluation: {
          status: 'conflict_resolution',
          activePrediction: fusion.conflicts[0],
          topCandidates: fusion.conflicts,
          pendingConfirmation: null,
          conflictCandidates: fusion.conflicts,
          activeFusionCandidates: fusion.candidates,
          fusionMissing: fusion.missingDiagnostics,
          handSequence,
          stableFrames: 0,
          requiredFrames: config.stabilityFramesRequired,
          stabilityProgress: 0,
          cooldownRemainingMs: 0,
          temporalMotion,
          lastCommittedSign: this.lastCommittedSign,
          stages: {
            landmarkDetected: true,
            movementDetected,
            candidateGesture: `${fusion.conflicts[0].label} / ${fusion.conflicts[1].label}`,
            confirmedGesture: this.lastCommittedSign?.label ?? null,
            translatedPhrase: this.lastCommittedSign?.spokenText ?? '',
          },
        },
        newlyCommitted: null,
        headMovementCommitted: false,
      };
    }

    const top = fusion.resolvedPrediction;

    if (!top) {
      this.candidateId = null;
      this.stableFrames = 0;
      this.sameSignHoldLockId = null;
      return {
        evaluation: {
          status: hands.length > 0 ? 'unknown_sign' : 'no_hand',
          activePrediction: null,
          topCandidates: handPredictions,
          pendingConfirmation: null,
          conflictCandidates: [],
          activeFusionCandidates: fusion.candidates,
          fusionMissing: fusion.missingDiagnostics,
          handSequence,
          stableFrames: 0,
          requiredFrames: config.stabilityFramesRequired,
          stabilityProgress: 0,
          cooldownRemainingMs: 0,
          temporalMotion,
          lastCommittedSign: this.lastCommittedSign,
          stages: {
            landmarkDetected: true,
            movementDetected,
            candidateGesture: null,
            confirmedGesture: this.lastCommittedSign?.label ?? null,
            translatedPhrase: this.lastCommittedSign?.spokenText ?? '',
          },
        },
        newlyCommitted: null,
        headMovementCommitted: false,
      };
    }

    if (this.sameSignHoldLockId && top.id !== this.sameSignHoldLockId) {
      this.sameSignHoldLockId = null;
    }

    const marginalMin = Math.max(0.58, config.confidenceThreshold - 0.12);
    if (top.confidence >= marginalMin && top.confidence < config.confidenceThreshold) {
      return {
        evaluation: {
          status: 'awaiting_confirmation',
          activePrediction: top,
          topCandidates: handPredictions.length > 0 ? handPredictions : [top],
          pendingConfirmation: top,
          conflictCandidates: [],
          activeFusionCandidates: fusion.candidates,
          fusionMissing: fusion.missingDiagnostics,
          handSequence,
          stableFrames: 0,
          requiredFrames: config.stabilityFramesRequired,
          stabilityProgress: 0,
          cooldownRemainingMs: 0,
          temporalMotion,
          lastCommittedSign: this.lastCommittedSign,
          stages: {
            landmarkDetected: true,
            movementDetected,
            candidateGesture: top.label,
            confirmedGesture: this.lastCommittedSign?.label ?? null,
            translatedPhrase: this.lastCommittedSign?.spokenText ?? '',
          },
        },
        newlyCommitted: null,
        headMovementCommitted: false,
      };
    }

    if (top.confidence < config.confidenceThreshold) {
      this.candidateId = null;
      this.stableFrames = 0;
      return {
        evaluation: {
          status: 'below_threshold',
          activePrediction: top,
          topCandidates: handPredictions.length > 0 ? handPredictions : [top],
          pendingConfirmation: null,
          conflictCandidates: [],
          activeFusionCandidates: fusion.candidates,
          fusionMissing: fusion.missingDiagnostics,
          handSequence,
          stableFrames: 0,
          requiredFrames: config.stabilityFramesRequired,
          stabilityProgress: 0,
          cooldownRemainingMs: 0,
          temporalMotion,
          lastCommittedSign: this.lastCommittedSign,
          stages: {
            landmarkDetected: true,
            movementDetected,
            candidateGesture: top.label,
            confirmedGesture: this.lastCommittedSign?.label ?? null,
            translatedPhrase: this.lastCommittedSign?.spokenText ?? '',
          },
        },
        newlyCommitted: null,
        headMovementCommitted: false,
      };
    }

    const cooldownRemainingMs = Math.max(0, Math.round(this.cooldownUntilMs - nowMs));
    if (
      cooldownRemainingMs > 0 ||
      (this.sameSignHoldLockId === top.id && !config.isSimulatedInput)
    ) {
      return {
        evaluation: {
          status: 'cooldown',
          activePrediction: top,
          topCandidates: handPredictions.length > 0 ? handPredictions : [top],
          pendingConfirmation: null,
          conflictCandidates: [],
          activeFusionCandidates: fusion.candidates,
          fusionMissing: fusion.missingDiagnostics,
          handSequence,
          stableFrames: 0,
          requiredFrames: config.stabilityFramesRequired,
          stabilityProgress: 0,
          cooldownRemainingMs,
          temporalMotion,
          lastCommittedSign: this.lastCommittedSign,
          stages: {
            landmarkDetected: true,
            movementDetected,
            candidateGesture: top.label,
            confirmedGesture: this.lastCommittedSign?.label ?? null,
            translatedPhrase: this.lastCommittedSign?.spokenText ?? '',
          },
        },
        newlyCommitted: null,
        headMovementCommitted: false,
      };
    }

    if (config.autoCommitPaused) {
      return {
        evaluation: {
          status: 'stabilizing',
          activePrediction: top,
          topCandidates: handPredictions.length > 0 ? handPredictions : [top],
          pendingConfirmation: null,
          conflictCandidates: [],
          activeFusionCandidates: fusion.candidates,
          fusionMissing: fusion.missingDiagnostics,
          handSequence,
          stableFrames: 0,
          requiredFrames: config.stabilityFramesRequired,
          stabilityProgress: 0,
          cooldownRemainingMs: 0,
          temporalMotion,
          lastCommittedSign: this.lastCommittedSign,
          stages: {
            landmarkDetected: true,
            movementDetected,
            candidateGesture: top.label,
            confirmedGesture: this.lastCommittedSign?.label ?? null,
            translatedPhrase: this.lastCommittedSign?.spokenText ?? '',
          },
        },
        newlyCommitted: null,
        headMovementCommitted: false,
      };
    }

    const isPreValidatedRule =
      top.modelSource === 'head_pose_rule' ||
      top.modelSource === 'face_expression_rule' ||
      top.modelSource === 'mouth_rule' ||
      top.modelSource === 'pose_rule' ||
      top.modelSource === 'multimodal_fusion' ||
      top.id.startsWith('rule_');

    if (this.candidateId !== top.id) {
      this.candidateId = top.id;
      this.candidateStartMs = nowMs;
      this.stableFrames = 1;
    } else {
      this.stableFrames += 1;
    }

    const reqFrames = config.isSimulatedInput
      ? 1
      : isPreValidatedRule
        ? 1
        : top.gestureType === 'dynamic'
          ? Math.min(3, config.stabilityFramesRequired)
          : config.stabilityFramesRequired;

    const reqDwellMs = config.isSimulatedInput
      ? 0
      : isPreValidatedRule
        ? 0
        : top.gestureType === 'dynamic'
          ? Math.min(250, config.dwellMs)
          : config.dwellMs;

    const elapsedMs = nowMs - this.candidateStartMs;
    const frameProgress = Math.min(1, this.stableFrames / Math.max(1, reqFrames));
    const timeProgress = reqDwellMs > 0 ? Math.min(1, elapsedMs / reqDwellMs) : 1;
    const stabilityProgress = Math.round(Math.min(frameProgress, timeProgress) * 100);

    if (this.stableFrames >= reqFrames && elapsedMs >= reqDwellMs) {
      if (manualConfirm || top.requiresConfirmation || fusion.needsConfirmation) {
        return {
          evaluation: {
            status: 'awaiting_confirmation',
            activePrediction: top,
            topCandidates: handPredictions.length > 0 ? handPredictions : [top],
            pendingConfirmation: top,
            conflictCandidates: [],
            activeFusionCandidates: fusion.candidates,
            fusionMissing: fusion.missingDiagnostics,
            handSequence,
            stableFrames: reqFrames,
            requiredFrames: reqFrames,
            stabilityProgress: 100,
            cooldownRemainingMs: 0,
            temporalMotion,
            lastCommittedSign: this.lastCommittedSign,
            stages: {
              landmarkDetected: true,
              movementDetected,
              candidateGesture: top.label,
              confirmedGesture: this.lastCommittedSign?.label ?? null,
              translatedPhrase: this.lastCommittedSign?.spokenText ?? '',
            },
          },
          newlyCommitted: null,
          headMovementCommitted: false,
        };
      }

      this.cooldownUntilMs = nowMs + config.cooldownMs;
      this.sameSignHoldLockId = top.id;
      this.lastCommittedSign = top;
      this.candidateId = null;
      this.stableFrames = 0;

      if (isPreValidatedRule) {
        this.fusionEngine.markRuleCommitted(top.id, nowMs);
      }

      if (top.gestureType === 'dynamic') {
        this.temporalWindow = [];
      }

      return {
        evaluation: {
          status: 'confirmed',
          activePrediction: top,
          topCandidates: handPredictions.length > 0 ? handPredictions : [top],
          pendingConfirmation: null,
          conflictCandidates: [],
          activeFusionCandidates: fusion.candidates,
          fusionMissing: fusion.missingDiagnostics,
          handSequence,
          stableFrames: reqFrames,
          requiredFrames: reqFrames,
          stabilityProgress: 100,
          cooldownRemainingMs: config.cooldownMs,
          temporalMotion,
          lastCommittedSign: top,
          stages: {
            landmarkDetected: true,
            movementDetected,
            candidateGesture: top.label,
            confirmedGesture: top.label,
            translatedPhrase: top.spokenText,
          },
        },
        newlyCommitted: top,
        headMovementCommitted: top.modelSource === 'head_pose_rule',
      };
    }

    return {
      evaluation: {
        status: 'stabilizing',
        activePrediction: top,
        topCandidates: handPredictions.length > 0 ? handPredictions : [top],
        pendingConfirmation: null,
        conflictCandidates: [],
        activeFusionCandidates: fusion.candidates,
        fusionMissing: fusion.missingDiagnostics,
        handSequence,
        stableFrames: this.stableFrames,
        requiredFrames: reqFrames,
        stabilityProgress,
        cooldownRemainingMs: 0,
        temporalMotion,
        lastCommittedSign: this.lastCommittedSign,
        stages: {
          landmarkDetected: true,
          movementDetected,
          candidateGesture: top.label,
          confirmedGesture: this.lastCommittedSign?.label ?? null,
          translatedPhrase: this.lastCommittedSign?.spokenText ?? '',
        },
      },
      newlyCommitted: null,
      headMovementCommitted: false,
    };
  }

  public markManualConfirmationCommitted(pred: RecognitionPrediction, nowMs: number): void {
    this.cooldownUntilMs = nowMs + 1000;
    this.sameSignHoldLockId = pred.id;
    this.lastCommittedSign = pred;
    this.fusionEngine.markRuleCommitted(pred.id, nowMs);
  }

  private classifyHandAndTrained(
    hands: TrackedHand[],
    engineMode: RecognitionEngineMode,
    channels: ChannelSwitches,
    context: MultimodalFeatureContext,
    waveCyclesRequired: number
  ): RecognitionPrediction[] {
    if (hands.length === 0) return [];
    const motion = analyzeTemporalMotion(this.temporalWindow);
    const neuralReady = neuralClassifier.isTrained();
    const geoOptions = {
      allowSingleHand: channels.hand,
      allowTwoHand: channels.twoHand,
      waveCyclesRequired,
    };

    if (engineMode === 'geometric') {
      return classifyGeometricSign(hands, motion, geoOptions);
    }

    if (engineMode === 'neural') {
      return neuralReady
        ? neuralClassifier.predict(hands, this.temporalWindow, context)
        : [];
    }

    const geo = classifyGeometricSign(hands, motion, geoOptions);
    if (!neuralReady) {
      return geo;
    }

    const neural = neuralClassifier.predict(hands, this.temporalWindow, context);
    const merged = [...neural, ...geo].sort((a, b) => b.confidence - a.confidence);
    const seen = new Set<string>();
    const unique: RecognitionPrediction[] = [];
    for (const item of merged) {
      const key = item.label.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        unique.push(item);
      }
    }
    return unique.slice(0, 3);
  }
}
