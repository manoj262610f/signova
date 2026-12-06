import type {
  ChannelSwitches,
  CustomGestureRule,
  FaceMetrics,
  FusionCandidate,
  FusionMissingDiagnostic,
  FusionRule,
  HandSequenceTelemetry,
  HeadPoseMetrics,
  MouthMetrics,
  PersonalCalibration,
  RecognitionPrediction,
  TrackedHand,
  UpperBodyMetrics,
} from '../types/signova';
import { analyzeFingerStates } from './handFeatures';

export interface MultimodalSnapshot {
  hands: TrackedHand[];
  face: FaceMetrics;
  head: HeadPoseMetrics;
  mouth: MouthMetrics;
  upperBody: UpperBodyMetrics;
  handPredictions: RecognitionPrediction[];
  handSequence: HandSequenceTelemetry;
  calibration: PersonalCalibration;
  waveCyclesRequired: number;
}

export interface FusionResult {
  candidates: FusionCandidate[];
  resolvedPrediction: RecognitionPrediction | null;
  conflicts: RecognitionPrediction[];
  needsConfirmation: RecognitionPrediction | null;
  missingDiagnostics: FusionMissingDiagnostic[];
}

export class MultimodalFusionEngine {
  private lastRuleFiredAt = new Map<string, number>();
  private recentCandidates = new Map<string, FusionCandidate>();
  private activeRuleStartMs = new Map<string, number>();

  public reset(): void {
    this.lastRuleFiredAt.clear();
    this.recentCandidates.clear();
    this.activeRuleStartMs.clear();
  }

  public evaluate(
    snapshot: MultimodalSnapshot,
    customRules: CustomGestureRule[],
    fusionRules: FusionRule[],
    channels: ChannelSwitches,
    nowMs: number,
    globalCooldownMs: number
  ): FusionResult {
    const activeCandidates: FusionCandidate[] = [];

    // 1. Hand & Two-Hand geometric/neural candidates
    for (const pred of snapshot.handPredictions) {
      if (pred.channel === 'two_hand' && !channels.twoHand) continue;
      if (pred.channel === 'hand' && !channels.hand) continue;

      activeCandidates.push({
        id: pred.id,
        source: pred.channel,
        label: pred.label,
        phrase: pred.spokenText,
        confidence: pred.confidence,
        startTime: nowMs,
        endTime: nowMs,
        stability: 1,
        verificationStatus: pred.verificationStatus,
        actionKey: pred.label.toUpperCase(),
      });
    }

    // Add contextual face/mouth candidate keys so fusion rules like "neutral face" or "smile" can combine reliably
    if (channels.face && snapshot.face.detected) {
      activeCandidates.push({
        id: `face_${snapshot.face.currentAction}`,
        source: 'face',
        label: snapshot.face.currentAction.toUpperCase(),
        phrase: snapshot.face.currentAction,
        confidence: snapshot.face.confidence,
        startTime: nowMs - snapshot.face.actionDurationMs,
        endTime: nowMs,
        stability: 1,
        verificationStatus: 'user_shortcut',
        actionKey: snapshot.face.currentAction.toUpperCase(),
      });
    }
    if (channels.mouth && snapshot.mouth.detected && snapshot.mouth.action === 'open') {
      activeCandidates.push({
        id: 'mouth_open_state',
        source: 'mouth',
        label: 'MOUTH_OPEN',
        phrase: 'mouth open',
        confidence: snapshot.mouth.confidence,
        startTime: nowMs - snapshot.mouth.durationMs,
        endTime: nowMs,
        stability: 1,
        verificationStatus: 'user_shortcut',
        actionKey: 'MOUTH_OPEN',
      });
    }

    // 2. Evaluate Custom Rules across Hand Sequence, Face, Blink, Head, Mouth, Pose
    const rulePredictions: Array<{ pred: RecognitionPrediction; priority: number }> = [];

    for (const rule of customRules) {
      if (!rule.enabled) {
        this.activeRuleStartMs.delete(rule.id);
        continue;
      }
      if (rule.channel === 'hand' && !channels.hand) continue;
      if (rule.channel === 'two_hand' && !channels.twoHand) continue;
      if (rule.channel === 'face' && !channels.face) continue;
      if (rule.channel === 'head' && !channels.head) continue;
      if (rule.channel === 'mouth' && !channels.mouth) continue;
      if (rule.channel === 'pose' && !channels.pose) continue;

      const lastFired = this.lastRuleFiredAt.get(rule.id);
      if (
        lastFired !== undefined &&
        nowMs - lastFired < Math.max(rule.cooldownMs, globalCooldownMs * 0.5)
      ) {
        continue;
      }

      const evalOutcome = this.evaluateCustomRule(rule, snapshot, nowMs);
      if (!evalOutcome) {
        this.activeRuleStartMs.delete(rule.id);
        continue;
      }

      activeCandidates.push({
        id: rule.id,
        source: rule.channel,
        label: rule.phrase.toUpperCase(),
        phrase: rule.phrase,
        confidence: evalOutcome.confidence,
        startTime: nowMs - evalOutcome.durationMs,
        endTime: nowMs,
        stability:
          evalOutcome.durationMs >= rule.durationMs
            ? 1
            : Math.min(0.99, evalOutcome.durationMs / Math.max(150, rule.durationMs)),
        verificationStatus: 'user_shortcut',
        actionKey: rule.phrase.toUpperCase(),
      });

      if (evalOutcome.confidence >= rule.threshold && evalOutcome.durationMs >= rule.durationMs) {
        rulePredictions.push({
          priority:
            rule.triggerAction === 'please_be_quiet' ||
            rule.triggerAction === 'food_hand_to_mouth' ||
            rule.triggerAction === 'hello_wave_custom'
              ? 8
              : rule.channel === 'head' || rule.channel === 'mouth'
                ? 6
                : 5,
          pred: {
            id: rule.id,
            label: rule.phrase.toUpperCase(),
            spokenText: rule.phrase,
            confidence: evalOutcome.confidence,
            gestureType: 'dynamic',
            channel: rule.channel,
            modelSource:
              rule.channel === 'head'
                ? 'head_pose_rule'
                : rule.channel === 'face'
                  ? 'face_expression_rule'
                  : rule.channel === 'mouth'
                    ? 'mouth_rule'
                    : rule.channel === 'pose'
                      ? 'pose_rule'
                      : 'geometric_baseline',
            verificationStatus: 'user_shortcut',
            reasoning: evalOutcome.reasoning,
            timestamp: nowMs,
            startTimeMs: nowMs - evalOutcome.durationMs,
            endTimeMs: nowMs,
            requiresConfirmation: rule.requireConfirmation,
          },
        });
      }
    }

    // Keep 1.6s temporal window of candidates across channels for Multimodal Fusion Rules
    for (const c of activeCandidates) {
      this.recentCandidates.set(`${c.source}:${c.actionKey}`, c);
    }
    for (const [k, v] of this.recentCandidates.entries()) {
      if (nowMs - v.endTime > 1600) {
        this.recentCandidates.delete(k);
      }
    }

    // 3. Evaluate Multimodal Fusion Rules + report explicit missing-input diagnostics
    let fusedWinner: { pred: RecognitionPrediction; priority: number } | null = null;
    const missingDiagnostics: FusionMissingDiagnostic[] = [];

    if (channels.fusion) {
      for (const fRule of fusionRules) {
        if (!fRule.enabled || !fRule.validated) continue;
        const lastFired = this.lastRuleFiredAt.get(fRule.id);
        if (lastFired !== undefined && nowMs - lastFired < fRule.cooldownMs) continue;

        const primary = this.findMatchingCandidate(
          fRule.primaryChannel,
          fRule.primaryAction,
          nowMs,
          fRule.windowMs
        );
        const secondary =
          fRule.secondaryChannel && fRule.secondaryAction
            ? this.findMatchingCandidate(
                fRule.secondaryChannel,
                fRule.secondaryAction,
                nowMs,
                fRule.windowMs
              )
            : null;

        if (primary && primary.confidence >= fRule.minConfidence && fRule.secondaryChannel && !secondary) {
          const channelVisible =
            fRule.secondaryChannel === 'face' || fRule.secondaryChannel === 'mouth' || fRule.secondaryChannel === 'head'
              ? snapshot.face.detected
              : fRule.secondaryChannel === 'hand' || fRule.secondaryChannel === 'two_hand'
                ? snapshot.hands.length > 0
                : snapshot.upperBody.detected;

          missingDiagnostics.push({
            ruleId: fRule.id,
            ruleName: fRule.name,
            presentInput: `${fRule.primaryChannel}: ${primary.label}`,
            missingInput: channelVisible
              ? `Waiting for ${fRule.secondaryChannel} action (${fRule.secondaryAction})`
              : `Missing ${fRule.secondaryChannel} visibility in camera frame`,
          });
          continue;
        }

        if (!primary && secondary && secondary.confidence >= fRule.minConfidence) {
          missingDiagnostics.push({
            ruleId: fRule.id,
            ruleName: fRule.name,
            presentInput: `${fRule.secondaryChannel}: ${secondary.actionKey}`,
            missingInput:
              snapshot.hands.length > 0
                ? `Waiting for ${fRule.primaryAction} hand gesture`
                : `Missing ${fRule.primaryChannel} visibility in camera frame`,
          });
          continue;
        }

        if (primary && secondary && primary.confidence >= fRule.minConfidence && secondary.confidence >= fRule.minConfidence) {
          const combinedConf = Number(
            Math.min(0.97, (primary.confidence + secondary.confidence) * 0.5).toFixed(2)
          );
          const candidatePred: RecognitionPrediction = {
            id: fRule.id,
            label: fRule.outputPhrase.replace(/[.!?]+$/, '').toUpperCase(),
            spokenText: fRule.outputPhrase,
            confidence: combinedConf,
            gestureType: 'dynamic',
            channel: 'multimodal',
            modelSource: 'multimodal_fusion',
            verificationStatus: 'user_shortcut',
            reasoning: `Fused ${primary.source} (${primary.label}) + ${secondary.source} (${secondary.actionKey}) within ${fRule.windowMs}ms`,
            timestamp: nowMs,
            startTimeMs: Math.min(primary.startTime, secondary.startTime),
            endTimeMs: nowMs,
            requiresConfirmation: fRule.requireConfirmation,
          };
          if (!fusedWinner || fRule.priority > fusedWinner.priority) {
            fusedWinner = { pred: candidatePred, priority: fRule.priority };
          }
        }
      }
    }

    if (fusedWinner) {
      return {
        candidates: Array.from(this.recentCandidates.values()),
        resolvedPrediction: fusedWinner.pred,
        conflicts: [],
        needsConfirmation: fusedWinner.pred.requiresConfirmation ? fusedWinner.pred : null,
        missingDiagnostics,
      };
    }

    // 4. Prioritize smart sequence custom hand rules if matched cleanly, else baseline hand, else non-hand rule
    const topHandRule =
      rulePredictions
        .filter((r) => r.pred.channel === 'hand' || r.pred.channel === 'two_hand')
        .sort((a, b) => b.priority - a.priority)[0]?.pred ?? null;

    const shushInProgress =
      snapshot.handSequence.shushIndexPose &&
      activeCandidates.some((c) => c.id === 'rule_please_be_quiet' || c.label === 'PLEASE BE QUIET');
    const foodInProgress =
      snapshot.handSequence.eatingShapeDetected &&
      (snapshot.handSequence.movementDirection === 'towards_mouth' ||
        snapshot.handSequence.faceProximity === 'near_mouth' ||
        snapshot.handSequence.faceProximity === 'near_lips') &&
      activeCandidates.some((c) => c.id === 'rule_food_hand_to_mouth' || c.label === 'I WANT FOOD');

    const filteredBaselineHand = snapshot.handPredictions.filter((p) => {
      if (shushInProgress && (p.id === 'one_you' || p.label === 'ONE')) return false;
      if (foodInProgress && (p.id === 'ok' || p.id === 'no_fist' || p.label === 'OK' || p.label === 'NO')) {
        return false;
      }
      return true;
    });

    const topHand = topHandRule ?? filteredBaselineHand[0] ?? null;

    const topNonHandRule =
      rulePredictions
        .filter((r) => r.pred.channel !== 'hand' && r.pred.channel !== 'two_hand')
        .sort((a, b) => b.priority - a.priority)[0]?.pred ?? null;

    // Conflict detection across unrelated simultaneous channels (Hand vs Face/Head/Mouth)
    if (
      topHand &&
      topNonHandRule &&
      topHand.spokenText.toLowerCase() !== topNonHandRule.spokenText.toLowerCase() &&
      topHand.confidence >= 0.72 &&
      topNonHandRule.confidence >= 0.72
    ) {
      return {
        candidates: Array.from(this.recentCandidates.values()),
        resolvedPrediction: null,
        conflicts: [topHand, topNonHandRule],
        needsConfirmation: null,
        missingDiagnostics,
      };
    }

    if (topHand) {
      return {
        candidates: Array.from(this.recentCandidates.values()),
        resolvedPrediction: topHand,
        conflicts: [],
        needsConfirmation: topHand.requiresConfirmation ? topHand : null,
        missingDiagnostics,
      };
    }

    if (topNonHandRule) {
      return {
        candidates: Array.from(this.recentCandidates.values()),
        resolvedPrediction: topNonHandRule,
        conflicts: [],
        needsConfirmation: topNonHandRule.requiresConfirmation ? topNonHandRule : null,
        missingDiagnostics,
      };
    }

    return {
      candidates: Array.from(this.recentCandidates.values()),
      resolvedPrediction: null,
      conflicts: [],
      needsConfirmation: null,
      missingDiagnostics,
    };
  }

  public markRuleCommitted(ruleId: string, nowMs: number): void {
    this.lastRuleFiredAt.set(ruleId, nowMs);
    this.activeRuleStartMs.delete(ruleId);
  }

  private getTrackedHoldDuration(ruleId: string, nowMs: number): number {
    const start = this.activeRuleStartMs.get(ruleId);
    if (!start) {
      this.activeRuleStartMs.set(ruleId, nowMs);
      return 0;
    }
    return Math.max(0, Math.round(nowMs - start));
  }

  private findMatchingCandidate(
    channel: FusionRule['primaryChannel'],
    actionKey: string,
    nowMs: number,
    windowMs: number
  ): FusionCandidate | null {
    const target = actionKey.toUpperCase();
    for (const c of this.recentCandidates.values()) {
      if (nowMs - c.endTime > windowMs) continue;
      if (c.stability < 1) continue;
      if (
        (c.source === channel || (channel === 'hand' && c.source === 'two_hand')) &&
        (c.actionKey.toUpperCase() === target || c.label.toUpperCase() === target)
      ) {
        return c;
      }
    }
    return null;
  }

  private evaluateCustomRule(
    rule: CustomGestureRule,
    snap: MultimodalSnapshot,
    nowMs: number
  ): { confidence: number; durationMs: number; reasoning: string } | null {
    const { face, head, mouth, upperBody, hands, handSequence, waveCyclesRequired } = snap;
    const primaryFinger = hands.length > 0 ? analyzeFingerStates(hands[0].landmarks) : null;

    switch (rule.triggerAction) {
      case 'hello_wave_custom': {
        if (hands.length === 0 || !primaryFinger) return null;
        const openPalm =
          primaryFinger.index &&
          primaryFinger.middle &&
          primaryFinger.ring &&
          primaryFinger.pinky &&
          primaryFinger.palmOrientation === 'upright';
        if (!openPalm || handSequence.waveCycles < waveCyclesRequired) return null;
        return {
          confidence: Number(Math.min(0.96, 0.8 + handSequence.waveCycles * 0.04).toFixed(2)),
          durationMs: handSequence.durationMs || 350,
          reasoning: `Open upright palm waved side-to-side (${handSequence.waveCycles} cycles)`,
        };
      }

      case 'food_hand_to_mouth': {
        if (hands.length === 0) return null;
        // Strict: must have configured eating/bunched hand shape AND approach or hover near mouth (never random 5-finger touch!)
        const nearOrApproachingMouth =
          handSequence.movementDirection === 'towards_mouth' ||
          handSequence.faceProximity === 'near_mouth' ||
          handSequence.faceProximity === 'near_lips';
        if (!handSequence.eatingShapeDetected || !nearOrApproachingMouth) return null;
        // Maximum movement duration guard (avoids resting hand indefinitely near mouth)
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        if (dur > 2800) return null;
        return {
          confidence: 0.89,
          durationMs: Math.max(dur, handSequence.durationMs),
          reasoning: `Eating hand shape approaching mouth (dist ${handSequence.mouthDistanceRatio ?? 'n/a'})`,
        };
      }

      case 'please_be_quiet': {
        if (hands.length === 0 || !handSequence.shushIndexPose) return null;
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        return {
          confidence: 0.9,
          durationMs: dur,
          reasoning: `Index finger held steadily near lips (${dur}ms, dist ${handSequence.mouthDistanceRatio ?? 'n/a'})`,
        };
      }

      case 'stop_open_palm': {
        if (hands.length === 0 || !primaryFinger) return null;
        const isOpenStill =
          primaryFinger.thumb &&
          primaryFinger.index &&
          primaryFinger.middle &&
          primaryFinger.ring &&
          primaryFinger.pinky &&
          primaryFinger.palmOrientation === 'upright' &&
          handSequence.movementDirection === 'stationary';
        if (!isOpenStill) return null;
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        return {
          confidence: 0.88,
          durationMs: dur,
          reasoning: 'Stationary upright open palm held forward',
        };
      }

      case 'good_thumb_up': {
        if (hands.length === 0 || !primaryFinger) return null;
        const thumbUp =
          primaryFinger.thumb &&
          primaryFinger.thumbDirection === 'up' &&
          !primaryFinger.index &&
          !primaryFinger.middle &&
          !primaryFinger.ring &&
          !primaryFinger.pinky;
        if (!thumbUp) return null;
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        return {
          confidence: 0.91,
          durationMs: dur,
          reasoning: 'Thumb pointing upward with curled fingers',
        };
      }

      case 'me_index_self': {
        if (hands.length === 0 || !handSequence.pointingToSelf) return null;
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        return {
          confidence: 0.84,
          durationMs: dur,
          reasoning: 'Index finger pointing inward toward self',
        };
      }

      case 'help_hand_to_chest': {
        if (hands.length === 0 || handSequence.movementDirection !== 'towards_chest') return null;
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        return {
          confidence: 0.85,
          durationMs: dur,
          reasoning: 'Hand moving deliberately toward chest',
        };
      }

      case 'go_away_push': {
        if (hands.length === 0 || handSequence.movementDirection !== 'away_from_body') return null;
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        return {
          confidence: 0.84,
          durationMs: dur,
          reasoning: 'Hand moving outward away from body',
        };
      }

      case 'two_hand_thank_you': {
        if (hands.length < 2 || handSequence.movementDirection !== 'hands_together') return null;
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        return {
          confidence: 0.87,
          durationMs: dur,
          reasoning: 'Two hands brought together deliberately',
        };
      }

      case 'question_hand_raised': {
        if (hands.length === 0 || !handSequence.handRaisedHigh) return null;
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        return {
          confidence: 0.85,
          durationMs: dur,
          reasoning: 'Hand raised and held steadily in upper zone',
        };
      }

      case 'head_down':
        if (!head.detected || !head.neutralResetComplete || head.motionAction !== 'head_down') {
          return null;
        }
        return {
          confidence: head.confidence,
          durationMs: head.durationMs,
          reasoning: `Deliberate downward head tilt (pitch ${head.pitchDeg}°)`,
        };

      case 'head_up':
        if (!head.detected || !head.neutralResetComplete || head.motionAction !== 'head_up') {
          return null;
        }
        return {
          confidence: head.confidence,
          durationMs: head.durationMs,
          reasoning: `Deliberate upward head tilt (pitch +${head.pitchDeg}°)`,
        };

      case 'head_left':
        if (
          !head.detected ||
          !head.neutralResetComplete ||
          (head.motionAction !== 'head_left' && head.motionAction !== 'head_tilt_left')
        ) {
          return null;
        }
        return {
          confidence: head.confidence,
          durationMs: head.durationMs,
          reasoning: `Deliberate left head tilt (roll ${head.rollDeg}°, yaw ${head.yawDeg}°)`,
        };

      case 'head_right':
        if (
          !head.detected ||
          !head.neutralResetComplete ||
          (head.motionAction !== 'head_right' && head.motionAction !== 'head_tilt_right')
        ) {
          return null;
        }
        return {
          confidence: head.confidence,
          durationMs: head.durationMs,
          reasoning: `Deliberate right head tilt (roll ${head.rollDeg}°, yaw ${head.yawDeg}°)`,
        };

      case 'head_tilt':
        if (!head.detected || !head.neutralResetComplete) return null;
        if (head.motionAction !== 'head_tilt_left' && head.motionAction !== 'head_tilt_right') {
          return null;
        }
        return {
          confidence: head.confidence,
          durationMs: head.durationMs,
          reasoning: `Deliberate lateral head tilt (roll ${head.rollDeg}°)`,
        };

      case 'deliberate_blink':
        if (!face.detected || !face.blinkDetected) return null;
        return {
          confidence: 0.91,
          durationMs: face.deliberateBlinkDurationMs,
          reasoning: `Intentional blink sequence (${face.deliberateBlinkDurationMs}ms; natural blinks ignored)`,
        };

      case 'smile':
        if (!face.detected || face.currentAction !== 'smile') return null;
        return {
          confidence: face.confidence,
          durationMs: face.actionDurationMs,
          reasoning: `Sustained smile (${Math.round(face.smileScore * 100)}%, ${face.actionDurationMs}ms)`,
        };

      case 'eyebrow_raise':
        if (!face.detected || face.currentAction !== 'eyebrow_raise') return null;
        return {
          confidence: face.confidence,
          durationMs: face.actionDurationMs,
          reasoning: `Raised eyebrows sustained (${face.actionDurationMs}ms)`,
        };

      case 'eyes_closed':
        if (!face.detected || face.currentAction !== 'eyes_closed') return null;
        return {
          confidence: face.confidence,
          durationMs: face.actionDurationMs,
          reasoning: `Sustained eye closure (${face.actionDurationMs}ms)`,
        };

      case 'mouth_open':
        if (!mouth.detected || (mouth.action !== 'open' && mouth.action !== 'repeated_open')) {
          return null;
        }
        return {
          confidence: mouth.confidence,
          durationMs: mouth.durationMs,
          reasoning: `Deliberate mouth opening (aperture ${mouth.apertureRatio}, ${mouth.durationMs}ms)`,
        };

      case 'two_hand_proximate': {
        if (hands.length < 2) return null;
        const cA = hands[0].landmarks[9];
        const cB = hands[1].landmarks[9];
        const dist = Math.hypot(cA.x - cB.x, cA.y - cB.y);
        if (dist > 0.24) return null;
        const dur = this.getTrackedHoldDuration(rule.id, nowMs);
        return {
          confidence: 0.86,
          durationMs: dur,
          reasoning: `Two hands proximate (${dist.toFixed(2)} screen units)`,
        };
      }

      case 'pose_arm_raise':
        if (!upperBody.detected || (!upperBody.leftArmRaised && !upperBody.rightArmRaised)) {
          return null;
        }
        return {
          confidence: upperBody.confidence,
          durationMs: 450,
          reasoning: 'Upper-body raised arm detected',
        };

      default:
        return null;
    }
  }
}
