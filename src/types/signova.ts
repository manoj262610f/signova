export type NavModule =
  | 'interpreter'
  | 'practice'
  | 'calibration'
  | 'multimodal'
  | 'hand_lab'
  | 'face_head_lab'
  | 'mouth_lab'
  | 'train'
  | 'custom_builder'
  | 'dictionary'
  | 'communication'
  | 'emergency'
  | 'transcript'
  | 'profile'
  | 'settings'
  | 'diagnostics';

export type RecognitionEngineMode = 'hybrid' | 'geometric' | 'neural';

export type GestureKind = 'static' | 'dynamic';

export type InputChannel =
  | 'hand'
  | 'two_hand'
  | 'face'
  | 'head'
  | 'mouth'
  | 'pose'
  | 'multimodal';

export type VerificationStatus =
  | 'validated_isl_reference'
  | 'validated_baseline'
  | 'experimental'
  | 'custom_user_trained'
  | 'user_shortcut'
  | 'unverified';

export interface LandmarkPoint {
  x: number;
  y: number;
  z: number;
}

export interface TrackedHand {
  landmarks: LandmarkPoint[];
  worldLandmarks: LandmarkPoint[];
  handedness: 'Left' | 'Right';
  score: number;
}

export type FaceActionType =
  | 'neutral'
  | 'smile'
  | 'eyebrow_raise'
  | 'eyebrow_lower'
  | 'eye_blink'
  | 'eyes_closed'
  | 'mouth_open'
  | 'lip_movement';

export type SmartExpressionId =
  | 'smile'
  | 'neutral'
  | 'eyebrows_raised'
  | 'eyebrows_lowered'
  | 'eyes_blinking'
  | 'eyes_closed'
  | 'eyes_opened'
  | 'head_left'
  | 'head_right'
  | 'head_up'
  | 'head_down'
  | 'mouth_opened'
  | 'mouth_closed'
  | 'lips_moving'
  | 'cheeks_raised';

export interface SmartExpressionItem {
  id: SmartExpressionId;
  name: string;
  detected: boolean;
  confidence: number;
  explanation: string;
  meaning: string | null;
  status: 'Confirmed' | 'Candidate' | 'Waiting' | 'Display Only';
  channel: 'face' | 'head' | 'mouth';
}

export interface FaceMetrics {
  detected: boolean;
  landmarkCount: number;
  landmarks: LandmarkPoint[];
  eyeAspectRatio: number;
  eyebrowEyeDistance: number;
  smileScore: number;
  eyebrowRaiseScore: number;
  eyebrowFurrowScore: number;
  eyeCloseScore: number;
  blinkDetected: boolean;
  naturalBlinkCount: number;
  deliberateBlinkDurationMs: number;
  mouthOpenRatio: number;
  mouthWidthRatio: number;
  lipMovementScore: number;
  cheekRaiseScore: number;
  currentAction: FaceActionType;
  actionDurationMs: number;
  confidence: number;
  lastConfirmedAction: string | null;
}

export type HeadDirection = 'forward' | 'down' | 'up' | 'left' | 'right';

export type HeadMotionAction =
  | 'neutral'
  | 'head_down'
  | 'head_up'
  | 'head_left'
  | 'head_right'
  | 'head_tilt_left'
  | 'head_tilt_right';

export interface HeadPoseMetrics {
  detected: boolean;
  pitchDeg: number; // negative = down, positive = up
  yawDeg: number; // negative = left, positive = right
  rollDeg: number; // tilt
  direction: HeadDirection;
  motionAction: HeadMotionAction;
  durationMs: number;
  neutralResetComplete: boolean;
  confidence: number;
  lastConfirmedMovement: string | null;
}

export type MouthActionType =
  | 'closed'
  | 'open'
  | 'opening_closing'
  | 'lip_movement'
  | 'repeated_open';

export interface MouthMetrics {
  detected: boolean;
  apertureRatio: number;
  widthRatio: number;
  lipVelocity: number;
  action: MouthActionType;
  openCycles: number;
  durationMs: number;
  confidence: number;
  candidatePhrase: string | null;
  confirmedPhrase: string | null;
}

export interface UpperBodyMetrics {
  detected: boolean;
  landmarkCount: number;
  landmarks: LandmarkPoint[];
  shoulderSlopeDeg: number;
  leftArmRaised: boolean;
  rightArmRaised: boolean;
  handsNearChest: boolean;
  handsNearFace: boolean;
  torsoLean: 'upright' | 'left' | 'right' | 'forward';
  confidence: number;
}

export type SubsystemLoadStatus =
  | 'idle'
  | 'loading'
  | 'ready'
  | 'unavailable'
  | 'error'
  | 'disabled';

export interface TrackingDiagnostics {
  cameraStatus: 'idle' | 'starting' | 'active' | 'permission_denied' | 'error';
  mediapipeStatus: 'idle' | 'initializing' | 'ready' | 'error';
  handModelStatus: SubsystemLoadStatus;
  faceModelStatus: SubsystemLoadStatus;
  poseModelStatus: SubsystemLoadStatus;
  handsDetected: number;
  faceDetected: boolean;
  poseDetected: boolean;
  landmarkCount: number;
  faceLandmarkCount: number;
  poseLandmarkCount: number;
  trackingConfidence: number;
  handIdentitySummary: string;
  landmarkStability: number; // 0..100 measured stability score
  cameraOrientation: 'portrait' | 'landscape';
  mirroringStatus: 'mirrored_selfie' | 'standard_unmirrored';
  recognitionReadiness: 'ready' | 'warming_up' | 'waiting_for_subject' | 'paused' | 'error';
  facingModeActive: 'user' | 'environment';
  inferenceTimeMs: number;
  fps: number;
  resolution: string;
  lightingStatus: 'unknown' | 'good' | 'low_light' | 'overexposed';
  handPresenceEvent: 'none' | 'entered' | 'tracking' | 'left';
  tabVisible: boolean;
}

export type HandMovementSemantic =
  | 'stationary'
  | 'left'
  | 'right'
  | 'side_to_side'
  | 'towards_face'
  | 'towards_mouth'
  | 'away_from_face'
  | 'towards_chest'
  | 'away_from_body'
  | 'hands_together'
  | 'up'
  | 'down';

export type FaceProximityZone =
  | 'unknown'
  | 'near_lips'
  | 'near_mouth'
  | 'near_face'
  | 'near_chest'
  | 'far';

export interface HandSequenceTelemetry {
  detectedHand: 'Right' | 'Left' | 'Both' | 'None';
  handsInvolved: 0 | 1 | 2;
  handShape: string;
  palmDirection: 'upright' | 'sideways' | 'downward' | 'none';
  movementDirection: HandMovementSemantic;
  movementSequence: string;
  faceProximity: FaceProximityZone;
  mouthDistanceRatio: number | null;
  faceDistanceRatio: number | null;
  speed: number;
  durationMs: number;
  waveCycles: number;
  startPos: { x: number; y: number } | null;
  endPos: { x: number; y: number } | null;
  handRaisedHigh: boolean;
  pointingToSelf: boolean;
  eatingShapeDetected: boolean;
  shushIndexPose: boolean;
}

export type MotionDirection = 'stationary' | 'left' | 'right' | 'up' | 'down' | 'wave';

export interface TemporalMotionSummary {
  frameCount: number;
  durationMs: number;
  motionDirection: MotionDirection;
  motionSpeed: number;
  horizontalSpan: number;
  verticalSpan: number;
  directionReversalsX: number;
  isDynamicMotion: boolean;
}

export interface FingerStateSummary {
  thumb: boolean;
  index: boolean;
  middle: boolean;
  ring: boolean;
  pinky: boolean;
  pinchThumbIndex: boolean;
  thumbDirection: 'up' | 'down' | 'side';
  palmOrientation: 'upright' | 'sideways' | 'downward';
  spreadRatio: number;
  handRollDeg: number;
}

export interface RecognitionPrediction {
  id: string;
  label: string;
  spokenText: string;
  confidence: number;
  gestureType: GestureKind;
  channel: InputChannel;
  modelSource:
    | 'geometric_baseline'
    | 'tfjs_static'
    | 'tfjs_dynamic'
    | 'head_pose_rule'
    | 'face_expression_rule'
    | 'mouth_rule'
    | 'pose_rule'
    | 'multimodal_fusion';
  verificationStatus: VerificationStatus;
  reasoning: string;
  timestamp: number;
  startTimeMs?: number;
  endTimeMs?: number;
  requiresConfirmation?: boolean;
}

export interface FusionCandidate {
  id: string;
  source: InputChannel;
  label: string;
  phrase: string;
  confidence: number;
  startTime: number;
  endTime: number;
  stability: number; // 0..1
  verificationStatus: VerificationStatus;
  actionKey: string;
}

export interface FusionRule {
  id: string;
  name: string;
  primaryChannel: InputChannel;
  primaryAction: string;
  secondaryChannel?: InputChannel;
  secondaryAction?: string;
  outputPhrase: string;
  priority: number;
  minConfidence: number;
  windowMs: number;
  cooldownMs: number;
  requireConfirmation: boolean;
  enabled: boolean;
  validated: boolean;
}

export type CustomTriggerAction =
  | 'head_down'
  | 'head_up'
  | 'head_left'
  | 'head_right'
  | 'head_tilt'
  | 'smile'
  | 'deliberate_blink'
  | 'mouth_open'
  | 'eyebrow_raise'
  | 'eyes_closed'
  | 'hello_wave_custom'
  | 'food_hand_to_mouth'
  | 'please_be_quiet'
  | 'stop_open_palm'
  | 'good_thumb_up'
  | 'me_index_self'
  | 'help_hand_to_chest'
  | 'go_away_push'
  | 'two_hand_thank_you'
  | 'question_hand_raised'
  | 'two_hand_proximate'
  | 'pose_arm_raise'
  | 'tfjs_trained';

export interface CustomGestureRule {
  id: string;
  name: string;
  phrase: string;
  channel: InputChannel;
  triggerAction: CustomTriggerAction;
  enabled: boolean;
  isDefaultShortcut: boolean;
  durationMs: number;
  threshold: number;
  cooldownMs: number;
  requireConfirmation: boolean;
  speakEnabled: boolean;
  description: string;
}

export interface RecognitionStageStatus {
  landmarkDetected: boolean;
  movementDetected: boolean;
  candidateGesture: string | null;
  confirmedGesture: string | null;
  translatedPhrase: string;
}

export interface FusionMissingDiagnostic {
  ruleId: string;
  ruleName: string;
  presentInput: string;
  missingInput: string;
}

export interface PipelineEvaluationState {
  status:
    | 'no_hand'
    | 'unknown_sign'
    | 'below_threshold'
    | 'stabilizing'
    | 'awaiting_confirmation'
    | 'conflict_resolution'
    | 'confirmed'
    | 'cooldown';
  activePrediction: RecognitionPrediction | null;
  topCandidates: RecognitionPrediction[];
  pendingConfirmation: RecognitionPrediction | null;
  conflictCandidates: RecognitionPrediction[];
  activeFusionCandidates: FusionCandidate[];
  fusionMissing: FusionMissingDiagnostic[];
  handSequence: HandSequenceTelemetry;
  stableFrames: number;
  requiredFrames: number;
  stabilityProgress: number; // 0..100
  cooldownRemainingMs: number;
  temporalMotion: TemporalMotionSummary;
  lastCommittedSign: RecognitionPrediction | null;
  stages: RecognitionStageStatus;
}

export type SignCategory =
  | 'Greetings'
  | 'Everyday communication'
  | 'Food and drinks'
  | 'Education'
  | 'Family'
  | 'Emotions'
  | 'Health and emergency'
  | 'Travel'
  | 'Questions'
  | 'Numbers'
  | 'Common actions'
  | 'Social communication'
  | 'Custom phrases';

export interface SignSvgPose {
  thumb: boolean;
  index: boolean;
  middle: boolean;
  ring: boolean;
  pinky: boolean;
  twoHands?: boolean;
  pinch?: boolean;
  thumbUp?: boolean;
  motionArrow?: 'wave' | 'forward' | 'inward' | 'upward' | 'together';
}

export interface SignDictionaryItem {
  id: string;
  label: string;
  spokenPhrase: string;
  category: SignCategory;
  gestureType: GestureKind;
  handsRequired: 1 | 2;
  handConfiguration: string;
  movementSequence: string;
  orientation: string;
  facialRequirement: string;
  confidenceThreshold: number;
  examplePhrase: string;
  geometricSupported: boolean;
  verificationStatus: VerificationStatus;
  fingerPattern: string;
  howToSign: string;
  islNote: string;
  mediaStatus: 'svg_diagram_only' | 'written_guide_only';
  svgPose: SignSvgPose;
}

export interface TrainingSample {
  id: string;
  label: string;
  spokenPhrase: string;
  category: SignCategory;
  channel: InputChannel;
  gestureType: GestureKind;
  features: number[]; // Multimodal normalized vector
  landmarks: LandmarkPoint[];
  sequenceLength?: number;
  createdAt: number;
}

export interface TrainingProgressPoint {
  epoch: number;
  loss: number;
  accuracy: number;
}

export interface PerClassEvaluation {
  label: string;
  trainCount: number;
  testCount: number;
  correctCount: number;
  testAccuracy: number | null;
}

export type NeuralModelStatus = 'not_trained' | 'insufficient_data' | 'trained';

export interface TrainedModelMeta {
  trainedAt: number;
  epochs: number;
  finalLoss: number;
  trainAccuracy: number;
  testAccuracy: number | null;
  totalTrainSamples: number;
  totalTestSamples: number;
  labels: string[];
  channels: Record<string, InputChannel>;
  gestureTypes: Record<string, GestureKind>;
  spokenMap: Record<string, string>;
  sampleCounts: Record<string, number>;
  perClassEval: PerClassEvaluation[];
  featureDim: number;
}

export interface ConversationEntry {
  id: string;
  speaker: 'signer' | 'partner';
  rawGloss?: string;
  text: string;
  timestamp: number;
  spoken: boolean;
  speechStatus?: SpeechEngineState;
  channel?: InputChannel | 'text' | 'speech_to_text' | 'emergency';
  confidence?: number;
  userConfirmed?: boolean;
  favorite?: boolean;
  engine?: string;
}

export interface FavoritePhrase {
  id: string;
  label: string;
  text: string;
  category: 'Quick' | 'Emergency' | 'Custom';
  validated: boolean;
}

export interface DictionaryProgress {
  practicedIds: string[];
  favoriteIds: string[];
  passedRecognitionTestIds: string[];
  totalPracticeSessions: number;
  lastPracticedAt: number | null;
}

export interface LocalUserProfile {
  displayName: string;
  preferredMode: NavModule;
  preferredLanguage: string;
  preferredVoiceURI: string;
  isSignedInLocal: boolean;
  updatedAt: number;
}

export interface ChannelSwitches {
  hand: boolean;
  twoHand: boolean;
  face: boolean;
  head: boolean;
  mouth: boolean;
  pose: boolean;
  fusion: boolean;
}

export interface PersonalCalibration {
  cameraCalibrated: boolean;
  swapHandedness: boolean;
  preferredFacingMode: 'user' | 'environment';
  faceCalibrated: boolean;
  calibratedAt: number | null;
  baselineEyeAspectRatio: number;
  baselineBrowEyeDist: number;
  baselineMouthAperture: number;
  baselineMouthWidth: number;
  baselineSmileRatio: number;
  baselinePitchDeg: number;
  baselineYawDeg: number;
  baselineRollDeg: number;
  handMouthReachThreshold: number;
  shushMouthDistanceThreshold: number;
  blinkMinCloseMs: number;
  blinkMaxCloseMs: number;
}

export interface AppSettings {
  theme: 'light' | 'dark';
  highContrast: boolean;
  reducedMotion: boolean;
  fontSizeScale: 'normal' | 'large' | 'xl';
  soundFeedback: boolean;
  manualConfirmationMode: boolean;
  mirrored: boolean;
  preferredFacingMode: 'user' | 'environment';
  showSkeleton: boolean;
  showFaceOverlay: boolean;
  showPoseOverlay: boolean;
  showLandmarkIndices: boolean;
  stabilityFramesRequired: number;
  dwellMs: number;
  cooldownMs: number;
  gestureSensitivity: number; // 0.5..1.5
  waveCyclesRequired: number; // 1..4
  confidenceThreshold: number;
  autoSpeakOnCommit: boolean;
  naturalGrammar: boolean;
  autoPunctuation: boolean;
  speechRate: number;
  speechPitch: number;
  speechVolume: number; // 0..1
  speechLanguage: string;
  selectedVoiceURI: string;
  largeCaptionMode: boolean;
  engineMode: RecognitionEngineMode;
  channels: ChannelSwitches;
}

export type SpeechEngineState =
  | 'audio_not_enabled'
  | 'voice_loading'
  | 'ready'
  | 'speaking'
  | 'paused'
  | 'completed'
  | 'interrupted'
  | 'error'
  | 'voice_unavailable';
