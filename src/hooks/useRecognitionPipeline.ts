import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { formatNaturalEnglish } from '../data/islDictionary';
import { buildSmartFaceExpressions } from '../services/faceHeadMouthEngine';
import { EMPTY_HAND_SEQUENCE } from '../services/handFeatures';
import { RecognitionController } from '../services/recognitionController';
import { speechController, type SpeechSnapshot } from '../services/speechService';
import type { FrameSubscriber, LiveTelemetrySnapshot } from './useHandTracker';
import type {
  AppSettings,
  ConversationEntry,
  CustomGestureRule,
  FaceMetrics,
  FusionRule,
  HeadPoseMetrics,
  MouthMetrics,
  PersonalCalibration,
  PipelineEvaluationState,
  RecognitionPrediction,
  SmartExpressionItem,
} from '../types/signova';

interface UseRecognitionPipelineArgs {
  subscribeFrame: (listener: FrameSubscriber) => () => void;
  getLatestTelemetry: () => LiveTelemetrySnapshot;
  faceMetrics: FaceMetrics;
  headMetrics: HeadPoseMetrics;
  mouthMetrics: MouthMetrics;
  cameraActive: boolean;
  isSimulatedInput: boolean;
  settings: AppSettings;
  calibration: PersonalCalibration;
  customRules: CustomGestureRule[];
  fusionRules: FusionRule[];
  onAddTranscriptEntry: (entry: Omit<ConversationEntry, 'id' | 'timestamp'>) => void;
  onHeadCommitted: () => void;
  onChannelConfirmed: (channel: 'face' | 'head' | 'mouth', text: string) => void;
}

const EVAL_UI_FLUSH_INTERVAL_MS = 110;

const INITIAL_EVALUATION: PipelineEvaluationState = {
  status: 'no_hand',
  activePrediction: null,
  topCandidates: [],
  pendingConfirmation: null,
  conflictCandidates: [],
  activeFusionCandidates: [],
  fusionMissing: [],
  handSequence: EMPTY_HAND_SEQUENCE,
  stableFrames: 0,
  requiredFrames: 7,
  stabilityProgress: 0,
  cooldownRemainingMs: 0,
  temporalMotion: {
    frameCount: 0,
    durationMs: 0,
    motionDirection: 'stationary',
    motionSpeed: 0,
    horizontalSpan: 0,
    verticalSpan: 0,
    directionReversalsX: 0,
    isDynamicMotion: false,
  },
  lastCommittedSign: null,
  stages: {
    landmarkDetected: false,
    movementDetected: false,
    candidateGesture: null,
    confirmedGesture: null,
    translatedPhrase: '',
  },
};

function evaluationMeaningfullyChanged(
  prev: PipelineEvaluationState,
  next: PipelineEvaluationState
): boolean {
  if (prev.status !== next.status) return true;
  if (prev.activePrediction?.id !== next.activePrediction?.id) return true;
  if (prev.pendingConfirmation?.id !== next.pendingConfirmation?.id) return true;
  if (prev.conflictCandidates.length !== next.conflictCandidates.length) return true;
  if (prev.lastCommittedSign?.id !== next.lastCommittedSign?.id) return true;
  if (prev.lastCommittedSign?.timestamp !== next.lastCommittedSign?.timestamp) return true;
  if (prev.status === 'no_hand' && next.status === 'no_hand') return false;
  return (
    prev.stableFrames !== next.stableFrames ||
    prev.stabilityProgress !== next.stabilityProgress ||
    prev.stages.landmarkDetected !== next.stages.landmarkDetected ||
    prev.stages.movementDetected !== next.stages.movementDetected ||
    prev.stages.candidateGesture !== next.stages.candidateGesture ||
    prev.activeFusionCandidates.length !== next.activeFusionCandidates.length ||
    prev.fusionMissing.length !== next.fusionMissing.length ||
    prev.handSequence.handShape !== next.handSequence.handShape ||
    prev.handSequence.waveCycles !== next.handSequence.waveCycles ||
    prev.handSequence.faceProximity !== next.handSequence.faceProximity ||
    Math.abs((prev.activePrediction?.confidence ?? 0) - (next.activePrediction?.confidence ?? 0)) >=
      0.02
  );
}

function playSoftToneFeedback() {
  if (typeof window === 'undefined') return;
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(660, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(880, ctx.currentTime + 0.09);
    gain.gain.setValueAtTime(0.06, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.14);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.15);
    osc.onended = () => {
      void ctx.close();
    };
  } catch {
    // WebAudio blocked prior to user gesture — safely ignored
  }
}

export function useRecognitionPipeline({
  subscribeFrame,
  getLatestTelemetry,
  faceMetrics,
  headMetrics,
  mouthMetrics,
  cameraActive,
  isSimulatedInput,
  settings,
  calibration,
  customRules,
  fusionRules,
  onAddTranscriptEntry,
  onHeadCommitted,
  onChannelConfirmed,
}: UseRecognitionPipelineArgs) {
  const controllerRef = useRef<RecognitionController>(new RecognitionController());
  const mountedRef = useRef<boolean>(true);

  const [evaluation, setEvaluation] = useState<PipelineEvaluationState>(INITIAL_EVALUATION);
  const [autoCommitPaused, setAutoCommitPaused] = useState(false);
  const [sentenceTokens, setSentenceTokens] = useState<string[]>([]);
  const [manualTextOverride, setManualTextOverride] = useState<string | null>(null);
  const [recentSigns, setRecentSigns] = useState<RecognitionPrediction[]>([]);
  const [speechSnapshot, setSpeechSnapshot] = useState<SpeechSnapshot>(() =>
    speechController.getSnapshot()
  );

  useEffect(() => {
    mountedRef.current = true;
    const unsub = speechController.subscribe((snap) => {
      if (mountedRef.current) {
        setSpeechSnapshot(snap);
      }
    });
    return () => {
      mountedRef.current = false;
      unsub();
    };
  }, []);

  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const calibrationRef = useRef(calibration);
  calibrationRef.current = calibration;
  const customRulesRef = useRef(customRules);
  customRulesRef.current = customRules;
  const fusionRulesRef = useRef(fusionRules);
  fusionRulesRef.current = fusionRules;
  const cameraActiveRef = useRef(cameraActive);
  cameraActiveRef.current = cameraActive;
  const isSimulatedInputRef = useRef(isSimulatedInput);
  isSimulatedInputRef.current = isSimulatedInput;
  const autoCommitPausedRef = useRef(autoCommitPaused);
  autoCommitPausedRef.current = autoCommitPaused;
  const onHeadCommittedRef = useRef(onHeadCommitted);
  onHeadCommittedRef.current = onHeadCommitted;

  const lastFlushedEvalRef = useRef<PipelineEvaluationState>(INITIAL_EVALUATION);
  const lastEvalFlushMsRef = useRef<number>(0);

  const commitToken = useCallback(
    (
      pred: RecognitionPrediction,
      speakAutomatically: boolean,
      userConfirmed = false
    ) => {
      if (!mountedRef.current) return;
      setManualTextOverride(null);
      setSentenceTokens((prev) => {
        if (prev[prev.length - 1]?.toLowerCase() === pred.label.toLowerCase()) {
          return prev;
        }
        return [...prev, pred.label];
      });

      setRecentSigns((prev) => [pred, ...prev].slice(0, 18));

      if (pred.channel === 'face' || pred.channel === 'head' || pred.channel === 'mouth') {
        onChannelConfirmed(pred.channel, pred.spokenText);
      }

      if (settingsRef.current.soundFeedback) {
        playSoftToneFeedback();
      }

      const normalizedPredLabel = pred.label.replace(/[.!?]+$/, '').toUpperCase();
      const matchingRule = customRulesRef.current.find(
        (r) =>
          r.id === pred.id ||
          (pred.modelSource === 'multimodal_fusion' &&
            r.phrase.replace(/[.!?]+$/, '').toUpperCase() === normalizedPredLabel)
      );
      const ruleAllowsSpeech = matchingRule ? matchingRule.speakEnabled : true;

      let speechStarted = false;
      if (speakAutomatically && settingsRef.current.autoSpeakOnCommit && ruleAllowsSpeech) {
        speechStarted = speechController.speak(pred.spokenText, {
          phraseId: `${pred.id}_${pred.timestamp}`,
          voiceURI: settingsRef.current.selectedVoiceURI,
          language: settingsRef.current.speechLanguage,
          rate: settingsRef.current.speechRate,
          pitch: settingsRef.current.speechPitch,
          volume: settingsRef.current.speechVolume,
          isAutomatic: true,
          interrupt: false,
        });
      }

      if (userConfirmed) {
        onAddTranscriptEntry({
          speaker: 'signer',
          rawGloss: pred.label,
          text: pred.spokenText,
          spoken: speechStarted,
          speechStatus: speechController.getSnapshot().state,
          channel: pred.channel,
          confidence: pred.confidence,
          userConfirmed: true,
          engine: pred.modelSource,
        });
      }
    },
    [onAddTranscriptEntry, onChannelConfirmed]
  );

  const commitTokenRef = useRef(commitToken);
  commitTokenRef.current = commitToken;

  const evaluateFrame = useCallback((snapshot: LiveTelemetrySnapshot, forceFlush = false) => {
    if (!mountedRef.current) return;
    const nowMs = snapshot.timestampMs > 0 ? snapshot.timestampMs : performance.now();
    const s = settingsRef.current;

    const { evaluation: nextEval, newlyCommitted, headMovementCommitted } =
      controllerRef.current.processFrame(
        {
          hands: snapshot.trackedHands,
          face: snapshot.faceMetrics,
          head: snapshot.headMetrics,
          mouth: snapshot.mouthMetrics,
          upperBody: snapshot.upperBodyMetrics,
        },
        nowMs,
        {
          engineMode: s.engineMode,
          confidenceThreshold: s.confidenceThreshold,
          stabilityFramesRequired: s.stabilityFramesRequired,
          dwellMs: s.dwellMs,
          cooldownMs: s.cooldownMs,
          waveCyclesRequired: s.waveCyclesRequired,
          mirroredSelfie: s.mirrored && s.preferredFacingMode === 'user',
          calibration: calibrationRef.current,
          autoCommitPaused: autoCommitPausedRef.current,
          manualConfirmationMode: s.manualConfirmationMode,
          isSimulatedInput: isSimulatedInputRef.current,
          channels: s.channels,
          customRules: customRulesRef.current,
          fusionRules: fusionRulesRef.current,
        }
      );

    if (newlyCommitted) {
      if (headMovementCommitted) {
        onHeadCommittedRef.current();
      }
      commitTokenRef.current(
        newlyCommitted,
        cameraActiveRef.current && !isSimulatedInputRef.current,
        false
      );
    }

    const prev = lastFlushedEvalRef.current;
    const stateTransition =
      forceFlush ||
      newlyCommitted !== null ||
      prev.status !== nextEval.status ||
      prev.activePrediction?.id !== nextEval.activePrediction?.id ||
      prev.pendingConfirmation?.id !== nextEval.pendingConfirmation?.id ||
      prev.conflictCandidates.length !== nextEval.conflictCandidates.length;

    const realNow = performance.now();
    if (
      stateTransition ||
      (realNow - lastEvalFlushMsRef.current >= EVAL_UI_FLUSH_INTERVAL_MS &&
        evaluationMeaningfullyChanged(prev, nextEval))
    ) {
      lastFlushedEvalRef.current = nextEval;
      lastEvalFlushMsRef.current = realNow;
      setEvaluation(nextEval);
    }
  }, []);

  // Subscribe directly to full-rate tracker frames without React state round-trips
  useEffect(() => {
    return subscribeFrame((snapshot) => {
      evaluateFrame(snapshot, false);
    });
  }, [subscribeFrame, evaluateFrame]);

  // Re-evaluate immediately only when user switches settings/rules/test-bench mode
  useEffect(() => {
    evaluateFrame(getLatestTelemetry(), true);
  }, [
    evaluateFrame,
    getLatestTelemetry,
    cameraActive,
    isSimulatedInput,
    settings.engineMode,
    settings.confidenceThreshold,
    settings.stabilityFramesRequired,
    settings.dwellMs,
    settings.cooldownMs,
    settings.waveCyclesRequired,
    settings.mirrored,
    settings.preferredFacingMode,
    settings.manualConfirmationMode,
    settings.channels,
    calibration,
    customRules,
    fusionRules,
    autoCommitPaused,
  ]);

  const smartExpressions: SmartExpressionItem[] = useMemo(
    () =>
      buildSmartFaceExpressions(
        faceMetrics,
        headMetrics,
        mouthMetrics,
        customRules,
        evaluation.activePrediction?.channel,
        evaluation.activePrediction?.label,
        evaluation.status
      ),
    [
      faceMetrics,
      headMetrics,
      mouthMetrics,
      customRules,
      evaluation.activePrediction?.channel,
      evaluation.activePrediction?.label,
      evaluation.status,
    ]
  );

  const confirmPendingCandidate = useCallback(
    (pred: RecognitionPrediction) => {
      controllerRef.current.markManualConfirmationCommitted(pred, performance.now());
      if (pred.modelSource === 'head_pose_rule') {
        onHeadCommitted();
      }
      commitToken(pred, true, true);
    },
    [commitToken, onHeadCommitted]
  );

  const resolveConflictCandidate = useCallback(
    (pred: RecognitionPrediction) => {
      controllerRef.current.markManualConfirmationCommitted(pred, performance.now());
      if (pred.modelSource === 'head_pose_rule') {
        onHeadCommitted();
      }
      commitToken(pred, true, true);
    },
    [commitToken, onHeadCommitted]
  );

  const translatedSentence = useMemo(() => {
    if (manualTextOverride !== null) return manualTextOverride;
    if (sentenceTokens.length === 0) return '';
    return settings.naturalGrammar
      ? formatNaturalEnglish(sentenceTokens, settings.autoPunctuation)
      : sentenceTokens.join(' ');
  }, [manualTextOverride, sentenceTokens, settings.naturalGrammar, settings.autoPunctuation]);

  const addCustomWord = useCallback((word: string) => {
    const clean = word.trim();
    if (!clean) return;
    setManualTextOverride(null);
    setSentenceTokens((prev) => [...prev, clean]);
  }, []);

  const undoLastToken = useCallback(() => {
    setManualTextOverride(null);
    setSentenceTokens((prev) => prev.slice(0, -1));
  }, []);

  const deleteTokenAt = useCallback((index: number) => {
    setManualTextOverride(null);
    setSentenceTokens((prev) => prev.filter((_, idx) => idx !== index));
  }, []);

  const clearSentence = useCallback(() => {
    setSentenceTokens([]);
    setManualTextOverride(null);
    controllerRef.current.reset();
    lastFlushedEvalRef.current = INITIAL_EVALUATION;
    setEvaluation(INITIAL_EVALUATION);
  }, []);

  const enableAudio = useCallback(() => {
    speechController.enableAudio({
      voiceURI: settings.selectedVoiceURI,
      language: settings.speechLanguage,
      rate: settings.speechRate,
      pitch: settings.speechPitch,
      volume: settings.speechVolume,
    });
  }, [
    settings.selectedVoiceURI,
    settings.speechLanguage,
    settings.speechRate,
    settings.speechPitch,
    settings.speechVolume,
  ]);

  const speakSentence = useCallback(
    (logToTranscript = true) => {
      const text = translatedSentence.trim();
      if (!text) return false;
      const started = speechController.speak(text, {
        phraseId: `sentence_${Date.now()}`,
        voiceURI: settings.selectedVoiceURI,
        language: settings.speechLanguage,
        rate: settings.speechRate,
        pitch: settings.speechPitch,
        volume: settings.speechVolume,
        isAutomatic: false,
        interrupt: true,
      });
      if (logToTranscript) {
        onAddTranscriptEntry({
          speaker: 'signer',
          rawGloss: sentenceTokens.join(' '),
          text,
          spoken: started,
          speechStatus: speechController.getSnapshot().state,
          channel: recentSigns[0]?.channel ?? 'hand',
          confidence: recentSigns[0]?.confidence,
          userConfirmed: true,
          engine: settings.engineMode,
        });
      }
      return started;
    },
    [
      translatedSentence,
      sentenceTokens,
      settings.selectedVoiceURI,
      settings.speechLanguage,
      settings.speechRate,
      settings.speechPitch,
      settings.speechVolume,
      settings.engineMode,
      recentSigns,
      onAddTranscriptEntry,
    ]
  );

  const repeatLastPhrase = useCallback(() => {
    return speechController.repeatLastPhrase({
      voiceURI: settings.selectedVoiceURI,
      language: settings.speechLanguage,
      rate: settings.speechRate,
      pitch: settings.speechPitch,
      volume: settings.speechVolume,
    });
  }, [
    settings.selectedVoiceURI,
    settings.speechLanguage,
    settings.speechRate,
    settings.speechPitch,
    settings.speechVolume,
  ]);

  const speakQuickPhrase = useCallback(
    (
      phraseText: string,
      source: ConversationEntry['channel'] = 'text',
      labelForGloss?: string
    ) => {
      setManualTextOverride(phraseText);
      const started = speechController.speak(phraseText, {
        phraseId: `quick_${Date.now()}`,
        voiceURI: settings.selectedVoiceURI,
        language: settings.speechLanguage,
        rate: settings.speechRate,
        pitch: settings.speechPitch,
        volume: settings.speechVolume,
        isAutomatic: false,
        interrupt: true,
      });
      onAddTranscriptEntry({
        speaker: 'signer',
        rawGloss: labelForGloss,
        text: phraseText,
        spoken: started,
        speechStatus: speechController.getSnapshot().state,
        channel: source,
        userConfirmed: true,
        engine: source,
      });
    },
    [
      settings.selectedVoiceURI,
      settings.speechLanguage,
      settings.speechRate,
      settings.speechPitch,
      settings.speechVolume,
      onAddTranscriptEntry,
    ]
  );

  const saveSentenceToTranscript = useCallback(() => {
    const text = translatedSentence.trim();
    if (!text) return;
    onAddTranscriptEntry({
      speaker: 'signer',
      rawGloss: sentenceTokens.join(' '),
      text,
      spoken: false,
      speechStatus: speechController.getSnapshot().state,
      channel: recentSigns[0]?.channel ?? 'text',
      confidence: recentSigns[0]?.confidence,
      userConfirmed: true,
      engine: settings.engineMode,
    });
  }, [translatedSentence, sentenceTokens, settings.engineMode, recentSigns, onAddTranscriptEntry]);

  const pauseSpeech = useCallback(() => speechController.pause(), []);
  const resumeSpeech = useCallback(() => speechController.resume(), []);
  const stopSpeech = useCallback(() => speechController.stop(), []);

  return useMemo(
    () => ({
      evaluation,
      smartExpressions,
      autoCommitPaused,
      setAutoCommitPaused,
      sentenceTokens,
      translatedSentence,
      setManualTextOverride,
      recentSigns,
      speechSnapshot,
      commitToken,
      confirmPendingCandidate,
      resolveConflictCandidate,
      addCustomWord,
      undoLastToken,
      deleteTokenAt,
      clearSentence,
      enableAudio,
      speakSentence,
      repeatLastPhrase,
      speakQuickPhrase,
      saveSentenceToTranscript,
      pauseSpeech,
      resumeSpeech,
      stopSpeech,
    }),
    [
      evaluation,
      smartExpressions,
      autoCommitPaused,
      sentenceTokens,
      translatedSentence,
      recentSigns,
      speechSnapshot,
      commitToken,
      confirmPendingCandidate,
      resolveConflictCandidate,
      addCustomWord,
      undoLastToken,
      deleteTokenAt,
      clearSentence,
      enableAudio,
      speakSentence,
      repeatLastPhrase,
      speakQuickPhrase,
      saveSentenceToTranscript,
      pauseSpeech,
      resumeSpeech,
      stopSpeech,
    ]
  );
}
