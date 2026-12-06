import { useCallback, useEffect, useMemo, useState } from 'react';
import { CalibrationWizard } from './components/CalibrationWizard';
import { CommunicationMode } from './components/CommunicationMode';
import { CustomGestureBuilder } from './components/CustomGestureBuilder';
import { DiagnosticsPanel } from './components/DiagnosticsPanel';
import { EmergencyPanel } from './components/EmergencyPanel';
import { GesturePracticeStudio } from './components/GesturePracticeStudio';
import { LiveInterpreter } from './components/LiveInterpreter';
import { LocalProfilePanel } from './components/LocalProfilePanel';
import {
  FaceHeadLab,
  HandGestureLab,
  MouthMovementLab,
} from './components/ModalityLabs';
import { MultimodalHub } from './components/MultimodalHub';
import { SettingsPanel } from './components/SettingsPanel';
import { SidebarNav } from './components/SidebarNav';
import { SignDictionary } from './components/SignDictionary';
import { TopNav } from './components/TopNav';
import { TrainStudio } from './components/TrainStudio';
import { TranscriptHistory } from './components/TranscriptHistory';
import {
  DEFAULT_CUSTOM_RULES,
  DEFAULT_FAVORITE_PHRASES,
  DEFAULT_FUSION_RULES,
} from './data/islDictionary';
import { useHandTracker } from './hooks/useHandTracker';
import { useRecognitionPipeline } from './hooks/useRecognitionPipeline';
import { neuralClassifier } from './services/neuralClassifier';
import { loadAvailableVoices, type VoiceOption } from './services/speechService';
import {
  clearAllTrainingSamples,
  DEFAULT_CALIBRATION,
  DEFAULT_DICT_PROGRESS,
  DEFAULT_SETTINGS,
  getAllTrainingSamples,
  loadCalibration,
  loadCustomRules,
  loadDictionaryProgress,
  loadFavoritePhrases,
  loadFusionRules,
  loadLocalProfile,
  loadModelMeta,
  loadSettings,
  loadTranscript,
  saveCalibration,
  saveCustomRules,
  saveDictionaryProgress,
  saveFavoritePhrases,
  saveFusionRules,
  saveLocalProfile,
  saveModelMeta,
  saveSettings,
  saveTranscript,
} from './services/storageService';
import type {
  AppSettings,
  ConversationEntry,
  CustomGestureRule,
  DictionaryProgress,
  FavoritePhrase,
  FusionRule,
  LocalUserProfile,
  NavModule,
  PersonalCalibration,
  TrainedModelMeta,
  TrainingSample,
} from './types/signova';

const CAMERA_MODULES = new Set<NavModule>([
  'interpreter',
  'practice',
  'calibration',
  'hand_lab',
  'face_head_lab',
  'mouth_lab',
  'train',
  'dictionary',
  'communication',
]);

export default function App() {
  const [localProfile, setLocalProfile] = useState<LocalUserProfile>(() => loadLocalProfile());
  const [activeModule, setActiveModule] = useState<NavModule>(
    () => loadLocalProfile().preferredMode || 'interpreter'
  );
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [settings, setSettings] = useState<AppSettings>(() => loadSettings());
  const [calibration, setCalibration] = useState<PersonalCalibration>(() => loadCalibration());
  const [voices, setVoices] = useState<VoiceOption[]>([]);
  const [samples, setSamples] = useState<TrainingSample[]>([]);
  const [modelMeta, setModelMeta] = useState<TrainedModelMeta | null>(() => loadModelMeta());
  const [transcript, setTranscript] = useState<ConversationEntry[]>(() => loadTranscript());
  const [favorites, setFavorites] = useState<FavoritePhrase[]>(() => loadFavoritePhrases());
  const [customRules, setCustomRules] = useState<CustomGestureRule[]>(() => loadCustomRules());
  const [fusionRules, setFusionRules] = useState<FusionRule[]>(() => loadFusionRules());
  const [dictProgress, setDictProgress] = useState<DictionaryProgress>(() =>
    loadDictionaryProgress()
  );

  const [trainPrefillLabel, setTrainPrefillLabel] = useState<string | null>(null);
  const [storageError, setStorageError] = useState<string | null>(null);

  const trackerOptions = useMemo(
    () => ({
      mirrored: settings.mirrored,
      preferredFacingMode: settings.preferredFacingMode,
      showSkeleton: settings.showSkeleton,
      showFaceOverlay: settings.showFaceOverlay,
      showPoseOverlay: settings.showPoseOverlay,
      showLandmarkIndices: settings.showLandmarkIndices,
      gestureSensitivity: settings.gestureSensitivity,
      channels: settings.channels,
      calibration,
    }),
    [
      settings.mirrored,
      settings.preferredFacingMode,
      settings.showSkeleton,
      settings.showFaceOverlay,
      settings.showPoseOverlay,
      settings.showLandmarkIndices,
      settings.gestureSensitivity,
      settings.channels,
      calibration,
    ]
  );

  const tracker = useHandTracker(trackerOptions);

  // Sync theme, font scale, contrast, and reduced motion attributes on root HTML
  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle('dark', settings.theme === 'dark');
    root.setAttribute('data-font-scale', settings.fontSizeScale);
    root.setAttribute('data-contrast', settings.highContrast ? 'high' : 'normal');
    root.setAttribute('data-reduced-motion', settings.reducedMotion ? 'true' : 'false');
  }, [settings.theme, settings.fontSizeScale, settings.highContrast, settings.reducedMotion]);

  const refreshSamples = useCallback(async () => {
    try {
      const loaded = await getAllTrainingSamples();
      setSamples(loaded);
      setStorageError(null);
    } catch (err) {
      setStorageError(
        err instanceof Error ? err.message : 'Unable to read IndexedDB training storage.'
      );
    }
  }, []);

  useEffect(() => {
    let mounted = true;
    (async () => {
      await refreshSamples();
      const savedMeta = loadModelMeta();
      if (savedMeta) {
        try {
          const ok = await neuralClassifier.tryLoadFromIndexedDB(savedMeta);
          if (mounted && !ok) {
            setModelMeta(null);
            saveModelMeta(null);
          }
        } catch (err) {
          if (mounted) {
            setModelMeta(null);
            saveModelMeta(null);
            setStorageError(
              err instanceof Error
                ? err.message
                : 'Failed to load custom TF.js model from IndexedDB.'
            );
          }
        }
      }
      const voiceList = await loadAvailableVoices();
      if (mounted) setVoices(voiceList);
    })();
    return () => {
      mounted = false;
    };
  }, [refreshSamples]);

  const updateSettings = useCallback((patch: Partial<AppSettings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch };
      saveSettings(next);
      return next;
    });
  }, []);

  const handleToggleCamera = useCallback(() => {
    if (tracker.cameraActive) {
      tracker.stopCamera();
    } else {
      void tracker.startCamera();
    }
  }, [tracker.cameraActive, tracker.startCamera, tracker.stopCamera]);

  // Clean up webcam tracks cleanly when user switches to non-camera views
  useEffect(() => {
    if (tracker.cameraActive && !CAMERA_MODULES.has(activeModule)) {
      tracker.stopCamera();
    }
  }, [activeModule, tracker.cameraActive, tracker.stopCamera]);

  const handleAddTranscriptEntry = useCallback(
    (entry: Omit<ConversationEntry, 'id' | 'timestamp'>) => {
      setTranscript((prev) => {
        const next: ConversationEntry[] = [
          {
            ...entry,
            id: `msg_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
            timestamp: Date.now(),
          },
          ...prev,
        ];
        saveTranscript(next);
        return next;
      });
    },
    []
  );

  const isSimulatedInput = Boolean(tracker.testBenchPresetId && !tracker.cameraActive);

  const pipeline = useRecognitionPipeline({
    subscribeFrame: tracker.subscribeFrame,
    getLatestTelemetry: tracker.getLatestTelemetry,
    faceMetrics: tracker.faceMetrics,
    headMetrics: tracker.headMetrics,
    mouthMetrics: tracker.mouthMetrics,
    cameraActive: tracker.cameraActive,
    isSimulatedInput,
    settings,
    calibration,
    customRules,
    fusionRules,
    onAddTranscriptEntry: handleAddTranscriptEntry,
    onHeadCommitted: tracker.markHeadMovementCommitted,
    onChannelConfirmed: tracker.recordChannelConfirmation,
  });

  // Transcript Actions
  const handleDeleteTranscriptEntry = useCallback((id: string) => {
    setTranscript((prev) => {
      const next = prev.filter((e) => e.id !== id);
      saveTranscript(next);
      return next;
    });
  }, []);

  const handleToggleFavoriteEntry = useCallback((id: string) => {
    setTranscript((prev) => {
      const next = prev.map((e) => (e.id === id ? { ...e, favorite: !e.favorite } : e));
      saveTranscript(next);
      return next;
    });
  }, []);

  const handleClearTranscript = useCallback(() => {
    setTranscript([]);
    saveTranscript([]);
  }, []);

  const handleReusePhrase = useCallback(
    (text: string) => {
      pipeline.setManualTextOverride(text);
      setActiveModule('interpreter');
    },
    [pipeline.setManualTextOverride]
  );

  // Favorites Phrasebook Actions
  const handleAddFavorite = useCallback((phrase: Omit<FavoritePhrase, 'id'>) => {
    setFavorites((prev) => {
      const next: FavoritePhrase[] = [
        {
          ...phrase,
          id: `fav_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        },
        ...prev,
      ];
      saveFavoritePhrases(next);
      return next;
    });
  }, []);

  const handleDeleteFavorite = useCallback((id: string) => {
    setFavorites((prev) => {
      const next = prev.filter((f) => f.id !== id);
      saveFavoritePhrases(next);
      return next;
    });
  }, []);

  // Custom Shortcut Rules CRUD
  const handleToggleCustomRule = useCallback((id: string) => {
    setCustomRules((prev) => {
      const next = prev.map((r) => (r.id === id ? { ...r, enabled: !r.enabled } : r));
      saveCustomRules(next);
      return next;
    });
  }, []);

  const handleUpdateCustomRule = useCallback(
    (id: string, patch: Partial<CustomGestureRule>) => {
      setCustomRules((prev) => {
        const next = prev.map((r) => (r.id === id ? { ...r, ...patch } : r));
        saveCustomRules(next);
        return next;
      });
    },
    []
  );

  const handleAddCustomRule = useCallback((rule: Omit<CustomGestureRule, 'id'>) => {
    setCustomRules((prev) => {
      const next = [
        { ...rule, id: `rule_${Date.now()}_${Math.random().toString(36).slice(2, 5)}` },
        ...prev,
      ];
      saveCustomRules(next);
      return next;
    });
  }, []);

  const handleDeleteCustomRule = useCallback((id: string) => {
    setCustomRules((prev) => {
      const next = prev.filter((r) => r.id !== id);
      saveCustomRules(next);
      return next;
    });
  }, []);

  const handleResetCustomRules = useCallback(() => {
    setCustomRules(DEFAULT_CUSTOM_RULES);
    saveCustomRules(DEFAULT_CUSTOM_RULES);
  }, []);

  const handleSaveCalibration = useCallback((next: PersonalCalibration) => {
    setCalibration(next);
    saveCalibration(next);
  }, []);

  // Fusion Rules CRUD
  const handleToggleFusionRule = useCallback((id: string) => {
    setFusionRules((prev) => {
      const next = prev.map((r) => (r.id === id ? { ...r, enabled: !r.enabled } : r));
      saveFusionRules(next);
      return next;
    });
  }, []);

  const handleAddFusionRule = useCallback((rule: Omit<FusionRule, 'id'>) => {
    setFusionRules((prev) => {
      const next = [
        { ...rule, id: `fusion_${Date.now()}_${Math.random().toString(36).slice(2, 5)}` },
        ...prev,
      ];
      saveFusionRules(next);
      return next;
    });
  }, []);

  const handleDeleteFusionRule = useCallback((id: string) => {
    setFusionRules((prev) => {
      const next = prev.filter((r) => r.id !== id);
      saveFusionRules(next);
      return next;
    });
  }, []);

  // Dictionary Learning Progress
  const handleToggleFavoriteSign = useCallback((signId: string) => {
    setDictProgress((prev) => {
      const exists = prev.favoriteIds.includes(signId);
      const next: DictionaryProgress = {
        ...prev,
        favoriteIds: exists
          ? prev.favoriteIds.filter((x) => x !== signId)
          : [...prev.favoriteIds, signId],
      };
      saveDictionaryProgress(next);
      return next;
    });
  }, []);

  const handleRecordDictionaryPractice = useCallback((signId: string, passedTest: boolean) => {
    setDictProgress((prev) => {
      const practicedIds = prev.practicedIds.includes(signId)
        ? prev.practicedIds
        : [...prev.practicedIds, signId];
      const passedRecognitionTestIds =
        passedTest && !prev.passedRecognitionTestIds.includes(signId)
          ? [...prev.passedRecognitionTestIds, signId]
          : prev.passedRecognitionTestIds;
      const next: DictionaryProgress = {
        ...prev,
        practicedIds,
        passedRecognitionTestIds,
        totalPracticeSessions: prev.totalPracticeSessions + 1,
        lastPracticedAt: Date.now(),
      };
      saveDictionaryProgress(next);
      return next;
    });
  }, []);

  const handleUpdateProfile = useCallback((next: LocalUserProfile) => {
    setLocalProfile(next);
    saveLocalProfile(next);
  }, []);

  const handleWipeAllLocalData = useCallback(async () => {
    await clearAllTrainingSamples();
    await neuralClassifier.clearModel();
    setSamples([]);
    setModelMeta(null);
    setTranscript([]);
    saveTranscript([]);
    setFavorites(DEFAULT_FAVORITE_PHRASES);
    saveFavoritePhrases(DEFAULT_FAVORITE_PHRASES);
    setCustomRules(DEFAULT_CUSTOM_RULES);
    saveCustomRules(DEFAULT_CUSTOM_RULES);
    setFusionRules(DEFAULT_FUSION_RULES);
    saveFusionRules(DEFAULT_FUSION_RULES);
    setDictProgress(DEFAULT_DICT_PROGRESS);
    saveDictionaryProgress(DEFAULT_DICT_PROGRESS);
    setCalibration(DEFAULT_CALIBRATION);
    saveCalibration(DEFAULT_CALIBRATION);
  }, []);

  const handleTrainSignFromDictionary = useCallback((label: string) => {
    setTrainPrefillLabel(label);
    setActiveModule('train');
  }, []);

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <TopNav
        activeModule={activeModule}
        onSelectModule={setActiveModule}
        cameraActive={tracker.cameraActive}
        onToggleCamera={handleToggleCamera}
        audioUnlocked={pipeline.speechSnapshot.audioUnlocked}
        onEnableAudio={pipeline.enableAudio}
        onOpenMobileMenu={() => setMobileMenuOpen(true)}
      />

      {storageError && (
        <div className="border-b border-rose-200 bg-rose-50 px-4 py-2 text-xs text-rose-900 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
          <div className="flex items-center justify-between gap-4">
            <span>Storage warning: {storageError}</span>
            <button
              type="button"
              onClick={() => setStorageError(null)}
              className="font-semibold underline"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      <div className="flex flex-1">
        <SidebarNav
          activeModule={activeModule}
          onSelectModule={setActiveModule}
          mobileOpen={mobileMenuOpen}
          onCloseMobile={() => setMobileMenuOpen(false)}
        />

        <main className="min-w-0 flex-1">
          {activeModule === 'interpreter' && (
            <LiveInterpreter
              attachVideoElement={tracker.attachVideoElement}
              attachCanvasElement={tracker.attachCanvasElement}
              cameraActive={tracker.cameraActive}
              cameraError={tracker.cameraError}
              trackerError={tracker.trackerError}
              devices={tracker.devices}
              selectedDeviceId={tracker.selectedDeviceId}
              onSelectDevice={tracker.setSelectedDeviceId}
              trackedHands={tracker.trackedHands}
              faceMetrics={tracker.faceMetrics}
              headMetrics={tracker.headMetrics}
              mouthMetrics={tracker.mouthMetrics}
              upperBodyMetrics={tracker.upperBodyMetrics}
              diagnostics={tracker.diagnostics}
              smartExpressions={pipeline.smartExpressions}
              testBenchPresetId={tracker.testBenchPresetId}
              onStartCamera={tracker.startCamera}
              onActivateTestBench={tracker.activateTestBenchPose}
              settings={settings}
              onUpdateSettings={updateSettings}
              voices={voices}
              modelMeta={modelMeta}
              favorites={favorites}
              recentEntries={transcript}
              onAddTranscriptEntry={handleAddTranscriptEntry}
              onNavigate={setActiveModule}
              evaluation={pipeline.evaluation}
              autoCommitPaused={pipeline.autoCommitPaused}
              onToggleAutoCommitPaused={() => pipeline.setAutoCommitPaused((p) => !p)}
              sentenceTokens={pipeline.sentenceTokens}
              translatedSentence={pipeline.translatedSentence}
              onSetManualText={pipeline.setManualTextOverride}
              recentSigns={pipeline.recentSigns}
              speechSnapshot={pipeline.speechSnapshot}
              onCommitSignNow={(pred) => pipeline.commitToken(pred, false, true)}
              onConfirmPending={pipeline.confirmPendingCandidate}
              onResolveConflict={pipeline.resolveConflictCandidate}
              onAddCustomWord={pipeline.addCustomWord}
              onUndoToken={pipeline.undoLastToken}
              onDeleteTokenAt={pipeline.deleteTokenAt}
              onClearSentence={pipeline.clearSentence}
              onEnableAudio={pipeline.enableAudio}
              onSpeakSentence={() => pipeline.speakSentence(true)}
              onRepeatLastPhrase={pipeline.repeatLastPhrase}
              onPauseSpeech={pipeline.pauseSpeech}
              onResumeSpeech={pipeline.resumeSpeech}
              onStopSpeech={pipeline.stopSpeech}
              onSpeakQuickPhrase={pipeline.speakQuickPhrase}
              onSaveSentenceOnly={pipeline.saveSentenceToTranscript}
            />
          )}

          {activeModule === 'practice' && (
            <GesturePracticeStudio
              attachVideoElement={tracker.attachVideoElement}
              attachCanvasElement={tracker.attachCanvasElement}
              cameraActive={tracker.cameraActive}
              onStartCamera={tracker.startCamera}
              trackedHands={tracker.trackedHands}
              faceMetrics={tracker.faceMetrics}
              headMetrics={tracker.headMetrics}
              mouthMetrics={tracker.mouthMetrics}
              upperBodyMetrics={tracker.upperBodyMetrics}
              diagnostics={tracker.diagnostics}
              evaluation={pipeline.evaluation}
              settings={settings}
              onRefreshSamples={refreshSamples}
            />
          )}

          {activeModule === 'calibration' && (
            <CalibrationWizard
              attachVideoElement={tracker.attachVideoElement}
              attachCanvasElement={tracker.attachCanvasElement}
              cameraActive={tracker.cameraActive}
              onStartCamera={tracker.startCamera}
              lastRawHandedness={tracker.lastRawHandedness}
              trackedHands={tracker.trackedHands}
              faceMetrics={tracker.faceMetrics}
              headMetrics={tracker.headMetrics}
              diagnostics={tracker.diagnostics}
              evaluation={pipeline.evaluation}
              calibration={calibration}
              onSaveCalibration={handleSaveCalibration}
              settings={settings}
              onUpdateSettings={updateSettings}
            />
          )}

          {activeModule === 'multimodal' && (
            <MultimodalHub
              trackedHands={tracker.trackedHands}
              faceMetrics={tracker.faceMetrics}
              headMetrics={tracker.headMetrics}
              mouthMetrics={tracker.mouthMetrics}
              upperBodyMetrics={tracker.upperBodyMetrics}
              evaluation={pipeline.evaluation}
              settings={settings}
              onUpdateSettings={updateSettings}
              fusionRules={fusionRules}
              onToggleFusionRule={handleToggleFusionRule}
              onAddFusionRule={handleAddFusionRule}
              onDeleteFusionRule={handleDeleteFusionRule}
              onResolveConflict={pipeline.resolveConflictCandidate}
            />
          )}

          {activeModule === 'hand_lab' && (
            <HandGestureLab
              attachVideoElement={tracker.attachVideoElement}
              attachCanvasElement={tracker.attachCanvasElement}
              cameraActive={tracker.cameraActive}
              mirrored={settings.mirrored}
              onStartCamera={() => tracker.startCamera()}
              trackedHands={tracker.trackedHands}
              diagnostics={tracker.diagnostics}
              evaluation={pipeline.evaluation}
              testBenchPresetId={tracker.testBenchPresetId}
              onActivateTestBench={tracker.activateTestBenchPose}
            />
          )}

          {activeModule === 'face_head_lab' && (
            <FaceHeadLab
              attachVideoElement={tracker.attachVideoElement}
              attachCanvasElement={tracker.attachCanvasElement}
              cameraActive={tracker.cameraActive}
              mirrored={settings.mirrored}
              onStartCamera={() => tracker.startCamera()}
              faceMetrics={tracker.faceMetrics}
              headMetrics={tracker.headMetrics}
              customRules={customRules}
              onToggleRule={handleToggleCustomRule}
            />
          )}

          {activeModule === 'mouth_lab' && (
            <MouthMovementLab
              attachVideoElement={tracker.attachVideoElement}
              attachCanvasElement={tracker.attachCanvasElement}
              cameraActive={tracker.cameraActive}
              mirrored={settings.mirrored}
              onStartCamera={() => tracker.startCamera()}
              mouthMetrics={tracker.mouthMetrics}
              customRules={customRules}
              onToggleRule={handleToggleCustomRule}
            />
          )}

          {activeModule === 'train' && (
            <TrainStudio
              attachVideoElement={tracker.attachVideoElement}
              attachCanvasElement={tracker.attachCanvasElement}
              diagnostics={tracker.diagnostics}
              cameraActive={tracker.cameraActive}
              cameraError={tracker.cameraError}
              trackedHands={tracker.trackedHands}
              faceMetrics={tracker.faceMetrics}
              headMetrics={tracker.headMetrics}
              mouthMetrics={tracker.mouthMetrics}
              upperBodyMetrics={tracker.upperBodyMetrics}
              getLatestTelemetry={tracker.getLatestTelemetry}
              mirrored={settings.mirrored}
              testBenchPresetId={tracker.testBenchPresetId}
              onStartCamera={() => tracker.startCamera()}
              onActivateTestBench={tracker.activateTestBenchPose}
              samples={samples}
              onRefreshSamples={refreshSamples}
              modelMeta={modelMeta}
              onModelUpdated={setModelMeta}
              prefillSignLabel={trainPrefillLabel}
              onClearPrefill={() => setTrainPrefillLabel(null)}
            />
          )}

          {activeModule === 'custom_builder' && (
            <CustomGestureBuilder
              rules={customRules}
              onToggleRule={handleToggleCustomRule}
              onUpdateRule={handleUpdateCustomRule}
              onAddRule={handleAddCustomRule}
              onDeleteRule={handleDeleteCustomRule}
              onResetDefaults={handleResetCustomRules}
              evaluation={pipeline.evaluation}
            />
          )}

          {activeModule === 'dictionary' && (
            <SignDictionary
              trackedHands={tracker.trackedHands}
              cameraActive={tracker.cameraActive}
              attachVideoElement={tracker.attachVideoElement}
              attachCanvasElement={tracker.attachCanvasElement}
              onStartCamera={() => tracker.startCamera()}
              onTrainSign={handleTrainSignFromDictionary}
              settings={settings}
              progress={dictProgress}
              onToggleFavoriteSign={handleToggleFavoriteSign}
              onRecordPractice={handleRecordDictionaryPractice}
            />
          )}

          {activeModule === 'communication' && (
            <CommunicationMode
              attachVideoElement={tracker.attachVideoElement}
              attachCanvasElement={tracker.attachCanvasElement}
              cameraActive={tracker.cameraActive}
              cameraError={tracker.cameraError}
              onStartCamera={() => tracker.startCamera()}
              onStopCamera={tracker.stopCamera}
              diagnostics={tracker.diagnostics}
              evaluation={pipeline.evaluation}
              sentenceTokens={pipeline.sentenceTokens}
              translatedSentence={pipeline.translatedSentence}
              onSetManualText={pipeline.setManualTextOverride}
              onUndo={pipeline.undoLastToken}
              onClear={pipeline.clearSentence}
              speechSnapshot={pipeline.speechSnapshot}
              onEnableAudio={pipeline.enableAudio}
              onSpeakSentence={() => pipeline.speakSentence(true)}
              onRepeatLast={pipeline.repeatLastPhrase}
              onStopSpeech={pipeline.stopSpeech}
              onSpeakQuickPhrase={pipeline.speakQuickPhrase}
              favorites={favorites}
              recentEntries={transcript}
              onAddPartnerReply={(text, viaStt) =>
                handleAddTranscriptEntry({
                  speaker: 'partner',
                  text,
                  spoken: false,
                  channel: viaStt ? 'speech_to_text' : 'text',
                })
              }
              settings={settings}
            />
          )}

          {activeModule === 'emergency' && (
            <EmergencyPanel
              favorites={favorites}
              speechSnapshot={pipeline.speechSnapshot}
              onTriggerEmergency={(text, label) =>
                pipeline.speakQuickPhrase(text, 'emergency', label)
              }
              onStopSpeech={pipeline.stopSpeech}
              recentEntries={transcript}
            />
          )}

          {activeModule === 'transcript' && (
            <TranscriptHistory
              entries={transcript}
              onDeleteEntry={handleDeleteTranscriptEntry}
              onClearEntries={handleClearTranscript}
              onToggleFavoriteEntry={handleToggleFavoriteEntry}
              onReusePhrase={handleReusePhrase}
              favorites={favorites}
              onAddFavorite={handleAddFavorite}
              onDeleteFavorite={handleDeleteFavorite}
              settings={settings}
            />
          )}

          {activeModule === 'profile' && (
            <LocalProfilePanel
              profile={localProfile}
              onUpdateProfile={handleUpdateProfile}
              settings={settings}
              onUpdateSettings={updateSettings}
              voices={voices}
              customRuleCount={customRules.filter((r) => r.enabled).length}
              transcriptCount={transcript.length}
              dictionaryProgress={dictProgress}
            />
          )}

          {activeModule === 'settings' && (
            <SettingsPanel
              settings={settings}
              onUpdateSettings={updateSettings}
              onResetDefaults={() => {
                setSettings(DEFAULT_SETTINGS);
                saveSettings(DEFAULT_SETTINGS);
              }}
              voices={voices}
              sampleCount={samples.length}
              modelMeta={modelMeta}
              transcriptCount={transcript.length}
              onWipeAllLocalData={handleWipeAllLocalData}
              onNavigate={setActiveModule}
            />
          )}

          {activeModule === 'diagnostics' && (
            <DiagnosticsPanel
              diagnostics={tracker.diagnostics}
              evaluation={pipeline.evaluation}
              speechSnapshot={pipeline.speechSnapshot}
              modelMeta={modelMeta}
              settings={settings}
              customRules={customRules}
              fusionRules={fusionRules}
              onInitLandmarker={tracker.initLandmarker}
            />
          )}
        </main>
      </div>

      <footer className="border-t border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-950">
        <div className="flex flex-col gap-2 px-4 py-3.5 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between sm:px-6 dark:text-slate-400">
          <div>
            Signova AI · Your Hands Speak. AI Gives Them a Voice. · 100% Browser-Local Multimodal Prototype
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={() => setActiveModule('emergency')}
              className="text-rose-600 font-medium hover:underline dark:text-rose-400"
            >
              Emergency Panel
            </button>
            <button
              type="button"
              onClick={() => setActiveModule('custom_builder')}
              className="hover:text-slate-900 dark:hover:text-slate-200"
            >
              Custom Builder
            </button>
            <button
              type="button"
              onClick={() => setActiveModule('diagnostics')}
              className="hover:text-slate-900 dark:hover:text-slate-200"
            >
              System Diagnostics
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
