import {
  DEFAULT_CUSTOM_RULES,
  DEFAULT_FAVORITE_PHRASES,
  DEFAULT_FUSION_RULES,
} from '../data/islDictionary';
import type {
  AppSettings,
  ConversationEntry,
  CustomGestureRule,
  DictionaryProgress,
  FavoritePhrase,
  FusionRule,
  LocalUserProfile,
  PersonalCalibration,
  TrainedModelMeta,
  TrainingSample,
} from '../types/signova';

const DB_NAME = 'signova-isl-db';
const DB_VERSION = 3;
const STORE_SAMPLES = 'training_samples';

const KEY_SETTINGS = 'signova_settings_v3';
const KEY_MODEL_META = 'signova_model_meta_v3';
const KEY_TRANSCRIPT = 'signova_transcript_v2';
const KEY_FAVORITES = 'signova_favorites_v3';
const KEY_CUSTOM_RULES = 'signova_custom_rules_v2';
const KEY_FUSION_RULES = 'signova_fusion_rules_v2';
const KEY_DICT_PROGRESS = 'signova_dict_progress_v1';
const KEY_LOCAL_PROFILE = 'signova_local_profile_v1';
const KEY_CALIBRATION = 'signova_calibration_v1';

export const DEFAULT_CALIBRATION: PersonalCalibration = {
  cameraCalibrated: false,
  swapHandedness: true, // Default selfie user-facing camera convention; verified in calibration wizard
  preferredFacingMode: 'user',
  faceCalibrated: false,
  calibratedAt: null,
  baselineEyeAspectRatio: 0.28,
  baselineBrowEyeDist: 0.21,
  baselineMouthAperture: 0.05,
  baselineMouthWidth: 0.56,
  baselineSmileRatio: 0.08,
  baselinePitchDeg: 0,
  baselineYawDeg: 0,
  baselineRollDeg: 0,
  handMouthReachThreshold: 0.36,
  shushMouthDistanceThreshold: 0.24,
  blinkMinCloseMs: 210,
  blinkMaxCloseMs: 850,
};

export const DEFAULT_SETTINGS: AppSettings = {
  theme: 'light',
  highContrast: false,
  reducedMotion: false,
  fontSizeScale: 'normal',
  soundFeedback: false,
  manualConfirmationMode: false,
  mirrored: true,
  preferredFacingMode: 'user',
  showSkeleton: true,
  showFaceOverlay: true,
  showPoseOverlay: true,
  showLandmarkIndices: false,
  stabilityFramesRequired: 7,
  dwellMs: 550,
  cooldownMs: 1200,
  gestureSensitivity: 1.0,
  waveCyclesRequired: 2,
  confidenceThreshold: 0.72,
  autoSpeakOnCommit: true,
  naturalGrammar: true,
  autoPunctuation: true,
  speechRate: 1.0,
  speechPitch: 1.0,
  speechVolume: 1.0,
  speechLanguage: 'en-IN',
  selectedVoiceURI: '',
  largeCaptionMode: false,
  engineMode: 'hybrid',
  channels: {
    hand: true,
    twoHand: true,
    face: true,
    head: true,
    mouth: true,
    pose: true,
    fusion: true,
  },
};

export const DEFAULT_LOCAL_PROFILE: LocalUserProfile = {
  displayName: 'Local Signer',
  preferredMode: 'interpreter',
  preferredLanguage: 'en-IN',
  preferredVoiceURI: '',
  isSignedInLocal: true,
  updatedAt: Date.now(),
};

export const DEFAULT_DICT_PROGRESS: DictionaryProgress = {
  practicedIds: [],
  favoriteIds: [],
  passedRecognitionTestIds: [],
  totalPracticeSessions: 0,
  lastPracticedAt: null,
};

let dbPromise: Promise<IDBDatabase> | null = null;

function openDB(): Promise<IDBDatabase> {
  if (dbPromise) return dbPromise;

  dbPromise = new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      dbPromise = null;
      reject(new Error('IndexedDB is unavailable in this browser context.'));
      return;
    }

    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_SAMPLES)) {
        const store = db.createObjectStore(STORE_SAMPLES, { keyPath: 'id' });
        store.createIndex('label', 'label', { unique: false });
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => {
        db.close();
        dbPromise = null;
      };
      resolve(db);
    };
    req.onerror = () => {
      dbPromise = null;
      reject(req.error ?? new Error('Failed to open IndexedDB.'));
    };
  });

  return dbPromise;
}

export async function checkIndexedDbHealth(): Promise<{ ok: boolean; detail: string }> {
  try {
    const db = await openDB();
    const tx = db.transaction(STORE_SAMPLES, 'readonly');
    const req = tx.objectStore(STORE_SAMPLES).count();
    const count = await new Promise<number>((resolve, reject) => {
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error('IndexedDB count failed'));
    });
    return { ok: true, detail: `Connected (${DB_NAME} v${DB_VERSION}, ${count} stored samples)` };
  } catch (err) {
    return {
      ok: false,
      detail: err instanceof Error ? err.message : 'IndexedDB unavailable',
    };
  }
}

export async function getAllTrainingSamples(): Promise<TrainingSample[]> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_SAMPLES, 'readonly');
    const store = tx.objectStore(STORE_SAMPLES);
    const req = store.getAll();
    req.onsuccess = () => resolve((req.result as TrainingSample[]) || []);
    req.onerror = () => reject(req.error ?? new Error('Failed to read training samples.'));
  });
}

export async function saveTrainingSample(sample: TrainingSample): Promise<void> {
  const db = await openDB();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_SAMPLES, 'readwrite');
    const store = tx.objectStore(STORE_SAMPLES);
    store.put(sample);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save training sample.'));
  });
}

export async function saveTrainingSamplesBatch(samples: TrainingSample[]): Promise<void> {
  if (samples.length === 0) return;
  const db = await openDB();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_SAMPLES, 'readwrite');
    const store = tx.objectStore(STORE_SAMPLES);
    for (const s of samples) {
      store.put(s);
    }
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to batch save training samples.'));
  });
}

export async function deleteSamplesByLabel(label: string): Promise<void> {
  const all = await getAllTrainingSamples();
  const toDelete = all.filter((s) => s.label === label);
  if (toDelete.length === 0) return;
  const db = await openDB();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_SAMPLES, 'readwrite');
    const store = tx.objectStore(STORE_SAMPLES);
    for (const item of toDelete) {
      store.delete(item.id);
    }
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to delete samples for label.'));
  });
}

export async function deleteSingleSample(id: string): Promise<void> {
  const db = await openDB();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_SAMPLES, 'readwrite');
    tx.objectStore(STORE_SAMPLES).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to delete sample.'));
  });
}

export async function clearAllTrainingSamples(): Promise<void> {
  const db = await openDB();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_SAMPLES, 'readwrite');
    tx.objectStore(STORE_SAMPLES).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to clear training samples.'));
  });
}

// ---------- localStorage Helpers ----------

function getStorage(): Storage | null {
  return typeof localStorage !== 'undefined' ? localStorage : null;
}

export function loadSettings(): AppSettings {
  const store = getStorage();
  if (!store) return DEFAULT_SETTINGS;
  try {
    const raw = store.getItem(KEY_SETTINGS);
    if (!raw) return DEFAULT_SETTINGS;
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    return {
      ...DEFAULT_SETTINGS,
      ...parsed,
      channels: {
        ...DEFAULT_SETTINGS.channels,
        ...(parsed.channels ?? {}),
      },
    };
  } catch (err) {
    console.warn('Failed to load settings from localStorage:', err);
    return DEFAULT_SETTINGS;
  }
}

export function saveSettings(settings: AppSettings): void {
  getStorage()?.setItem(KEY_SETTINGS, JSON.stringify(settings));
}

export function loadModelMeta(): TrainedModelMeta | null {
  const store = getStorage();
  if (!store) return null;
  try {
    const raw = store.getItem(KEY_MODEL_META);
    if (!raw) return null;
    return JSON.parse(raw) as TrainedModelMeta;
  } catch (err) {
    console.warn('Failed to parse model metadata:', err);
    return null;
  }
}

export function saveModelMeta(meta: TrainedModelMeta | null): void {
  const store = getStorage();
  if (!store) return;
  if (!meta) {
    store.removeItem(KEY_MODEL_META);
  } else {
    store.setItem(KEY_MODEL_META, JSON.stringify(meta));
  }
}

export function loadTranscript(): ConversationEntry[] {
  const store = getStorage();
  if (!store) return [];
  try {
    const raw = store.getItem(KEY_TRANSCRIPT);
    if (!raw) return [];
    return JSON.parse(raw) as ConversationEntry[];
  } catch (err) {
    console.warn('Failed to parse transcript:', err);
    return [];
  }
}

export function saveTranscript(entries: ConversationEntry[]): void {
  getStorage()?.setItem(KEY_TRANSCRIPT, JSON.stringify(entries.slice(0, 400)));
}

export function loadFavoritePhrases(): FavoritePhrase[] {
  const store = getStorage();
  if (!store) return DEFAULT_FAVORITE_PHRASES;
  try {
    const raw = store.getItem(KEY_FAVORITES);
    if (!raw) return DEFAULT_FAVORITE_PHRASES;
    const parsed = JSON.parse(raw) as FavoritePhrase[];
    return parsed.length > 0 ? parsed : DEFAULT_FAVORITE_PHRASES;
  } catch (err) {
    console.warn('Failed to parse favorite phrases:', err);
    return DEFAULT_FAVORITE_PHRASES;
  }
}

export function saveFavoritePhrases(phrases: FavoritePhrase[]): void {
  getStorage()?.setItem(KEY_FAVORITES, JSON.stringify(phrases));
}

export function loadCustomRules(): CustomGestureRule[] {
  const store = getStorage();
  if (!store) return DEFAULT_CUSTOM_RULES;
  try {
    const raw = store.getItem(KEY_CUSTOM_RULES);
    if (!raw) return DEFAULT_CUSTOM_RULES;
    const parsed = JSON.parse(raw) as CustomGestureRule[];
    return parsed.length > 0 ? parsed : DEFAULT_CUSTOM_RULES;
  } catch (err) {
    console.warn('Failed to parse custom gesture rules:', err);
    return DEFAULT_CUSTOM_RULES;
  }
}

export function saveCustomRules(rules: CustomGestureRule[]): void {
  getStorage()?.setItem(KEY_CUSTOM_RULES, JSON.stringify(rules));
}

export function loadFusionRules(): FusionRule[] {
  const store = getStorage();
  if (!store) return DEFAULT_FUSION_RULES;
  try {
    const raw = store.getItem(KEY_FUSION_RULES);
    if (!raw) return DEFAULT_FUSION_RULES;
    const parsed = JSON.parse(raw) as FusionRule[];
    return parsed.length > 0 ? parsed : DEFAULT_FUSION_RULES;
  } catch (err) {
    console.warn('Failed to parse fusion rules:', err);
    return DEFAULT_FUSION_RULES;
  }
}

export function saveFusionRules(rules: FusionRule[]): void {
  getStorage()?.setItem(KEY_FUSION_RULES, JSON.stringify(rules));
}

export function loadDictionaryProgress(): DictionaryProgress {
  const store = getStorage();
  if (!store) return DEFAULT_DICT_PROGRESS;
  try {
    const raw = store.getItem(KEY_DICT_PROGRESS);
    if (!raw) return DEFAULT_DICT_PROGRESS;
    return { ...DEFAULT_DICT_PROGRESS, ...JSON.parse(raw) };
  } catch (err) {
    console.warn('Failed to parse dictionary progress:', err);
    return DEFAULT_DICT_PROGRESS;
  }
}

export function saveDictionaryProgress(progress: DictionaryProgress): void {
  getStorage()?.setItem(KEY_DICT_PROGRESS, JSON.stringify(progress));
}

export function loadLocalProfile(): LocalUserProfile {
  const store = getStorage();
  if (!store) return DEFAULT_LOCAL_PROFILE;
  try {
    const raw = store.getItem(KEY_LOCAL_PROFILE);
    if (!raw) return DEFAULT_LOCAL_PROFILE;
    return { ...DEFAULT_LOCAL_PROFILE, ...JSON.parse(raw) };
  } catch (err) {
    console.warn('Failed to parse local profile:', err);
    return DEFAULT_LOCAL_PROFILE;
  }
}

export function saveLocalProfile(profile: LocalUserProfile): void {
  getStorage()?.setItem(KEY_LOCAL_PROFILE, JSON.stringify(profile));
}

export function loadCalibration(): PersonalCalibration {
  const store = getStorage();
  if (!store) return DEFAULT_CALIBRATION;
  try {
    const raw = store.getItem(KEY_CALIBRATION);
    if (!raw) return DEFAULT_CALIBRATION;
    return { ...DEFAULT_CALIBRATION, ...JSON.parse(raw) };
  } catch (err) {
    console.warn('Failed to parse calibration:', err);
    return DEFAULT_CALIBRATION;
  }
}

export function saveCalibration(cal: PersonalCalibration): void {
  getStorage()?.setItem(KEY_CALIBRATION, JSON.stringify(cal));
}
