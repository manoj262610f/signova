import type { SpeechEngineState } from '../types/signova';

export interface VoiceOption {
  voiceURI: string;
  name: string;
  lang: string;
  localService: boolean;
}

export interface SpeechSnapshot {
  state: SpeechEngineState;
  audioUnlocked: boolean;
  voicesLoaded: boolean;
  voiceCount: number;
  currentText: string;
  lastSpokenText: string;
  lastSpokenPhraseId: string | null;
  lastError: string | null;
  queueLength: number;
}

export interface SpeakOptions {
  phraseId?: string;
  voiceURI?: string;
  language?: string;
  rate?: number;
  pitch?: number;
  volume?: number;
  isAutomatic?: boolean;
  interrupt?: boolean;
}

type SpeechListener = (snapshot: SpeechSnapshot) => void;

class SpeechController {
  private audioUnlocked = false;
  private voicesLoaded = false;
  private voiceCount = 0;
  private state: SpeechEngineState = 'audio_not_enabled';
  private currentText = '';
  private lastSpokenText = '';
  private lastSpokenPhraseId: string | null = null;
  private lastSpokenAt = 0;
  private lastError: string | null = null;
  private queue: Array<{
    phraseId: string;
    text: string;
    voiceURI?: string;
    language?: string;
    rate: number;
    pitch: number;
    volume: number;
  }> = [];
  private listeners = new Set<SpeechListener>();
  private speakTimer: number | null = null;
  private keepAliveTimer: number | null = null;

  constructor() {
    if (!this.isSupported()) {
      this.state = 'voice_unavailable';
    }
  }

  public isSupported(): boolean {
    return typeof window !== 'undefined' && 'speechSynthesis' in window;
  }

  public getSnapshot(): SpeechSnapshot {
    return {
      state: this.state,
      audioUnlocked: this.audioUnlocked,
      voicesLoaded: this.voicesLoaded,
      voiceCount: this.voiceCount,
      currentText: this.currentText,
      lastSpokenText: this.lastSpokenText,
      lastSpokenPhraseId: this.lastSpokenPhraseId,
      lastError: this.lastError,
      queueLength: this.queue.length,
    };
  }

  public subscribe(listener: SpeechListener): () => void {
    this.listeners.add(listener);
    listener(this.getSnapshot());
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit() {
    const snap = this.getSnapshot();
    this.listeners.forEach((fn) => fn(snap));
  }

  public async loadAvailableVoices(): Promise<VoiceOption[]> {
    if (!this.isSupported()) {
      this.state = 'voice_unavailable';
      this.emit();
      return [];
    }

    if (!this.audioUnlocked && this.state === 'audio_not_enabled') {
      // Keep audio_not_enabled until user unlocks; track voiceCount silently
    } else if (!this.voicesLoaded) {
      this.state = 'voice_loading';
      this.emit();
    }

    const mapAndSort = (voices: SpeechSynthesisVoice[]): VoiceOption[] => {
      this.voicesLoaded = true;
      this.voiceCount = voices.length;
      if (this.audioUnlocked && this.state === 'voice_loading') {
        this.state = 'ready';
      }
      this.emit();

      const mapped = voices.map((v) => ({
        voiceURI: v.voiceURI,
        name: v.name,
        lang: v.lang,
        localService: v.localService,
      }));

      return mapped.sort((a, b) => {
        const score = (lang: string) => {
          const l = lang.toLowerCase();
          if (l === 'en-in') return 0;
          if (l.startsWith('hi-in')) return 1;
          if (l.startsWith('en-')) return 2;
          return 3;
        };
        const diff = score(a.lang) - score(b.lang);
        return diff !== 0 ? diff : a.name.localeCompare(b.name);
      });
    };

    return new Promise((resolve) => {
      const initial = window.speechSynthesis.getVoices();
      if (initial.length > 0) {
        resolve(mapAndSort(initial));
        return;
      }

      let resolved = false;
      const handleVoices = () => {
        if (resolved) return;
        const list = window.speechSynthesis.getVoices();
        if (list.length > 0) {
          resolved = true;
          window.speechSynthesis.removeEventListener('voiceschanged', handleVoices);
          resolve(mapAndSort(list));
        }
      };

      window.speechSynthesis.addEventListener('voiceschanged', handleVoices);
      window.setTimeout(() => {
        if (!resolved) {
          resolved = true;
          window.speechSynthesis.removeEventListener('voiceschanged', handleVoices);
          resolve(mapAndSort(window.speechSynthesis.getVoices()));
        }
      }, 950);
    });
  }

  public enableAudio(options?: SpeakOptions): void {
    if (!this.isSupported()) {
      this.state = 'voice_unavailable';
      this.lastError = 'SpeechSynthesis API is unavailable in this browser.';
      this.emit();
      return;
    }

    this.lastError = null;
    this.audioUnlocked = true;
    this.state = 'ready';
    this.emit();

    this.speak('Audio enabled.', {
      ...options,
      phraseId: `enable_${Date.now()}`,
      rate: options?.rate ?? 1.05,
      isAutomatic: false,
      interrupt: true,
    });
  }

  public speak(text: string, options: SpeakOptions): boolean {
    const clean = text.trim();
    if (!clean) return false;

    if (!this.isSupported()) {
      this.state = 'voice_unavailable';
      this.lastError = 'Browser SpeechSynthesis API is unavailable.';
      this.emit();
      return false;
    }

    if (!options.isAutomatic) {
      this.audioUnlocked = true;
    } else if (!this.audioUnlocked) {
      this.state = 'audio_not_enabled';
      this.lastError = 'Click Enable Audio once so automatic sign speech is permitted.';
      this.emit();
      return false;
    }

    const phraseId = options.phraseId ?? clean.toLowerCase();
    const now = Date.now();
    if (
      options.isAutomatic &&
      (phraseId === this.lastSpokenPhraseId ||
        clean.toLowerCase() === this.lastSpokenText.toLowerCase()) &&
      now - this.lastSpokenAt < 1800
    ) {
      return false;
    }

    const item = {
      phraseId,
      text: clean,
      voiceURI: options.voiceURI,
      language: options.language,
      rate: Math.max(0.5, Math.min(2, options.rate ?? 1.0)),
      pitch: Math.max(0.5, Math.min(2, options.pitch ?? 1.0)),
      volume: Math.max(0, Math.min(1, options.volume ?? 1.0)),
    };

    if (options.interrupt) {
      this.queue = [item];
      this.cancelActiveUtteranceOnly();
      this.scheduleNextSpeak(45);
    } else {
      if (this.queue.length >= 3) {
        this.queue = this.queue.slice(-2);
      }
      this.queue.push(item);
      if (this.state !== 'speaking' && this.state !== 'paused') {
        this.scheduleNextSpeak(15);
      } else {
        this.emit();
      }
    }

    return true;
  }

  public repeatLastPhrase(options?: SpeakOptions): boolean {
    if (!this.lastSpokenText) return false;
    return this.speak(this.lastSpokenText, {
      ...options,
      phraseId: `repeat_${Date.now()}`,
      isAutomatic: false,
      interrupt: true,
    });
  }

  private scheduleNextSpeak(delayMs: number) {
    if (this.speakTimer !== null) {
      window.clearTimeout(this.speakTimer);
    }
    this.speakTimer = window.setTimeout(() => {
      this.speakTimer = null;
      this.drainQueue();
    }, delayMs);
  }

  private drainQueue() {
    if (!this.isSupported() || this.queue.length === 0) return;

    const next = this.queue.shift()!;
    const utterance = new SpeechSynthesisUtterance(next.text);
    utterance.rate = next.rate;
    utterance.pitch = next.pitch;
    utterance.volume = next.volume;
    if (next.language) {
      utterance.lang = next.language;
    }

    const voices = window.speechSynthesis.getVoices();
    if (next.voiceURI) {
      const found = voices.find((v) => v.voiceURI === next.voiceURI);
      if (found) utterance.voice = found;
    } else if (next.language) {
      const langPrefix = next.language.toLowerCase();
      const langMatch =
        voices.find((v) => v.lang.toLowerCase() === langPrefix) ||
        voices.find((v) => v.lang.toLowerCase().startsWith(langPrefix.split('-')[0]));
      if (langMatch) utterance.voice = langMatch;
    } else {
      const preferred =
        voices.find((v) => v.lang.toLowerCase() === 'en-in') ||
        voices.find((v) => v.lang.toLowerCase().startsWith('en-'));
      if (preferred) utterance.voice = preferred;
    }

    utterance.onstart = () => {
      this.currentText = next.text;
      this.lastSpokenText = next.text;
      this.lastSpokenPhraseId = next.phraseId;
      this.lastSpokenAt = Date.now();
      this.lastError = null;
      this.state = 'speaking';
      this.emit();
      this.startKeepAlive();
    };

    utterance.onpause = () => {
      this.state = 'paused';
      this.emit();
    };

    utterance.onresume = () => {
      this.state = 'speaking';
      this.emit();
    };

    utterance.onend = () => {
      this.stopKeepAlive();
      this.currentText = '';
      if (this.queue.length > 0) {
        this.scheduleNextSpeak(40);
      } else {
        this.state = this.audioUnlocked ? 'completed' : 'audio_not_enabled';
        this.emit();
      }
    };

    utterance.onerror = (ev) => {
      this.stopKeepAlive();
      this.currentText = '';
      if (ev.error === 'not-allowed') {
        this.audioUnlocked = false;
        this.state = 'audio_not_enabled';
        this.lastError = 'Browser blocked automatic audio. Click Enable Audio.';
      } else if (ev.error === 'canceled' || ev.error === 'interrupted') {
        this.state = this.audioUnlocked ? 'interrupted' : 'audio_not_enabled';
      } else {
        this.lastError = `SpeechSynthesis error: ${ev.error}`;
        this.state = 'error';
      }
      this.emit();
    };

    window.speechSynthesis.speak(utterance);
  }

  private cancelActiveUtteranceOnly() {
    this.stopKeepAlive();
    if (this.isSupported()) {
      window.speechSynthesis.cancel();
    }
  }

  public stop(): void {
    const hadPending =
      this.queue.length > 0 ||
      this.state === 'speaking' ||
      this.state === 'paused';
    this.queue = [];
    if (this.speakTimer !== null) {
      window.clearTimeout(this.speakTimer);
      this.speakTimer = null;
    }
    this.cancelActiveUtteranceOnly();
    this.currentText = '';
    this.state = this.audioUnlocked
      ? hadPending
        ? 'interrupted'
        : 'ready'
      : 'audio_not_enabled';
    this.emit();
  }

  public pause(): void {
    if (!this.isSupported()) return;
    if (window.speechSynthesis.speaking && !window.speechSynthesis.paused) {
      window.speechSynthesis.pause();
      this.state = 'paused';
      this.emit();
    }
  }

  public resume(): void {
    if (!this.isSupported()) return;
    if (window.speechSynthesis.paused) {
      window.speechSynthesis.resume();
      this.state = 'speaking';
      this.emit();
    }
  }

  private startKeepAlive() {
    this.stopKeepAlive();
    this.keepAliveTimer = window.setInterval(() => {
      if (this.isSupported() && window.speechSynthesis.speaking && !window.speechSynthesis.paused) {
        window.speechSynthesis.resume();
      }
    }, 8000);
  }

  private stopKeepAlive() {
    if (this.keepAliveTimer !== null) {
      window.clearInterval(this.keepAliveTimer);
      this.keepAliveTimer = null;
    }
  }
}

export const speechController = new SpeechController();

export function isSpeechSynthesisSupported(): boolean {
  return speechController.isSupported();
}

export function loadAvailableVoices(): Promise<VoiceOption[]> {
  return speechController.loadAvailableVoices();
}

export function speakText(text: string, options: SpeakOptions): boolean {
  return speechController.speak(text, options);
}

export function stopSpeaking(): void {
  speechController.stop();
}

// ---------- Optional Browser SpeechRecognition for Listener Reply ----------

export interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: ((ev: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

export function isSpeechRecognitionSupported(): boolean {
  if (typeof window === 'undefined') return false;
  const w = window as unknown as Record<string, unknown>;
  return Boolean(w.SpeechRecognition || w.webkitSpeechRecognition);
}

export function createPartnerSpeechRecognition(language = 'en-IN'): SpeechRecognitionLike | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as Record<string, new () => SpeechRecognitionLike>;
  const Ctor = w.SpeechRecognition || w.webkitSpeechRecognition;
  if (!Ctor) return null;
  const rec = new Ctor();
  rec.lang = language;
  rec.continuous = false;
  rec.interimResults = true;
  return rec;
}
