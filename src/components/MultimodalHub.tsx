import { useState } from 'react';
import { Check, Layers, Plus, Trash2 } from 'lucide-react';
import type {
  AppSettings,
  ChannelSwitches,
  FaceMetrics,
  FusionRule,
  HeadPoseMetrics,
  InputChannel,
  MouthMetrics,
  PipelineEvaluationState,
  RecognitionPrediction,
  TrackedHand,
  UpperBodyMetrics,
} from '../types/signova';

interface MultimodalHubProps {
  trackedHands: TrackedHand[];
  faceMetrics: FaceMetrics;
  headMetrics: HeadPoseMetrics;
  mouthMetrics: MouthMetrics;
  upperBodyMetrics: UpperBodyMetrics;
  evaluation: PipelineEvaluationState;
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
  fusionRules: FusionRule[];
  onToggleFusionRule: (id: string) => void;
  onAddFusionRule: (rule: Omit<FusionRule, 'id'>) => void;
  onDeleteFusionRule: (id: string) => void;
  onResolveConflict: (pred: RecognitionPrediction) => void;
}

export function MultimodalHub({
  trackedHands,
  faceMetrics,
  headMetrics,
  mouthMetrics,
  upperBodyMetrics,
  evaluation,
  settings,
  onUpdateSettings,
  fusionRules,
  onToggleFusionRule,
  onAddFusionRule,
  onDeleteFusionRule,
  onResolveConflict,
}: MultimodalHubProps) {
  const [name, setName] = useState('');
  const [primaryChannel, setPrimaryChannel] = useState<InputChannel>('hand');
  const [primaryAction, setPrimaryAction] = useState('WATER');
  const [secondaryChannel, setSecondaryChannel] = useState<InputChannel>('mouth');
  const [secondaryAction, setSecondaryAction] = useState('mouth_open');
  const [outputPhrase, setOutputPhrase] = useState('');

  const toggleChannel = (key: keyof ChannelSwitches) => {
    onUpdateSettings({
      channels: {
        ...settings.channels,
        [key]: !settings.channels[key],
      },
    });
  };

  const handleCreate = (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || !outputPhrase.trim()) return;
    onAddFusionRule({
      name: name.trim(),
      primaryChannel,
      primaryAction: primaryAction.trim(),
      secondaryChannel,
      secondaryAction: secondaryAction.trim(),
      outputPhrase: outputPhrase.trim(),
      priority: 11,
      minConfidence: 0.72,
      windowMs: 1500,
      cooldownMs: 2200,
      requireConfirmation: false,
      enabled: true,
      validated: true,
    });
    setName('');
    setOutputPhrase('');
  };

  const channelSummary: Array<{
    key: keyof ChannelSwitches;
    title: string;
    active: boolean;
    liveReading: string;
  }> = [
    {
      key: 'hand',
      title: '1-Hand Signs',
      active: trackedHands.length >= 1,
      liveReading:
        trackedHands.length >= 1
          ? `${trackedHands[0].handedness} (${Math.round(trackedHands[0].score * 100)}%)`
          : 'No hand',
    },
    {
      key: 'twoHand',
      title: '2-Hand Signs',
      active: trackedHands.length >= 2,
      liveReading: trackedHands.length >= 2 ? '2 hands tracked' : 'Standby',
    },
    {
      key: 'face',
      title: 'Facial Expressions',
      active: faceMetrics.detected,
      liveReading: faceMetrics.detected
        ? `${faceMetrics.currentAction} (${faceMetrics.actionDurationMs}ms)`
        : 'No face',
    },
    {
      key: 'head',
      title: 'Head Movements',
      active: headMetrics.detected,
      liveReading: headMetrics.detected
        ? `${headMetrics.motionAction} · Pitch ${headMetrics.pitchDeg}°`
        : 'No head pose',
    },
    {
      key: 'mouth',
      title: 'Mouth Shortcut',
      active: mouthMetrics.detected,
      liveReading: mouthMetrics.detected
        ? `${mouthMetrics.action} (ratio ${mouthMetrics.apertureRatio})`
        : 'No mouth',
    },
    {
      key: 'pose',
      title: 'Upper Body',
      active: upperBodyMetrics.detected,
      liveReading: upperBodyMetrics.detected
        ? `${upperBodyMetrics.torsoLean} · slope ${upperBodyMetrics.shoulderSlopeDeg}°`
        : 'No pose',
    },
  ];

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-3 border-b border-slate-200 pb-5 dark:border-slate-800 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            Multimodal Recognition &amp; Fusion Hub
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Coordinates independent Hand, Two-Hand, Face, Head, Mouth, and Upper-Body engines with temporal alignment and conflict safety.
          </p>
        </div>

        <label className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 cursor-pointer dark:border-slate-800 dark:bg-slate-900 dark:text-slate-100">
          <input
            type="checkbox"
            checked={settings.channels.fusion}
            onChange={() => toggleChannel('fusion')}
            className="h-4 w-4 rounded border-slate-300 text-indigo-600"
          />
          <span>Multimodal Fusion Engine Enabled</span>
        </label>
      </div>

      {/* Conflict Banner if Active */}
      {evaluation.status === 'conflict_resolution' && evaluation.conflictCandidates.length >= 2 && (
        <div className="mb-6 flex flex-col gap-3 rounded-xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-950 sm:flex-row sm:items-center sm:justify-between dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-100">
          <div>
            <strong>Unrelated Simultaneous Conflict Detected:</strong> Select which input should win:
          </div>
          <div className="flex flex-wrap gap-2">
            {evaluation.conflictCandidates.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => onResolveConflict(c)}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-3 py-1.5 font-semibold text-white"
              >
                <Check className="h-3.5 w-3.5" />
                <span>{c.label} ({c.channel})</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Channel Status Cards */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {channelSummary.map((item) => {
          const enabled = settings.channels[item.key];
          return (
            <div
              key={item.key}
              className="flex items-center justify-between rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"
            >
              <div>
                <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
                  {item.title}
                </div>
                <div className="mt-1 font-mono text-sm font-semibold text-slate-950 dark:text-white">
                  {enabled ? item.liveReading : 'Disabled'}
                </div>
              </div>
              <button
                type="button"
                onClick={() => toggleChannel(item.key)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${
                  enabled
                    ? 'bg-emerald-50 text-emerald-700 border border-emerald-200 dark:bg-emerald-950/50 dark:border-emerald-800 dark:text-emerald-300'
                    : 'bg-slate-100 text-slate-600 border border-slate-200 dark:bg-slate-800 dark:border-slate-700 dark:text-slate-400'
                }`}
              >
                {enabled ? 'Active' : 'Off'}
              </button>
            </div>
          );
        })}
      </div>

      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Live Temporal Candidate Pool */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <h2 className="inline-flex items-center gap-2 font-display text-base font-semibold text-slate-950 dark:text-white">
              <Layers className="h-4 w-4 text-indigo-600" aria-hidden="true" />
              <span>Temporal Candidate Buffer (~1.6s)</span>
            </h2>
            <span className="font-mono text-xs text-slate-500 tabular-nums">
              {evaluation.activeFusionCandidates.length} active
            </span>
          </div>

          {evaluation.activeFusionCandidates.length === 0 ? (
            <p className="mt-4 rounded-lg border border-dashed border-slate-200 px-4 py-8 text-center text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
              Perform a hand sign alongside a mouth or facial cue (e.g., WATER + Mouth Open) to inspect real-time candidate fusion.
            </p>
          ) : (
            <div className="mt-3 divide-y divide-slate-100 text-xs dark:divide-slate-800">
              {evaluation.activeFusionCandidates.map((cand) => (
                <div key={`${cand.source}_${cand.id}`} className="flex items-center justify-between py-2.5">
                  <div>
                    <div className="font-semibold text-slate-900 dark:text-white">
                      {cand.label} · <span className="font-mono text-indigo-600 dark:text-indigo-400">{cand.source}</span>
                    </div>
                    <div className="text-slate-500 dark:text-slate-400">
                      Phrase: “{cand.phrase}” · Stability {Math.round(cand.stability * 100)}%
                    </div>
                  </div>
                  <div className="font-mono font-semibold tabular-nums text-slate-800 dark:text-slate-200">
                    {Math.round(cand.confidence * 100)}%
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Fusion Rules */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Configured Cross-Channel Fusion Rules
          </h2>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Only explicitly validated combination rules combine modalities; unrelated signals trigger conflict confirmation.
          </p>

          <div className="mt-4 divide-y divide-slate-100 dark:divide-slate-800">
            {fusionRules.map((rule) => (
              <div key={rule.id} className="flex flex-wrap items-center justify-between gap-3 py-3 text-xs">
                <div>
                  <div className="font-semibold text-slate-900 dark:text-white">{rule.name}</div>
                  <div className="mt-0.5 text-slate-500 dark:text-slate-400">
                    {rule.primaryChannel}:{rule.primaryAction} + {rule.secondaryChannel}:{rule.secondaryAction} →{' '}
                    <strong className="text-indigo-600 dark:text-indigo-400">“{rule.outputPhrase}”</strong>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onToggleFusionRule(rule.id)}
                    className={`rounded-md px-2.5 py-1 font-medium ${
                      rule.enabled
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200 dark:bg-emerald-950/40 dark:border-emerald-800 dark:text-emerald-300'
                        : 'bg-slate-100 text-slate-600 border border-slate-200 dark:bg-slate-800 dark:border-slate-700 dark:text-slate-400'
                    }`}
                  >
                    {rule.enabled ? 'Enabled' : 'Disabled'}
                  </button>
                  <button
                    type="button"
                    onClick={() => onDeleteFusionRule(rule.id)}
                    aria-label={`Delete fusion rule ${rule.name}`}
                    className="rounded-md p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>
            ))}
          </div>

          <form onSubmit={handleCreate} className="mt-4 border-t border-slate-200 pt-4 dark:border-slate-800">
            <div className="text-xs font-semibold text-slate-700 dark:text-slate-300 mb-2">
              Add Cross-Channel Fusion Rule
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Rule name (e.g., CALL + Eyebrow Raise)"
                className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
              <input
                type="text"
                value={outputPhrase}
                onChange={(e) => setOutputPhrase(e.target.value)}
                placeholder="Output phrase (e.g., Please call me urgently.)"
                className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
              <div className="flex gap-2">
                <select
                  value={primaryChannel}
                  onChange={(e) => setPrimaryChannel(e.target.value as InputChannel)}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                >
                  <option value="hand">Hand</option>
                  <option value="two_hand">Two Hand</option>
                </select>
                <input
                  type="text"
                  value={primaryAction}
                  onChange={(e) => setPrimaryAction(e.target.value)}
                  placeholder="Sign label (WATER, HELP...)"
                  className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                />
              </div>
              <div className="flex gap-2">
                <select
                  value={secondaryChannel}
                  onChange={(e) => setSecondaryChannel(e.target.value as InputChannel)}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                >
                  <option value="mouth">Mouth</option>
                  <option value="face">Face</option>
                  <option value="head">Head</option>
                </select>
                <input
                  type="text"
                  value={secondaryAction}
                  onChange={(e) => setSecondaryAction(e.target.value)}
                  placeholder="mouth_open, smile, eyebrow_raise..."
                  className="min-w-0 flex-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-950 dark:text-white"
                />
              </div>
            </div>
            <button
              type="submit"
              disabled={!name.trim() || !outputPhrase.trim()}
              className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-45"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Save Fusion Rule</span>
            </button>
          </form>
        </div>
      </div>
    </section>
  );
}
