import { useState } from 'react';
import { Plus, RotateCcw, Trash2 } from 'lucide-react';
import type {
  CustomGestureRule,
  CustomTriggerAction,
  InputChannel,
  PipelineEvaluationState,
} from '../types/signova';

interface CustomGestureBuilderProps {
  rules: CustomGestureRule[];
  onToggleRule: (id: string) => void;
  onUpdateRule: (id: string, patch: Partial<CustomGestureRule>) => void;
  onAddRule: (rule: Omit<CustomGestureRule, 'id'>) => void;
  onDeleteRule: (id: string) => void;
  onResetDefaults: () => void;
  evaluation: PipelineEvaluationState;
}

const TRIGGER_ACTIONS: Array<{
  action: CustomTriggerAction;
  channel: InputChannel;
  label: string;
}> = [
  { action: 'hello_wave_custom', channel: 'hand', label: 'Open Palm Wave (HELLO)' },
  { action: 'food_hand_to_mouth', channel: 'hand', label: 'Eating Hand to Mouth (FOOD)' },
  { action: 'please_be_quiet', channel: 'hand', label: 'Index Finger Near Lips (QUIET)' },
  { action: 'stop_open_palm', channel: 'hand', label: 'Stationary Open Palm (STOP)' },
  { action: 'good_thumb_up', channel: 'hand', label: 'Thumb Upward (GOOD)' },
  { action: 'me_index_self', channel: 'hand', label: 'Index Pointing to Self (ME)' },
  { action: 'help_hand_to_chest', channel: 'hand', label: 'Hand Moving to Chest (HELP)' },
  { action: 'go_away_push', channel: 'hand', label: 'Hand Pushing Away (GO AWAY)' },
  { action: 'question_hand_raised', channel: 'hand', label: 'Hand Raised & Held (QUESTION)' },
  { action: 'two_hand_thank_you', channel: 'two_hand', label: 'Two Hands Brought Together' },
  { action: 'two_hand_proximate', channel: 'two_hand', label: 'Two Hands Close Together' },
  { action: 'head_down', channel: 'head', label: 'Head Downward Tilt' },
  { action: 'head_up', channel: 'head', label: 'Head Upward Tilt' },
  { action: 'head_left', channel: 'head', label: 'Head Tilt Left' },
  { action: 'head_right', channel: 'head', label: 'Head Tilt Right' },
  { action: 'head_tilt', channel: 'head', label: 'Head Lateral Tilt (Either)' },
  { action: 'smile', channel: 'face', label: 'Deliberate Sustained Smile' },
  { action: 'deliberate_blink', channel: 'face', label: 'Deliberate Blink Sequence' },
  { action: 'eyebrow_raise', channel: 'face', label: 'Raised Eyebrows' },
  { action: 'eyes_closed', channel: 'face', label: 'Eyes Closed Sustained' },
  { action: 'mouth_open', channel: 'mouth', label: 'Deliberate Mouth Opening' },
  { action: 'pose_arm_raise', channel: 'pose', label: 'Upper-Body Arm Raised' },
];

export function CustomGestureBuilder({
  rules,
  onToggleRule,
  onUpdateRule,
  onAddRule,
  onDeleteRule,
  onResetDefaults,
  evaluation,
}: CustomGestureBuilderProps) {
  const [name, setName] = useState('');
  const [phrase, setPhrase] = useState('');
  const [selectedTrigger, setSelectedTrigger] = useState<CustomTriggerAction>('head_tilt');
  const [durationMs, setDurationMs] = useState(650);
  const [threshold, setThreshold] = useState(0.75);
  const [cooldownMs, setCooldownMs] = useState(2000);
  const [requireConfirmation, setRequireConfirmation] = useState(false);
  const [speakEnabled, setSpeakEnabled] = useState(true);

  const selectedMeta =
    TRIGGER_ACTIONS.find((t) => t.action === selectedTrigger) ?? TRIGGER_ACTIONS[0];

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || !phrase.trim()) return;
    onAddRule({
      name: name.trim(),
      phrase: phrase.trim(),
      channel: selectedMeta.channel,
      triggerAction: selectedTrigger,
      enabled: true,
      isDefaultShortcut: false,
      durationMs,
      threshold,
      cooldownMs,
      requireConfirmation,
      speakEnabled,
      description: `User-configured ${selectedMeta.label} rule (${durationMs}ms hold, ${Math.round(threshold * 100)}% min confidence).`,
    });
    setName('');
    setPhrase('');
  };

  return (
    <section className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-col gap-3 border-b border-slate-200 pb-5 dark:border-slate-800 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-slate-950 dark:text-white">
            Custom Gesture Builder (No-Code Rules)
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Create, customize, or disable personalized head, facial, mouth, two-hand, or upper-body shortcut rules with zero coding.
          </p>
        </div>
        <button
          type="button"
          onClick={onResetDefaults}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
        >
          <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Restore Default Shortcuts</span>
        </button>
      </div>

      {/* Live Rule Test Monitor */}
      <div className="mb-6 rounded-xl border border-indigo-200 bg-indigo-50/60 p-4 text-xs dark:border-indigo-900/60 dark:bg-indigo-950/30">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="font-semibold text-indigo-900 dark:text-indigo-200">
              Live Rule Evaluation Monitor:
            </span>{' '}
            <span className="text-slate-700 dark:text-slate-300">
              {evaluation.activePrediction
                ? `${evaluation.activePrediction.label} — “${evaluation.activePrediction.spokenText}” (${Math.round(evaluation.activePrediction.confidence * 100)}% via ${evaluation.activePrediction.channel})`
                : 'Perform any enabled gesture in front of your camera to verify threshold and hold duration.'}
            </span>
          </div>
          <span className="font-mono font-semibold text-indigo-700 dark:text-indigo-300">
            {evaluation.status.toUpperCase()}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* New Rule Creator */}
        <form
          onSubmit={handleSubmit}
          className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-5 dark:border-slate-800 dark:bg-slate-900"
        >
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Create New Shortcut Rule
          </h2>
          <div className="mt-4 space-y-3.5 text-xs">
            <div>
              <label className="block font-medium text-slate-700 dark:text-slate-300">
                Rule Name
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g., Head Tilt → Please Wait"
                className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
            </div>

            <div>
              <label className="block font-medium text-slate-700 dark:text-slate-300">
                Output Spoken &amp; Text Phrase
              </label>
              <input
                type="text"
                value={phrase}
                onChange={(e) => setPhrase(e.target.value)}
                placeholder="e.g., Please wait a moment"
                className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              />
            </div>

            <div>
              <label className="block font-medium text-slate-700 dark:text-slate-300">
                Trigger Channel &amp; Action
              </label>
              <select
                value={selectedTrigger}
                onChange={(e) => setSelectedTrigger(e.target.value as CustomTriggerAction)}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
              >
                {TRIGGER_ACTIONS.map((t) => (
                  <option key={t.action} value={t.action}>
                    {t.label} ({t.channel})
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <div className="flex justify-between">
                  <span>Hold</span>
                  <span className="font-mono tabular-nums">{durationMs}ms</span>
                </div>
                <input
                  type="range"
                  min="200"
                  max="1400"
                  step="50"
                  value={durationMs}
                  onChange={(e) => setDurationMs(Number(e.target.value))}
                  className="mt-1 w-full accent-indigo-600"
                />
              </div>
              <div>
                <div className="flex justify-between">
                  <span>Min Conf</span>
                  <span className="font-mono tabular-nums">{Math.round(threshold * 100)}%</span>
                </div>
                <input
                  type="range"
                  min="0.6"
                  max="0.95"
                  step="0.02"
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="mt-1 w-full accent-indigo-600"
                />
              </div>
              <div>
                <div className="flex justify-between">
                  <span>Cooldown</span>
                  <span className="font-mono tabular-nums">{cooldownMs}ms</span>
                </div>
                <input
                  type="range"
                  min="800"
                  max="4000"
                  step="200"
                  value={cooldownMs}
                  onChange={(e) => setCooldownMs(Number(e.target.value))}
                  className="mt-1 w-full accent-indigo-600"
                />
              </div>
            </div>

            <div className="flex flex-col gap-2 pt-1">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={requireConfirmation}
                  onChange={(e) => setRequireConfirmation(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                />
                <span>Require visual click confirmation before committing</span>
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={speakEnabled}
                  onChange={(e) => setSpeakEnabled(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                />
                <span>Speak phrase automatically when confirmed</span>
              </label>
            </div>

            <button
              type="submit"
              disabled={!name.trim() || !phrase.trim()}
              className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-45"
            >
              <Plus className="h-4 w-4" aria-hidden="true" />
              <span>Add Custom Rule</span>
            </button>
          </div>
        </form>

        {/* Active Rule List */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="font-display text-base font-semibold text-slate-950 dark:text-white">
            Configured Shortcut Rules ({rules.length})
          </h2>
          <div className="mt-3 divide-y divide-slate-100 dark:divide-slate-800">
            {rules.map((rule) => (
              <div key={rule.id} className="flex flex-col gap-2.5 py-3.5 text-xs">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="max-w-xl">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-slate-950 dark:text-white">
                        {rule.name}
                      </span>
                      <span className="font-mono text-[11px] font-semibold text-amber-700 dark:text-amber-400">
                        CUSTOM
                      </span>
                      <span className="font-mono text-indigo-600 dark:text-indigo-400">
                        {rule.channel} · {rule.triggerAction}
                      </span>
                    </div>
                    <p className="mt-1 text-slate-500 dark:text-slate-400">{rule.description}</p>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => onToggleRule(rule.id)}
                      className={`rounded-md px-2.5 py-1 font-medium ${
                        rule.enabled
                          ? 'bg-emerald-50 text-emerald-700 border border-emerald-200 dark:bg-emerald-950/40 dark:border-emerald-800 dark:text-emerald-300'
                          : 'bg-slate-100 text-slate-600 border border-slate-200 dark:bg-slate-800 dark:border-slate-700 dark:text-slate-400'
                      }`}
                    >
                      {rule.enabled ? 'Enabled' : 'Disabled'}
                    </button>
                    {!rule.isDefaultShortcut && (
                      <button
                        type="button"
                        onClick={() => onDeleteRule(rule.id)}
                        aria-label={`Delete rule ${rule.name}`}
                        className="rounded-md p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </div>

                {/* Inline configurable controls for phrase, hold, threshold, speakEnabled, confirmation */}
                <div className="flex flex-wrap items-center gap-3 rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-slate-950">
                  <label className="flex items-center gap-1.5">
                    <span className="text-slate-500">Phrase:</span>
                    <input
                      type="text"
                      value={rule.phrase}
                      onChange={(e) => onUpdateRule(rule.id, { phrase: e.target.value })}
                      className="w-40 rounded border border-slate-200 bg-white px-2 py-0.5 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-white"
                    />
                  </label>
                  <span className="font-mono text-slate-600 dark:text-slate-400 tabular-nums">
                    Hold {rule.durationMs}ms · Min {Math.round(rule.threshold * 100)}%
                  </span>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={rule.speakEnabled}
                      onChange={(e) => onUpdateRule(rule.id, { speakEnabled: e.target.checked })}
                      className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600"
                    />
                    <span>Speak audio</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={rule.requireConfirmation}
                      onChange={(e) =>
                        onUpdateRule(rule.id, { requireConfirmation: e.target.checked })
                      }
                      className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600"
                    />
                    <span>Manual confirm</span>
                  </label>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
