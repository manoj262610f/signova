import { useState } from 'react';
import {
  Activity,
  AlertCircle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  Hand,
  MessageCircle,
  Minus,
  Smile,
  Sparkles,
} from 'lucide-react';
import type {
  PipelineEvaluationState,
  SmartExpressionId,
  SmartExpressionItem,
  TrackingDiagnostics,
} from '../types/signova';

function ExpressionIcon({ id, detected }: { id: SmartExpressionId; detected: boolean }) {
  const cls = `h-3.5 w-3.5 shrink-0 ${
    detected ? 'text-indigo-600 dark:text-indigo-400' : 'text-slate-400 dark:text-slate-500'
  }`;
  switch (id) {
    case 'smile':
    case 'cheeks_raised':
      return <Smile className={cls} aria-hidden="true" />;
    case 'neutral':
      return <Minus className={cls} aria-hidden="true" />;
    case 'eyebrows_raised':
      return <ChevronUp className={cls} aria-hidden="true" />;
    case 'eyebrows_lowered':
      return <ChevronDown className={cls} aria-hidden="true" />;
    case 'eyes_blinking':
    case 'eyes_opened':
      return <Eye className={cls} aria-hidden="true" />;
    case 'eyes_closed':
      return <EyeOff className={cls} aria-hidden="true" />;
    case 'head_left':
      return <ArrowLeft className={cls} aria-hidden="true" />;
    case 'head_right':
      return <ArrowRight className={cls} aria-hidden="true" />;
    case 'head_up':
      return <ArrowUp className={cls} aria-hidden="true" />;
    case 'head_down':
      return <ArrowDown className={cls} aria-hidden="true" />;
    case 'mouth_opened':
    case 'mouth_closed':
      return <MessageCircle className={cls} aria-hidden="true" />;
    case 'lips_moving':
      return <Activity className={cls} aria-hidden="true" />;
  }
}

interface SmartFaceExpressionsPanelProps {
  expressions: SmartExpressionItem[];
  faceDetected: boolean;
}

export function SmartFaceExpressionsPanel({
  expressions,
  faceDetected,
}: SmartFaceExpressionsPanelProps) {
  const [mobileExpanded, setMobileExpanded] = useState(false);

  const activeItems = expressions.filter((e) => e.detected);
  const confirmedOrCandidate = expressions.find(
    (e) => e.status === 'Confirmed' || e.status === 'Candidate'
  );

  const summaryLabel = !faceDetected
    ? 'Face standby — waiting for camera'
    : confirmedOrCandidate
      ? `${confirmedOrCandidate.name} (${confirmedOrCandidate.status})`
      : activeItems.length > 0
        ? activeItems.map((a) => a.name).slice(0, 3).join(' · ')
        : 'Neutral posture';

  return (
    <div className="rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
      {/* Compact Header / Mobile Collapsible Strip */}
      <div className="flex items-center justify-between gap-3 px-4 py-3 border-b border-slate-100 dark:border-slate-800">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="font-display text-xs font-bold uppercase tracking-wider text-slate-950 dark:text-white">
              SMART FACE EXPRESSIONS
            </h2>
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
              · {activeItems.length}/15 active
            </span>
          </div>
          <p className="mt-0.5 truncate text-xs font-medium text-indigo-700 dark:text-indigo-300">
            {summaryLabel}
          </p>
        </div>

        <button
          type="button"
          onClick={() => setMobileExpanded((prev) => !prev)}
          aria-expanded={mobileExpanded}
          className="inline-flex min-h-[40px] items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 md:hidden dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
        >
          <span>{mobileExpanded ? 'Collapse' : 'Show 15'}</span>
          {mobileExpanded ? (
            <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          )}
        </button>
      </div>

      {/* 15 Facial / Head / Mouth Indicators Grid */}
      <div className={`${mobileExpanded ? 'block' : 'hidden'} md:block p-3`}>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-3">
          {expressions.map((item) => {
            const statusTone =
              item.status === 'Confirmed'
                ? 'text-emerald-700 dark:text-emerald-400 font-semibold'
                : item.status === 'Candidate'
                  ? 'text-indigo-700 dark:text-indigo-300 font-semibold'
                  : 'text-slate-500 dark:text-slate-400';

            return (
              <div
                key={item.id}
                className={`rounded-lg border px-2.5 py-2 text-xs transition-colors ${
                  item.detected
                    ? 'border-indigo-200 bg-indigo-50/50 dark:border-indigo-900/60 dark:bg-indigo-950/25'
                    : 'border-slate-100 bg-slate-50/70 dark:border-slate-800/80 dark:bg-slate-950/50'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <ExpressionIcon id={item.id} detected={item.detected} />
                    <span className="truncate font-semibold text-slate-900 dark:text-white">
                      {item.name}
                    </span>
                  </div>
                  <span className="font-mono text-[11px] text-slate-700 dark:text-slate-300 tabular-nums shrink-0">
                    {item.detected ? 'Yes' : 'No'} · {Math.round(item.confidence * 100)}%
                  </span>
                </div>

                <div className="mt-1 flex items-center justify-between gap-2 text-[11px]">
                  <span className="truncate text-slate-500 dark:text-slate-400">
                    {item.explanation}
                  </span>
                  <span className={`shrink-0 ${statusTone}`}>{item.status}</span>
                </div>

                {item.meaning && (
                  <div className="mt-1 truncate text-[11px] font-medium text-slate-700 dark:text-slate-300">
                    Meaning: {item.meaning}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

interface SmartGesturePanelProps {
  evaluation: PipelineEvaluationState;
  diagnostics: TrackingDiagnostics;
  translatedSentence: string;
}

export function SmartGesturePanel({
  evaluation,
  diagnostics,
  translatedSentence,
}: SmartGesturePanelProps) {
  const seq = evaluation.handSequence;
  const pred = evaluation.activePrediction;

  const isCustomRule =
    Boolean(pred?.id.startsWith('rule_')) ||
    pred?.verificationStatus === 'user_shortcut' ||
    pred?.verificationStatus === 'custom_user_trained';

  const stateLabel = (() => {
    switch (evaluation.status) {
      case 'no_hand':
        return 'Waiting for input';
      case 'unknown_sign':
        return 'Detecting (unmatched shape)';
      case 'below_threshold':
        return 'Below confidence threshold';
      case 'stabilizing':
        return `Stabilizing (${evaluation.stableFrames}/${evaluation.requiredFrames})`;
      case 'awaiting_confirmation':
        return 'Waiting for confirmation';
      case 'conflict_resolution':
        return 'Conflict resolution';
      case 'confirmed':
        return 'Confirmed';
      case 'cooldown':
        return `Cooldown (${evaluation.cooldownRemainingMs}ms)`;
    }
  })();

  const finalPhrase =
    translatedSentence || pred?.spokenText || evaluation.lastCommittedSign?.spokenText || '—';

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3 dark:border-slate-800">
        <div className="flex items-center gap-2">
          <Hand className="h-4 w-4 text-indigo-600 dark:text-indigo-400" aria-hidden="true" />
          <h2 className="font-display text-xs font-bold uppercase tracking-wider text-slate-950 dark:text-white">
            SMART GESTURE RECOGNITION
          </h2>
        </div>
        <div className="font-mono text-[11px] text-slate-600 dark:text-slate-300 tabular-nums">
          {stateLabel}
        </div>
      </div>

      <dl className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
        <div className="rounded-lg border border-slate-100 bg-slate-50 px-2.5 py-2 dark:border-slate-800 dark:bg-slate-950">
          <dt className="text-[11px] text-slate-500 dark:text-slate-400">Detected Hand</dt>
          <dd className="mt-0.5 truncate font-semibold text-slate-900 dark:text-white">
            {seq.detectedHand} · {diagnostics.handIdentitySummary}
          </dd>
        </div>

        <div className="rounded-lg border border-slate-100 bg-slate-50 px-2.5 py-2 dark:border-slate-800 dark:bg-slate-950">
          <dt className="text-[11px] text-slate-500 dark:text-slate-400">Hand Shape</dt>
          <dd className="mt-0.5 truncate font-semibold text-slate-900 dark:text-white">
            {seq.handShape}
          </dd>
        </div>

        <div className="rounded-lg border border-slate-100 bg-slate-50 px-2.5 py-2 dark:border-slate-800 dark:bg-slate-950">
          <dt className="text-[11px] text-slate-500 dark:text-slate-400">Palm Direction</dt>
          <dd className="mt-0.5 truncate font-semibold capitalize text-slate-900 dark:text-white">
            {seq.palmDirection}
          </dd>
        </div>

        <div className="rounded-lg border border-slate-100 bg-slate-50 px-2.5 py-2 dark:border-slate-800 dark:bg-slate-950">
          <dt className="text-[11px] text-slate-500 dark:text-slate-400">Movement Direction</dt>
          <dd className="mt-0.5 truncate font-semibold text-slate-900 dark:text-white">
            {seq.movementDirection.replace(/_/g, ' ')}
            {seq.waveCycles > 0 ? ` (${seq.waveCycles} cycles)` : ''}
          </dd>
        </div>

        <div className="rounded-lg border border-slate-100 bg-slate-50 px-2.5 py-2 dark:border-slate-800 dark:bg-slate-950">
          <dt className="text-[11px] text-slate-500 dark:text-slate-400">Face Proximity</dt>
          <dd className="mt-0.5 truncate font-mono font-semibold text-slate-900 dark:text-white tabular-nums">
            {seq.faceProximity.replace(/_/g, ' ')}
            {seq.mouthDistanceRatio !== null ? ` (${seq.mouthDistanceRatio.toFixed(2)})` : ''}
          </dd>
        </div>

        <div className="rounded-lg border border-slate-100 bg-slate-50 px-2.5 py-2 dark:border-slate-800 dark:bg-slate-950">
          <dt className="text-[11px] text-slate-500 dark:text-slate-400">Candidate &amp; Confidence</dt>
          <dd className="mt-0.5 truncate font-mono font-semibold text-indigo-700 dark:text-indigo-300 tabular-nums">
            {pred
              ? `${pred.label} (${isCustomRule ? 'CUSTOM' : 'Baseline'}) · ${Math.round(pred.confidence * 100)}%`
              : '—'}
          </dd>
        </div>
      </dl>

      <div className="mt-2.5 rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-xs dark:border-slate-800 dark:bg-slate-950">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Sequence: <strong className="text-slate-800 dark:text-slate-200">{seq.movementSequence}</strong>
          </span>
          <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400 tabular-nums">
            Hold {seq.durationMs}ms · Speed {seq.speed.toFixed(2)}
          </span>
        </div>
        <div className="mt-1 flex items-center gap-1.5 text-xs">
          <Sparkles className="h-3.5 w-3.5 shrink-0 text-indigo-600 dark:text-indigo-400" aria-hidden="true" />
          <span className="text-slate-500 dark:text-slate-400">Final phrase:</span>
          <strong className="truncate text-slate-950 dark:text-white">{finalPhrase}</strong>
        </div>
      </div>

      {/* Multimodal Missing Input Diagnostics */}
      {evaluation.fusionMissing.length > 0 && (
        <div className="mt-2.5 space-y-1.5">
          {evaluation.fusionMissing.map((miss) => (
            <div
              key={miss.ruleId}
              className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50/80 px-3 py-2 text-[11px] text-amber-950 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-200"
            >
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>
                <strong>{miss.ruleName}:</strong> {miss.presentInput} detected — waiting for{' '}
                {miss.missingInput}.
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
