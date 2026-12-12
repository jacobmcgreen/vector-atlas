import React from 'react';
import { STEP_KIND_META, type Dataset3D, type SearchTrace } from '../types/contracts';
import { Play, Pause, SkipBack, SkipForward, RotateCcw } from 'lucide-react';

interface HopTimelineProps {
  dataset: Dataset3D;
  trace: SearchTrace;
  currentStep: number;
  isPlaying: boolean;
  onStepChange: (step: number) => void;
  onTogglePlay: () => void;
  onReset: () => void;
}

export const HopTimeline: React.FC<HopTimelineProps> = ({
  dataset,
  trace,
  currentStep,
  isPlaying,
  onStepChange,
  onTogglePlay,
  onReset,
}) => {
  const totalSteps = Math.max(1, trace.steps.length);
  const maxIdx = totalSteps - 1;
  const clamped = Math.max(0, Math.min(maxIdx, currentStep));
  const step = trace.steps[clamped];
  const meta = step ? STEP_KIND_META[step.kind] : STEP_KIND_META.enter;
  const targetLabel = step ? dataset.labels[step.to_node] ?? `#${step.to_node}` : '—';

  return (
    <div
      aria-label="Hop Timeline Scrubber"
      className="pointer-events-auto mx-auto w-full max-w-3xl rounded-xl border border-slate-700/45 bg-[#10141E]/90 px-3.5 py-2.5 shadow-2xl backdrop-blur-md"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        {/* Playback controls */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onReset}
            title="Reset to Step 0"
            aria-label="Reset timeline to step 0"
            className="rounded-lg border border-slate-700/60 bg-slate-900/80 p-1.5 text-slate-300 transition hover:border-sky-400/50 hover:text-sky-300"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onStepChange(Math.max(0, clamped - 1))}
            disabled={clamped <= 0}
            title="Previous step"
            aria-label="Previous trace step"
            className="rounded-lg border border-slate-700/60 bg-slate-900/80 p-1.5 text-slate-300 transition hover:border-sky-400/50 hover:text-sky-300 disabled:opacity-35"
          >
            <SkipBack className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onTogglePlay}
            title={isPlaying ? 'Pause traversal' : 'Animate traversal'}
            aria-label={isPlaying ? 'Pause traversal' : 'Animate traversal'}
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-400/50 bg-sky-500/20 px-2.5 py-1.5 font-mono text-xs font-medium text-sky-200 transition hover:bg-sky-500/30"
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {isPlaying ? 'Pause' : clamped >= maxIdx ? 'Replay' : 'Play'}
          </button>
          <button
            type="button"
            onClick={() => onStepChange(Math.min(maxIdx, clamped + 1))}
            disabled={clamped >= maxIdx}
            title="Next step"
            aria-label="Next trace step"
            className="rounded-lg border border-slate-700/60 bg-slate-900/80 p-1.5 text-slate-300 transition hover:border-sky-400/50 hover:text-sky-300 disabled:opacity-35"
          >
            <SkipForward className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Live Step Readout */}
        {step && (
          <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
            <span className="text-slate-400 tabular-nums">
              Step {clamped + 1}/{totalSteps}
            </span>
            <span
              className="rounded px-1.5 py-0.5 text-[10px] font-semibold"
              style={{
                backgroundColor: `${meta.color}22`,
                color: meta.color,
              }}
            >
              {meta.label}
            </span>
            <span className="text-slate-300">L{step.layer}</span>
            <span className="text-slate-100">"{targetLabel}"</span>
            <span className="text-slate-400 tabular-nums">
              d={step.distance.toFixed(3)}
            </span>
          </div>
        )}
      </div>

      {/* Scrubber slider + color-coded event ticks */}
      <div className="mt-2">
        <input
          type="range"
          min={0}
          max={maxIdx}
          step={1}
          value={clamped}
          onChange={(e) => onStepChange(Number(e.target.value))}
          aria-label="Scrub search trace steps"
          className="va-range w-full"
        />
        <div className="mt-1 flex h-1.5 w-full overflow-hidden rounded-full bg-slate-900">
          {trace.steps.map((s, idx) => {
            const c = STEP_KIND_META[s.kind].color;
            const active = idx <= clamped;
            return (
              <button
                key={`${s.step}-${idx}`}
                type="button"
                onClick={() => onStepChange(idx)}
                title={`Step ${idx + 1}: ${s.kind} (${dataset.labels[s.to_node] ?? s.to_node})`}
                className="h-full flex-1 transition-opacity"
                style={{
                  backgroundColor: c,
                  opacity: active ? 0.92 : 0.2,
                }}
              />
            );
          })}
        </div>
      </div>
    </div>
  );
};
