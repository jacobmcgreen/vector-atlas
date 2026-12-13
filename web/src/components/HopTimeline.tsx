import React from 'react';
import {
  ALGORITHM_CONFIGS,
  STEP_KIND_META,
  type Dataset3D,
  type ExplorerMode,
  type RaceResult,
  type SearchTrace,
} from '../types/contracts';
import { Play, Pause, SkipBack, SkipForward, RotateCcw } from 'lucide-react';

interface HopTimelineProps {
  mode: ExplorerMode;
  dataset: Dataset3D;
  trace: SearchTrace;
  currentStep: number;
  isPlaying: boolean;
  raceResult?: RaceResult | null;
  buildLabKind?: 'vamana' | 'hnsw';
  vamanaPass?: 1 | 2;
  hnswBuildStageIndex?: number;
  hnswBuildStageCount?: number;
  onStepChange: (step: number) => void;
  onTogglePlay: () => void;
  onReset: () => void;
  onChangeVamanaPass?: (pass: 1 | 2) => void;
  onChangeHnswBuildStage?: (idx: number) => void;
}

export const HopTimeline: React.FC<HopTimelineProps> = ({
  mode,
  dataset,
  trace,
  currentStep,
  isPlaying,
  raceResult,
  buildLabKind = 'vamana',
  vamanaPass = 2,
  hnswBuildStageIndex = 5,
  hnswBuildStageCount = 6,
  onStepChange,
  onTogglePlay,
  onReset,
  onChangeVamanaPass,
  onChangeHnswBuildStage,
}) => {
  if (mode === 'build_lab') {
    return (
      <div
        aria-label="Graph Build Stage Scrubber"
        className="pointer-events-auto mx-auto w-full max-w-2xl rounded-xl border border-slate-800/80 bg-[#0C1018]/92 px-4 py-2.5 shadow-2xl backdrop-blur-md"
      >
        {buildLabKind === 'vamana' ? (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="font-mono text-xs text-slate-300">
              Vamana <code className="text-emerald-300">RobustPrune</code> Pass Comparison
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => onChangeVamanaPass?.(1)}
                className={`rounded-lg border px-3 py-1 font-mono text-xs transition ${
                  vamanaPass === 1
                    ? 'border-sky-400/60 bg-sky-500/20 text-sky-200'
                    : 'border-slate-700 bg-slate-900 text-slate-400'
                }`}
              >
                Pass 1 (α = 1.0)
              </button>
              <button
                type="button"
                onClick={() => onChangeVamanaPass?.(2)}
                className={`rounded-lg border px-3 py-1 font-mono text-xs transition ${
                  vamanaPass === 2
                    ? 'border-emerald-400/60 bg-emerald-500/20 text-emerald-200'
                    : 'border-slate-700 bg-slate-900 text-slate-400'
                }`}
              >
                Pass 2 (α = 1.2 · Pruned + Highways)
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between font-mono text-xs">
              <span className="text-cyan-300">HNSW Incremental Insertion Stage</span>
              <span className="text-slate-300 tabular-nums">
                Stage {hnswBuildStageIndex + 1} / {hnswBuildStageCount}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={Math.max(0, hnswBuildStageCount - 1)}
              step={1}
              value={hnswBuildStageIndex}
              onChange={(e) => onChangeHnswBuildStage?.(Number(e.target.value))}
              aria-label="Scrub HNSW build stages"
              className="va-range w-full"
            />
          </div>
        )}
      </div>
    );
  }

  const maxRaceSteps =
    mode === 'race' && raceResult
      ? Math.max(
          raceResult.hnsw.steps.length,
          raceResult.vamana.steps.length,
          raceResult.ivf_pq.steps.length
        )
      : trace.steps.length;

  const totalSteps = Math.max(1, maxRaceSteps);
  const maxIdx = totalSteps - 1;
  const clamped = Math.max(0, Math.min(maxIdx, currentStep));
  const step = trace.steps[Math.min(clamped, Math.max(0, trace.steps.length - 1))];
  const meta = step ? STEP_KIND_META[step.kind] : STEP_KIND_META.enter;
  const targetLabel = step ? dataset.labels[step.to_node] ?? `#${step.to_node}` : '—';

  return (
    <div
      aria-label="Hop Timeline Scrubber"
      className="pointer-events-auto mx-auto w-full max-w-3xl rounded-xl border border-slate-800/80 bg-[#0C1018]/92 px-3.5 py-2.5 shadow-2xl backdrop-blur-md"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        {/* Playback controls */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onReset}
            title="Reset to Step 0"
            aria-label="Reset timeline to step 0"
            className="rounded-lg border border-slate-700/60 bg-slate-900/80 p-1.5 text-slate-300 transition hover:border-cyan-400/50 hover:text-cyan-300"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onStepChange(Math.max(0, clamped - 1))}
            disabled={clamped <= 0}
            title="Previous step"
            aria-label="Previous trace step"
            className="rounded-lg border border-slate-700/60 bg-slate-900/80 p-1.5 text-slate-300 transition hover:border-cyan-400/50 hover:text-cyan-300 disabled:opacity-35"
          >
            <SkipBack className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onTogglePlay}
            title={isPlaying ? 'Pause traversal' : 'Animate traversal'}
            aria-label={isPlaying ? 'Pause traversal' : 'Animate traversal'}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-400/50 bg-cyan-500/20 px-2.5 py-1.5 font-mono text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/30"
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
            className="rounded-lg border border-slate-700/60 bg-slate-900/80 p-1.5 text-slate-300 transition hover:border-cyan-400/50 hover:text-cyan-300 disabled:opacity-35"
          >
            <SkipForward className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Live Step Readout */}
        {mode === 'race' && raceResult ? (
          <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
            <span className="text-slate-400 tabular-nums">
              Race Step {clamped + 1}/{totalSteps}
            </span>
            <span className="flex items-center gap-1 text-[11px]" style={{ color: ALGORITHM_CONFIGS.hnsw.color }}>
              ● HNSW {Math.min(clamped + 1, raceResult.hnsw.steps.length)}/{raceResult.hnsw.steps.length}
            </span>
            <span className="flex items-center gap-1 text-[11px]" style={{ color: ALGORITHM_CONFIGS.vamana.color }}>
              ● Vamana {Math.min(clamped + 1, raceResult.vamana.steps.length)}/{raceResult.vamana.steps.length}
            </span>
            <span className="flex items-center gap-1 text-[11px]" style={{ color: ALGORITHM_CONFIGS.ivf_pq.color }}>
              ● IVF-PQ {Math.min(clamped + 1, raceResult.ivf_pq.steps.length)}/{raceResult.ivf_pq.steps.length}
            </span>
          </div>
        ) : step ? (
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
            <span className="max-w-[220px] truncate text-slate-100">"{targetLabel}"</span>
            <span className="text-slate-400 tabular-nums">
              d={step.distance.toFixed(3)}
            </span>
          </div>
        ) : null}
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
        {mode !== 'race' && (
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
        )}
      </div>
    </div>
  );
};
