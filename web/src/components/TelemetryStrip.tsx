import React from 'react';
import type { Dataset3D, SearchTrace } from '../types/contracts';
import { Activity, Crosshair } from 'lucide-react';

interface TelemetryStripProps {
  dataset: Dataset3D;
  trace: SearchTrace;
  recallAt10: number;
  currentStep: number;
  onFocusNode: (nodeId: number) => void;
  onSelectQuery: (nodeId: number) => void;
}

export const TelemetryStrip: React.FC<TelemetryStripProps> = ({
  dataset,
  trace,
  recallAt10,
  currentStep,
  onFocusNode,
  onSelectQuery,
}) => {
  const step = trace.steps[Math.min(currentStep, Math.max(0, trace.steps.length - 1))];
  const activeLayer = step ? step.layer : trace.max_layer;
  const maxDist = Math.max(
    0.001,
    trace.results[trace.results.length - 1]?.distance ?? 1
  );

  const recallPct = Math.round(recallAt10 * 100);
  const recallColor =
    recallPct >= 90
      ? 'text-emerald-400'
      : recallPct >= 75
      ? 'text-amber-400'
      : 'text-rose-400';

  return (
    <aside
      aria-label="Live Search Telemetry"
      className="pointer-events-auto flex w-full flex-col gap-3 rounded-xl border border-slate-700/40 bg-[#10141E]/88 p-3.5 shadow-2xl backdrop-blur-md lg:w-[308px]"
    >
      <div className="flex items-center justify-between">
        <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          <Activity className="h-3.5 w-3.5 text-sky-400" />
          Live Telemetry
        </span>
        <span className="rounded border border-slate-700/70 bg-slate-900/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
          {trace.param_label}
        </span>
      </div>

      {/* Key Metric Grid */}
      <div className="grid grid-cols-2 gap-2">
        <div className="rounded-lg border border-slate-800/90 bg-[#090B10]/85 px-2.5 py-2">
          <div className="font-mono text-[10px] text-slate-500">Recall@10</div>
          <div className={`mt-0.5 font-mono text-base font-semibold tabular-nums ${recallColor}`}>
            {recallPct}%
          </div>
        </div>
        <div className="rounded-lg border border-slate-800/90 bg-[#090B10]/85 px-2.5 py-2">
          <div className="font-mono text-[10px] text-slate-500">Dist Evals</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-slate-100 tabular-nums">
            {trace.distance_evals.toLocaleString()}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800/90 bg-[#090B10]/85 px-2.5 py-2">
          <div className="font-mono text-[10px] text-slate-500">Latency</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-sky-300 tabular-nums">
            {trace.elapsed_us > 0.05 ? `${trace.elapsed_us.toFixed(1)} μs` : '< 100 μs'}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800/90 bg-[#090B10]/85 px-2.5 py-2">
          <div className="font-mono text-[10px] text-slate-500">Active Layer</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-amber-300 tabular-nums">
            L{activeLayer}{' '}
            <span className="text-[10px] font-normal text-slate-500">
              ({step?.visited_count ?? 0} vis)
            </span>
          </div>
        </div>
      </div>

      {/* Top-10 Nearest Neighbors */}
      <div className="border-t border-slate-800/80 pt-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Top-10 Nearest Neighbors
          </span>
          <span className="font-mono text-[10px] text-slate-500">Dist ({dataset.metric})</span>
        </div>

        <div className="va-scroll max-h-[210px] space-y-1 overflow-y-auto pr-1">
          {trace.results.map((res, idx) => {
            const label = dataset.labels[res.id] ?? `#${res.id}`;
            const clusterId = dataset.clusters[res.id] ?? 0;
            const palette = [
              '#38BDF8', '#22D3EE', '#34D399', '#818CF8',
              '#A78BFA', '#F472B6', '#2DD4BF', '#F59E0B',
              '#FB923C', '#4ADE80', '#E879F9', '#60A5FA',
            ];
            const clusterColor = palette[Math.abs(clusterId) % palette.length] ?? '#38BDF8';
            const barWidth = Math.max(6, Math.min(100, (res.distance / maxDist) * 100));

            return (
              <div
                key={`${res.id}-${idx}`}
                className="group flex items-center gap-2 rounded-md border border-transparent bg-[#090B10]/65 px-2 py-1 transition hover:border-slate-700/70"
              >
                <span className="w-4 shrink-0 font-mono text-[10px] text-slate-500 tabular-nums">
                  {idx + 1}
                </span>
                <span
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{ backgroundColor: clusterColor }}
                />
                <button
                  type="button"
                  onClick={() => onSelectQuery(res.id)}
                  title={`Search from "${label}"`}
                  className="min-w-0 flex-1 truncate text-left font-mono text-xs text-slate-200 hover:text-sky-300"
                >
                  {label}
                </button>
                <div className="flex w-20 shrink-0 items-center gap-1.5">
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-emerald-400/80"
                      style={{ width: `${barWidth}%` }}
                    />
                  </div>
                  <span className="w-9 text-right font-mono text-[10px] text-slate-300 tabular-nums">
                    {res.distance.toFixed(2)}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => onFocusNode(res.id)}
                  title={`Focus camera on ${label}`}
                  className="shrink-0 rounded p-0.5 text-slate-500 transition hover:bg-slate-800 hover:text-sky-300"
                  aria-label={`Focus camera on ${label}`}
                >
                  <Crosshair className="h-3 w-3" />
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </aside>
  );
};
