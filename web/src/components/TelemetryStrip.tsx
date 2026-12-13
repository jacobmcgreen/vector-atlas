import React from 'react';
import {
  ALGORITHM_CONFIGS,
  ARXIV_CATEGORY_META,
  type AlgorithmId,
  type Dataset3D,
  type ExplorerMode,
  type FilterComparisonResult,
  type FilterStrategy,
  type HnswBuildStage,
  type HybridSearchResult,
  type RaceResult,
  type RetrievalMode,
  type SearchTrace,
  type VamanaPruneDiff,
} from '../types/contracts';
import { Activity, Crosshair, Filter, GitBranch, Zap } from 'lucide-react';

interface TelemetryStripProps {
  mode: ExplorerMode;
  dataset: Dataset3D;
  algorithm: AlgorithmId;
  trace: SearchTrace;
  recallAt10: number;
  currentStep: number;
  matchedTokens: string[];
  retrievalMode?: RetrievalMode;
  hybridResult?: HybridSearchResult | null;
  raceResult?: RaceResult | null;
  filterComparison?: FilterComparisonResult | null;
  filterStrategy?: FilterStrategy;
  buildLabKind?: 'vamana' | 'hnsw';
  vamanaPass?: 1 | 2;
  vamanaPruneDiff?: VamanaPruneDiff;
  hnswBuildStage?: HnswBuildStage;
  onFocusNode: (nodeId: number) => void;
  onSelectQuery: (nodeId: number) => void;
}

const FALLBACK_PALETTE = [
  '#22D3EE',
  '#38BDF8',
  '#34D399',
  '#818CF8',
  '#F59E0B',
  '#A78BFA',
  '#FB7185',
  '#2DD4BF',
];

function formatLatencyUs(elapsedUs: number): string {
  return elapsedUs > 0.05 ? `${elapsedUs.toFixed(1)} μs` : '< 100 μs';
}

function getPaperColor(dataset: Dataset3D, id: number): string {
  const cat = dataset.papers?.[id]?.category;
  if (cat && ARXIV_CATEGORY_META[cat]) return ARXIV_CATEGORY_META[cat].color;
  const clusterId = dataset.clusters[id] ?? 0;
  return FALLBACK_PALETTE[Math.abs(clusterId) % FALLBACK_PALETTE.length] ?? '#22D3EE';
}

export const TelemetryStrip: React.FC<TelemetryStripProps> = ({
  mode,
  dataset,
  algorithm,
  trace,
  recallAt10,
  currentStep,
  matchedTokens,
  retrievalMode = 'hybrid',
  hybridResult,
  raceResult,
  filterComparison,
  filterStrategy = 'inline_acorn',
  buildLabKind = 'vamana',
  vamanaPass = 2,
  vamanaPruneDiff,
  hnswBuildStage,
  onFocusNode,
  onSelectQuery,
}) => {
  // RACE MODE SCOREBOARD
  if (mode === 'race' && raceResult) {
    const entries: {
      id: AlgorithmId;
      label: string;
      color: string;
      data: SearchTrace & { recall: number };
      mem: string;
    }[] = [
      { id: 'hnsw', label: 'HNSW', color: ALGORITHM_CONFIGS.hnsw.color, data: raceResult.hnsw, mem: '~1.4×' },
      { id: 'vamana', label: 'Vamana', color: ALGORITHM_CONFIGS.vamana.color, data: raceResult.vamana, mem: '~1.25×' },
      { id: 'ivf_pq', label: 'IVF-PQ', color: ALGORITHM_CONFIGS.ivf_pq.color, data: raceResult.ivf_pq, mem: '~13× less' },
    ];
    if (raceResult.sq8) {
      entries.push({ id: 'sq8', label: 'SQ8 Int8', color: ALGORITHM_CONFIGS.sq8.color, data: raceResult.sq8, mem: '4× less' });
    }
    if (raceResult.binary_quant) {
      entries.push({
        id: 'binary_quant',
        label: 'Binary 1-bit',
        color: ALGORITHM_CONFIGS.binary_quant.color,
        data: raceResult.binary_quant,
        mem: '~25× less',
      });
    }

    return (
      <aside
        aria-label="Engine Race Scoreboard"
        className="pointer-events-auto flex w-full flex-col gap-3 rounded-xl border border-slate-800/80 bg-[#0C1018]/92 p-3.5 shadow-2xl backdrop-blur-md lg:w-[324px]"
      >
        <div className="flex items-center justify-between">
          <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
            <Zap className="h-3.5 w-3.5" />
            Live Engine Race
          </span>
          <span className="rounded border border-slate-700/70 bg-[#07090E] px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
            Same Query
          </span>
        </div>

        <div className="space-y-2">
          {entries.map((entry) => {
            const recallPct = Math.round(entry.data.recall * 100);
            return (
              <div
                key={entry.id}
                className="rounded-lg border border-slate-800/90 bg-[#07090E]/90 p-2.5"
              >
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-2 font-mono text-xs font-semibold text-slate-100">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: entry.color }}
                    />
                    {entry.label}
                  </span>
                  <span className="font-mono text-[10px] text-slate-400">
                    {entry.data.param_label} · {entry.mem}
                  </span>
                </div>
                <div className="mt-2 grid grid-cols-3 gap-1.5 font-mono text-[11px]">
                  <div>
                    <div className="text-[9px] text-slate-500">Accuracy</div>
                    <div className="font-semibold text-emerald-400 tabular-nums">{recallPct}%</div>
                  </div>
                  <div>
                    <div className="text-[9px] text-slate-500">Checks</div>
                    <div className="font-semibold text-slate-200 tabular-nums">
                      {entry.data.distance_evals.toLocaleString()}
                    </div>
                  </div>
                  <div>
                    <div className="text-[9px] text-slate-500">Latency</div>
                    <div className="font-semibold text-sky-300 tabular-nums">
                      {formatLatencyUs(entry.data.elapsed_us)}
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </aside>
    );
  }

  // FILTER LAB COMPARISON
  if (mode === 'filter_lab' && filterComparison) {
    const active =
      filterStrategy === 'naive_post_filter'
        ? filterComparison.naive
        : filterComparison.inline;

    return (
      <aside
        aria-label="Permission Filter Comparison"
        className="pointer-events-auto flex w-full flex-col gap-3 rounded-xl border border-slate-800/80 bg-[#0C1018]/92 p-3.5 shadow-2xl backdrop-blur-md lg:w-[324px]"
      >
        <div className="flex items-center justify-between">
          <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
            <Filter className="h-3.5 w-3.5" />
            Permission Filter Impact
          </span>
          <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
            {active.selectivityPct}% match
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div
            className={`rounded-lg border p-2.5 ${
              filterStrategy === 'naive_post_filter'
                ? 'border-rose-400/50 bg-rose-500/10'
                : 'border-slate-800 bg-[#07090E]/85'
            }`}
          >
            <div className="font-mono text-[10px] font-semibold text-rose-300">
              Naive Post-Filter
            </div>
            <div className="mt-1.5 font-mono text-lg font-bold text-rose-300 tabular-nums">
              {Math.round(filterComparison.naive.recallAt10 * 100)}%
            </div>
            <div className="font-mono text-[10px] text-slate-400">
              Returned: {filterComparison.naive.returnedCount}/10
            </div>
            <div className="font-mono text-[10px] text-slate-500">
              Checks: {filterComparison.naive.trace.distance_evals}
            </div>
          </div>

          <div
            className={`rounded-lg border p-2.5 ${
              filterStrategy === 'inline_acorn'
                ? 'border-emerald-400/50 bg-emerald-500/10'
                : 'border-slate-800 bg-[#07090E]/85'
            }`}
          >
            <div className="font-mono text-[10px] font-semibold text-emerald-300">
              Inline ACORN
            </div>
            <div className="mt-1.5 font-mono text-lg font-bold text-emerald-300 tabular-nums">
              {Math.round(filterComparison.inline.recallAt10 * 100)}%
            </div>
            <div className="font-mono text-[10px] text-slate-400">
              Returned: {filterComparison.inline.returnedCount}/10
            </div>
            <div className="font-mono text-[10px] text-slate-500">
              Bridges: {filterComparison.inline.bridgeNodes.length}
            </div>
          </div>
        </div>

        <div className="border-t border-slate-800/80 pt-2">
          <div className="mb-1.5 flex items-center justify-between font-mono text-[10px] text-slate-400">
            <span>Allowed Papers ({active.returnedCount}/10)</span>
            <span className="truncate">{active.clusterName}</span>
          </div>
          {active.trace.results.length === 0 ? (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-2.5 font-mono text-[11px] text-rose-200">
              0 matching papers survived post-filtering. Switch to Inline ACORN to traverse bridge nodes.
            </div>
          ) : (
            <div className="va-scroll max-h-[165px] space-y-1 overflow-y-auto pr-1">
              {active.trace.results.map((r, i) => (
                <div
                  key={`${r.id}-${i}`}
                  className="flex items-center justify-between gap-2 rounded bg-[#07090E]/75 px-2 py-1 font-mono text-xs"
                >
                  <button
                    type="button"
                    onClick={() => onSelectQuery(r.id)}
                    className="truncate text-left text-slate-200 hover:text-cyan-300"
                  >
                    {i + 1}. {dataset.labels[r.id] ?? `#${r.id}`}
                  </button>
                  <span className="shrink-0 text-[10px] text-emerald-300 tabular-nums">
                    d={r.distance.toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </aside>
    );
  }

  // BUILD LAB TELEMETRY
  if (mode === 'build_lab') {
    return (
      <aside
        aria-label="Graph Build Metrics"
        className="pointer-events-auto flex w-full flex-col gap-3 rounded-xl border border-slate-800/80 bg-[#0C1018]/92 p-3.5 shadow-2xl backdrop-blur-md lg:w-[324px]"
      >
        <div className="flex items-center justify-between">
          <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
            <GitBranch className="h-3.5 w-3.5" />
            {buildLabKind === 'vamana' ? 'Vamana RobustPrune' : 'HNSW Incremental Build'}
          </span>
        </div>

        {buildLabKind === 'vamana' && vamanaPruneDiff ? (
          <div className="grid grid-cols-2 gap-2 font-mono">
            <div className="rounded-lg border border-slate-800 bg-[#07090E] p-2.5">
              <div className="text-[10px] text-slate-500">Active Pass</div>
              <div className="mt-0.5 text-sm font-semibold text-emerald-300">
                Pass {vamanaPass} (α={vamanaPass === 1 ? vamanaPruneDiff.pass1_alpha : vamanaPruneDiff.pass2_alpha})
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#07090E] p-2.5">
              <div className="text-[10px] text-slate-500">Avg Degree</div>
              <div className="mt-0.5 text-sm font-semibold text-slate-100 tabular-nums">
                {vamanaPass === 1
                  ? vamanaPruneDiff.pass1_avg_degree.toFixed(2)
                  : vamanaPruneDiff.pass2_avg_degree.toFixed(2)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#07090E] p-2.5">
              <div className="text-[10px] text-rose-400">Pruned Short</div>
              <div className="mt-0.5 text-sm font-semibold text-rose-300 tabular-nums">
                {vamanaPruneDiff.pruned_edges.length.toLocaleString()}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#07090E] p-2.5">
              <div className="text-[10px] text-emerald-400">Added Highways</div>
              <div className="mt-0.5 text-sm font-semibold text-emerald-300 tabular-nums">
                {vamanaPruneDiff.added_edges.length.toLocaleString()}
              </div>
            </div>
          </div>
        ) : hnswBuildStage ? (
          <div className="grid grid-cols-2 gap-2 font-mono">
            <div className="rounded-lg border border-slate-800 bg-[#07090E] p-2.5">
              <div className="text-[10px] text-slate-500">Inserted Nodes</div>
              <div className="mt-0.5 text-base font-semibold text-cyan-300 tabular-nums">
                {hnswBuildStage.node_count.toLocaleString()}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#07090E] p-2.5">
              <div className="text-[10px] text-slate-500">Max Layer</div>
              <div className="mt-0.5 text-base font-semibold text-amber-300 tabular-nums">
                L{hnswBuildStage.max_layer}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#07090E] p-2.5">
              <div className="text-[10px] text-slate-500">Layer 0 Edges</div>
              <div className="mt-0.5 text-sm font-semibold text-slate-100 tabular-nums">
                {hnswBuildStage.edges_l0.length.toLocaleString()}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#07090E] p-2.5">
              <div className="text-[10px] text-slate-500">Upper Skip Edges</div>
              <div className="mt-0.5 text-sm font-semibold text-slate-100 tabular-nums">
                {hnswBuildStage.edges_upper
                  .reduce((acc, arr) => acc + arr.length, 0)
                  .toLocaleString()}
              </div>
            </div>
          </div>
        ) : null}
      </aside>
    );
  }

  // STANDARD EXPLORE / BYO TELEMETRY
  const step = trace.steps[Math.min(currentStep, Math.max(0, trace.steps.length - 1))];
  const activeLayer = step ? step.layer : trace.max_layer;
  const maxDist = Math.max(0.001, trace.results[trace.results.length - 1]?.distance ?? 1);

  const recallPct = Math.round(recallAt10 * 100);
  const recallColor =
    recallPct >= 90
      ? 'text-emerald-400'
      : recallPct >= 75
      ? 'text-amber-400'
      : 'text-rose-400';

  const algCfg = ALGORITHM_CONFIGS[algorithm];
  const hasPapers = Array.isArray(dataset.papers) && dataset.papers.length > 0;
  const hitById = new Map(hybridResult?.hits.map((h) => [h.id, h]) ?? []);

  return (
    <aside
      aria-label="Live Search Telemetry"
      className="pointer-events-auto flex w-full flex-col gap-3 rounded-xl border border-slate-800/80 bg-[#0C1018]/92 p-3.5 shadow-2xl backdrop-blur-md lg:w-[324px]"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          <Activity className="h-3.5 w-3.5 text-cyan-400" />
          Live Telemetry
        </span>
        <span
          className="truncate rounded border px-1.5 py-0.5 font-mono text-[10px]"
          style={{
            borderColor: `${algCfg.color}44`,
            backgroundColor: `${algCfg.color}18`,
            color: algCfg.color,
          }}
        >
          {retrievalMode === 'bm25' ? 'BM25 Lexical' : trace.param_label}
        </span>
      </div>

      {matchedTokens.length > 0 && (
        <div className="flex flex-wrap items-center gap-1">
          <span className="font-mono text-[10px] text-slate-500">Matched:</span>
          {matchedTokens.slice(0, 4).map((t, idx) => (
            <span
              key={`${t}-${idx}`}
              className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300"
            >
              {t}
            </span>
          ))}
        </div>
      )}

      {/* Key Metric Grid */}
      <div className="grid grid-cols-2 gap-2">
        <div className="rounded-lg border border-slate-800/90 bg-[#07090E]/90 px-2.5 py-2">
          <div className="font-mono text-[10px] text-slate-500">Accuracy (Recall@10)</div>
          <div className={`mt-0.5 font-mono text-base font-semibold tabular-nums ${recallColor}`}>
            {recallPct}%
          </div>
        </div>
        <div className="rounded-lg border border-slate-800/90 bg-[#07090E]/90 px-2.5 py-2">
          <div className="font-mono text-[10px] text-slate-500">Distance Checks</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-slate-100 tabular-nums">
            {trace.distance_evals.toLocaleString()}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800/90 bg-[#07090E]/90 px-2.5 py-2">
          <div className="font-mono text-[10px] text-slate-500">Search Latency</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-cyan-300 tabular-nums">
            {formatLatencyUs(trace.elapsed_us)}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800/90 bg-[#07090E]/90 px-2.5 py-2">
          <div className="font-mono text-[10px] text-slate-500">Graph Layer</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-amber-300 tabular-nums">
            L{activeLayer}{' '}
            <span className="text-[10px] font-normal text-slate-500">
              ({step?.visited_count ?? 0} seen)
            </span>
          </div>
        </div>
      </div>

      {/* Top-10 Retrieved Matches */}
      <div className="border-t border-slate-800/80 pt-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            {hasPapers ? 'Top Retrieved Papers' : 'Top-10 Nearest Neighbors'}
          </span>
          <span className="font-mono text-[10px] text-slate-500">
            {retrievalMode === 'hybrid'
              ? 'RRF'
              : retrievalMode === 'bm25'
              ? 'BM25'
              : `Dist (${dataset.metric})`}
          </span>
        </div>

        <div className="va-scroll max-h-[210px] space-y-1 overflow-y-auto pr-1">
          {trace.results.map((res, idx) => {
            const label = dataset.labels[res.id] ?? `#${res.id}`;
            const paper = dataset.papers?.[res.id];
            const hit = hitById.get(res.id);
            const dotColor = getPaperColor(dataset, res.id);
            const barWidth = Math.max(6, Math.min(100, (res.distance / maxDist) * 100));

            return (
              <div
                key={`${res.id}-${idx}`}
                className="group flex items-center gap-2 rounded-md border border-transparent bg-[#07090E]/75 px-2 py-1 transition hover:border-slate-700/70"
              >
                <span className="w-4 shrink-0 font-mono text-[10px] text-slate-500 tabular-nums">
                  {idx + 1}
                </span>
                <span
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{ backgroundColor: dotColor }}
                />
                <button
                  type="button"
                  onClick={() => onSelectQuery(res.id)}
                  title={paper ? `${paper.title} (${paper.category} · ${paper.year})` : `Search from "${label}"`}
                  className="min-w-0 flex-1 truncate text-left font-mono text-xs text-slate-200 hover:text-cyan-300"
                >
                  {label}
                </button>
                {hit && retrievalMode === 'hybrid' ? (
                  <span className="shrink-0 font-mono text-[10px] text-emerald-300 tabular-nums">
                    {hit.rrf_score.toFixed(3)}
                  </span>
                ) : hit && retrievalMode === 'bm25' && hit.bm25_score !== null ? (
                  <span className="shrink-0 font-mono text-[10px] text-amber-300 tabular-nums">
                    {hit.bm25_score.toFixed(1)}
                  </span>
                ) : (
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
                )}
                <button
                  type="button"
                  onClick={() => onFocusNode(res.id)}
                  title={`Focus camera on ${label}`}
                  className="shrink-0 rounded p-0.5 text-slate-500 transition hover:bg-slate-800 hover:text-cyan-300"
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
