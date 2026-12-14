import React, { useMemo, useState } from 'react';
import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type ArxivPaper,
  type FilterStrategy,
  type HybridSearchHit,
  type HybridSearchResult,
  type RetrievalMode,
} from '../types/contracts';

export interface CompareSideConfig {
  retrievalMode: RetrievalMode;
  algorithm: AlgorithmId;
  filterStrategy: FilterStrategy;
}

export interface ComparePanelProps {
  queryText: string;
  filterCategory: number | null;
  papers?: ArxivPaper[];
  labels: string[];
  presetSideA?: CompareSideConfig;
  presetSideB?: CompareSideConfig;
  presetParamA?: number;
  presetParamB?: number;
  presetVersion?: number;
  proofTakeaway?: string | null;
  runSearch: (
    queryText: string,
    algorithm: AlgorithmId,
    param: number | undefined,
    retrievalMode: RetrievalMode,
    filterCategory: number | null,
    filterStrategy: FilterStrategy,
    k?: number
  ) => HybridSearchResult;
  onSelectPaper: (hit: HybridSearchHit, side: CompareSideConfig) => void;
}

function formatLatency(elapsedUs: number): string {
  if (elapsedUs <= 0) return '<0.1 ms';
  if (elapsedUs < 1000) return `${Math.round(elapsedUs)} µs`;
  return `${(elapsedUs / 1000).toFixed(2)} ms`;
}

function renderDeltaBadge(rankInA: number | undefined, rankInB: number): React.ReactNode {
  if (rankInA === undefined) {
    return (
      <span className="rounded border border-sky-400/30 bg-sky-400/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-sky-300">
        NEW
      </span>
    );
  }
  const delta = rankInA - rankInB;
  if (delta > 0) {
    return (
      <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-emerald-300">
        +{delta}
      </span>
    );
  }
  if (delta < 0) {
    return (
      <span className="rounded border border-zinc-700 bg-zinc-800/70 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-zinc-400">
        {delta}
      </span>
    );
  }
  return (
    <span className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-500">
      =
    </span>
  );
}

interface SideControlsProps {
  sideLabel: string;
  config: CompareSideConfig;
  filterCategory: number | null;
  onChange: (next: CompareSideConfig) => void;
}

const SideControls: React.FC<SideControlsProps> = ({
  sideLabel,
  config,
  filterCategory,
  onChange,
}) => (
  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 px-4 py-3">
    <span className="font-mono text-[11px] uppercase tracking-wider text-zinc-400">
      {sideLabel}
    </span>
    <div className="flex flex-wrap items-center gap-1.5">
      <select
        aria-label={`${sideLabel} retrieval mode`}
        value={config.retrievalMode}
        onChange={(e) =>
          onChange({ ...config, retrievalMode: e.target.value as RetrievalMode })
        }
        className="rounded border border-zinc-800 bg-[#09090B] px-2 py-1 text-xs text-zinc-200 focus:border-zinc-600 focus:outline-none"
      >
        <option value="hybrid">Hybrid</option>
        <option value="dense">Vector</option>
        <option value="bm25">BM25</option>
      </select>

      {config.retrievalMode !== 'bm25' && (
        <select
          aria-label={`${sideLabel} algorithm`}
          value={config.algorithm}
          onChange={(e) =>
            onChange({ ...config, algorithm: e.target.value as AlgorithmId })
          }
          className="rounded border border-zinc-800 bg-[#09090B] px-2 py-1 text-xs text-zinc-200 focus:border-zinc-600 focus:outline-none"
        >
          {ALGORITHM_ORDER.map((alg) => (
            <option key={alg} value={alg}>
              {ALGORITHM_CONFIGS[alg].shortLabel}
            </option>
          ))}
        </select>
      )}

      {filterCategory !== null && config.retrievalMode !== 'bm25' && (
        <button
          type="button"
          onClick={() =>
            onChange({
              ...config,
              filterStrategy: config.filterStrategy === 'inline' ? 'post' : 'inline',
            })
          }
          className="rounded border border-zinc-800 bg-[#09090B] px-2 py-1 font-mono text-[11px] text-zinc-300 transition-colors hover:border-zinc-700"
        >
          {config.filterStrategy === 'inline' ? 'Inline' : 'Post'}
        </button>
      )}
    </div>
  </div>
);

export const ComparePanel: React.FC<ComparePanelProps> = ({
  queryText,
  filterCategory,
  papers,
  labels,
  presetSideA,
  presetSideB,
  presetParamA,
  presetParamB,
  presetVersion,
  proofTakeaway,
  runSearch,
  onSelectPaper,
}) => {
  const [sideA, setSideA] = useState<CompareSideConfig>(
    () =>
      presetSideA ?? {
        retrievalMode: 'hybrid',
        algorithm: 'hnsw',
        filterStrategy: 'inline',
      }
  );
  const [sideB, setSideB] = useState<CompareSideConfig>(
    () =>
      presetSideB ?? {
        retrievalMode: 'dense',
        algorithm: 'ivf_pq',
        filterStrategy: 'inline',
      }
  );
  const [paramOverrideA, setParamOverrideA] = useState<number | undefined>(presetParamA);
  const [paramOverrideB, setParamOverrideB] = useState<number | undefined>(presetParamB);

  React.useEffect(() => {
    if (!presetVersion) return;
    if (presetSideA) setSideA(presetSideA);
    if (presetSideB) setSideB(presetSideB);
    setParamOverrideA(presetParamA);
    setParamOverrideB(presetParamB);
  }, [presetVersion]);

  const resultA = useMemo(
    () =>
      runSearch(
        queryText,
        sideA.algorithm,
        paramOverrideA ?? ALGORITHM_CONFIGS[sideA.algorithm].defaultParam,
        sideA.retrievalMode,
        filterCategory,
        sideA.filterStrategy,
        10
      ),
    [queryText, sideA, paramOverrideA, filterCategory, runSearch]
  );

  const resultB = useMemo(
    () =>
      runSearch(
        queryText,
        sideB.algorithm,
        paramOverrideB ?? ALGORITHM_CONFIGS[sideB.algorithm].defaultParam,
        sideB.retrievalMode,
        filterCategory,
        sideB.filterStrategy,
        10
      ),
    [queryText, sideB, paramOverrideB, filterCategory, runSearch]
  );

  const rankMapA = useMemo(() => {
    const map = new Map<number, number>();
    resultA.hits.forEach((h, idx) => map.set(h.id, idx + 1));
    return map;
  }, [resultA.hits]);

  const overlapStats = useMemo(() => {
    const idsA = new Set(resultA.hits.slice(0, 10).map((h) => h.id));
    const idsB = resultB.hits.slice(0, 10).map((h) => h.id);
    const shared = idsB.filter((id) => idsA.has(id)).length;
    const denom = Math.max(1, Math.min(10, Math.max(idsA.size, idsB.length)));
    return {
      shared,
      denom,
      pct: Math.round((shared / denom) * 100),
    };
  }, [resultA.hits, resultB.hits]);

  const renderColumnList = (
    res: HybridSearchResult,
    sideConfig: CompareSideConfig,
    isRightColumn: boolean
  ) => {
    if (res.hits.length === 0) {
      return (
        <div className="px-4 py-10 text-center text-xs text-zinc-500">
          No results returned for this configuration.
        </div>
      );
    }

    return (
      <ol className="divide-y divide-zinc-800/70">
        {res.hits.map((hit, idx) => {
          const paper = papers?.[hit.id];
          const title = paper?.title ?? labels[hit.id] ?? `Document #${hit.id}`;
          const rank = idx + 1;

          return (
            <li key={hit.id}>
              <div
                role="button"
                tabIndex={0}
                onClick={() => onSelectPaper(hit, sideConfig)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectPaper(hit, sideConfig);
                  }
                }}
                className="cursor-pointer px-4 py-3 transition-colors hover:bg-zinc-900/60 focus:bg-zinc-900/60 focus:outline-none"
              >
                <div className="flex items-start justify-between gap-2.5">
                  <div className="flex min-w-0 items-baseline gap-2.5">
                    <span className="shrink-0 font-mono text-[11px] text-zinc-500 tabular-nums">
                      {String(rank).padStart(2, '0')}
                    </span>
                    <div className="min-w-0">
                      <div className="text-[13px] font-medium leading-snug text-zinc-100">
                        {title}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[11px] text-zinc-500 tabular-nums">
                        {paper?.category && <span className="text-zinc-400">{paper.category}</span>}
                        {paper?.year && <span>{paper.year}</span>}
                        {hit.dense_rank !== null && <span>Dense #{hit.dense_rank}</span>}
                        {hit.bm25_rank !== null && <span>BM25 #{hit.bm25_rank}</span>}
                      </div>
                    </div>
                  </div>

                  {isRightColumn && (
                    <div className="shrink-0 pt-0.5">
                      {renderDeltaBadge(rankMapA.get(hit.id), rank)}
                    </div>
                  )}
                </div>
              </div>
            </li>
          );
        })}
      </ol>
    );
  };

  return (
    <div className="space-y-4">
      {proofTakeaway && (
        <div className="rounded-lg border border-sky-400/30 bg-sky-400/5 px-4 py-2.5 text-xs leading-relaxed text-zinc-200">
          {proofTakeaway}
        </div>
      )}

      <div className="grid grid-cols-2 gap-2 rounded-lg border border-zinc-800/80 bg-[#111114] px-4 py-3 sm:grid-cols-4">
        <div>
          <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
            Top-10 Overlap
          </div>
          <div className="mt-0.5 font-mono text-sm font-medium text-sky-300 tabular-nums">
            {overlapStats.pct}%{' '}
            <span className="text-xs font-normal text-zinc-500">
              ({overlapStats.shared}/{overlapStats.denom})
            </span>
          </div>
        </div>

        <div>
          <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
            Recall@10 (A vs B)
          </div>
          <div className="mt-0.5 font-mono text-sm text-zinc-100 tabular-nums">
            {(resultA.exact_recall_at_10 * 100).toFixed(0)}%{' '}
            <span className="text-zinc-500">vs</span>{' '}
            {(resultB.exact_recall_at_10 * 100).toFixed(0)}%
          </div>
        </div>

        <div>
          <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
            Evals (A vs B)
          </div>
          <div className="mt-0.5 font-mono text-sm text-zinc-100 tabular-nums">
            {resultA.trace.distance_evals.toLocaleString()}{' '}
            <span className="text-zinc-500">vs</span>{' '}
            {resultB.trace.distance_evals.toLocaleString()}
          </div>
        </div>

        <div>
          <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
            Latency (A vs B)
          </div>
          <div className="mt-0.5 font-mono text-sm text-zinc-100 tabular-nums">
            {formatLatency(resultA.trace.elapsed_us)}{' '}
            <span className="text-zinc-500">vs</span>{' '}
            {formatLatency(resultB.trace.elapsed_us)}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="overflow-hidden rounded-lg border border-zinc-800/80 bg-[#111114]">
          <SideControls
            sideLabel="Engine A"
            config={sideA}
            filterCategory={filterCategory}
            onChange={setSideA}
          />
          {renderColumnList(resultA, sideA, false)}
        </div>

        <div className="overflow-hidden rounded-lg border border-zinc-800/80 bg-[#111114]">
          <SideControls
            sideLabel="Engine B"
            config={sideB}
            filterCategory={filterCategory}
            onChange={setSideB}
          />
          {renderColumnList(resultB, sideB, true)}
        </div>
      </div>
    </div>
  );
};
