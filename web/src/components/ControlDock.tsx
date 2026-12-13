import React, { useMemo, useRef, useState } from 'react';
import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  ARXIV_CATEGORY_META,
  type AlgorithmId,
  type Dataset3D,
  type ExplorerMode,
  type FilterStrategy,
  type HnswBuildStage,
  type VamanaPruneDiff,
} from '../types/contracts';
import { CLUSTER_CATALOG } from '../engine/fallbackData';
import type { SampleManifoldKind } from '../utils/byoParser';
import {
  Filter,
  GitBranch,
  Layers,
  RotateCcw,
  Search,
  Shuffle,
  SlidersHorizontal,
  Upload,
  Zap,
} from 'lucide-react';

interface ControlDockProps {
  mode: ExplorerMode;
  dataset: Dataset3D;
  algorithm: AlgorithmId;
  paramValue: number;
  queryId: number | null;
  visibleLayers: boolean[];
  clusterNames: string[];
  filterClusterId: number;
  filterStrategy: FilterStrategy;
  filterEf: number;
  buildLabKind: 'vamana' | 'hnsw';
  vamanaPass: 1 | 2;
  vamanaPruneDiff: VamanaPruneDiff;
  hnswBuildStageIndex: number;
  hnswBuildStages: HnswBuildStage[];
  isCustomByo: boolean;
  byoError: string | null;
  onChangeAlgorithm: (alg: AlgorithmId) => void;
  onChangeParam: (val: number) => void;
  onSelectQuery: (nodeId: number) => void;
  onToggleLayer: (layer: number) => void;
  onReplayRace: () => void;
  onChangeFilterCluster: (clusterId: number) => void;
  onChangeFilterStrategy: (strategy: FilterStrategy) => void;
  onChangeFilterEf: (ef: number) => void;
  onChangeBuildLabKind: (kind: 'vamana' | 'hnsw') => void;
  onChangeVamanaPass: (pass: 1 | 2) => void;
  onChangeHnswBuildStage: (idx: number) => void;
  onLoadByoText: (rawText: string, name?: string) => void;
  onLoadSampleManifold: (kind: SampleManifoldKind) => void;
  onResetBaseDataset: () => void;
}

const PARAM_PLAIN_LABELS: Record<AlgorithmId, string> = {
  hnsw: 'Search Beam Width (ef_search)',
  vamana: 'Beam Width (L)',
  ivf_pq: 'Clusters Probed (nprobe)',
  sq8: 'Exact Rescore Pool (rescore_k)',
  binary_quant: 'Exact Rescore Pool (rescore_k)',
  brute_force: 'Exact Full Scan',
};

function getClusterColor(dataset: Dataset3D, nodeId: number, clusterId: number): string {
  const cat = dataset.papers?.[nodeId]?.category;
  if (cat && ARXIV_CATEGORY_META[cat]) {
    return ARXIV_CATEGORY_META[cat].color;
  }
  return CLUSTER_CATALOG[Math.abs(clusterId) % CLUSTER_CATALOG.length]?.color ?? '#22D3EE';
}

export const ControlDock: React.FC<ControlDockProps> = ({
  mode,
  dataset,
  algorithm,
  paramValue,
  queryId,
  visibleLayers,
  clusterNames,
  filterClusterId,
  filterStrategy,
  filterEf,
  buildLabKind,
  vamanaPass,
  vamanaPruneDiff,
  hnswBuildStageIndex,
  hnswBuildStages,
  isCustomByo,
  byoError,
  onChangeAlgorithm,
  onChangeParam,
  onSelectQuery,
  onToggleLayer,
  onReplayRace,
  onChangeFilterCluster,
  onChangeFilterStrategy,
  onChangeFilterEf,
  onChangeBuildLabKind,
  onChangeVamanaPass,
  onChangeHnswBuildStage,
  onLoadByoText,
  onLoadSampleManifold,
  onResetBaseDataset,
}) => {
  const [searchText, setSearchText] = useState('');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [byoDraft, setByoDraft] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const algCfg = ALGORITHM_CONFIGS[algorithm];
  const resolvedId = queryId ?? 0;
  const hasPapers = Array.isArray(dataset.papers) && dataset.papers.length > 0;
  const queryLabel =
    queryId !== null ? dataset.labels[queryId] ?? `#${queryId}` : 'Natural-Language Query';
  const queryClusterId = dataset.clusters[resolvedId] ?? 0;
  const queryCluster =
    clusterNames[queryClusterId] ??
    CLUSTER_CATALOG[queryClusterId % CLUSTER_CATALOG.length]?.name ??
    `Topic #${queryClusterId + 1}`;

  const matchingItems = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    const results: {
      id: number;
      label: string;
      cluster: number;
      category?: string;
      year?: number;
    }[] = [];
    for (let i = 0; i < dataset.count; i++) {
      const label = dataset.labels[i];
      const paper = dataset.papers?.[i];
      const matchesQuery =
        !q ||
        label.toLowerCase().includes(q) ||
        (paper?.category.toLowerCase().includes(q) ?? false) ||
        (paper?.arxiv_id.toLowerCase().includes(q) ?? false);
      if (matchesQuery) {
        results.push({
          id: i,
          label,
          cluster: dataset.clusters[i] ?? 0,
          category: paper?.category,
          year: paper?.year,
        });
        if (results.length >= 28) break;
      }
    }
    return results;
  }, [dataset, searchText]);

  const handleRandomQuery = () => {
    const next = (resolvedId + 37 + Math.floor(dataset.count * 0.17)) % dataset.count;
    onSelectQuery(next);
  };

  const handleFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      setByoDraft(text.slice(0, 6000));
      onLoadByoText(text, file.name.replace(/\.(json|csv|txt)$/i, ''));
    };
    reader.readAsText(file);
  };

  return (
    <aside
      aria-label="Laboratory Controls"
      className="pointer-events-auto flex w-full flex-col gap-3 rounded-xl border border-slate-800/80 bg-[#0C1018]/92 p-3.5 shadow-2xl backdrop-blur-md lg:w-[318px]"
    >
      {/* Mode: EXPLORE */}
      {(mode === 'explore' || (mode === 'byo' && isCustomByo)) && (
        <>
          {/* Paper / Node Picker */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                {hasPapers ? 'Focus Specific Paper' : 'Focus Dataset Node'}
              </span>
              <button
                type="button"
                onClick={handleRandomQuery}
                className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] text-cyan-400 transition hover:bg-cyan-500/15"
              >
                <Shuffle className="h-3 w-3" />
                Random Paper
              </button>
            </div>

            <div className="relative">
              <div className="flex items-center gap-2 rounded-lg border border-slate-700/60 bg-[#07090E]/95 px-2.5 py-1.5 focus-within:border-cyan-400/70">
                <Search className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                <input
                  type="text"
                  value={dropdownOpen ? searchText : queryLabel}
                  onFocus={() => {
                    setSearchText('');
                    setDropdownOpen(true);
                  }}
                  onChange={(e) => {
                    setSearchText(e.target.value);
                    setDropdownOpen(true);
                  }}
                  onBlur={() => {
                    setTimeout(() => setDropdownOpen(false), 160);
                  }}
                  placeholder={hasPapers ? 'Filter by paper title, cs.CL, or ID...' : 'Filter node label...'}
                  aria-label="Filter paper or dataset node"
                  className="w-full bg-transparent font-mono text-xs text-slate-100 outline-none placeholder:text-slate-500"
                />
                {queryId !== null && (
                  <span className="shrink-0 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                    #{queryId}
                  </span>
                )}
              </div>

              {dropdownOpen && (
                <div className="va-scroll absolute left-0 right-0 top-full z-40 mt-1 max-h-52 overflow-y-auto rounded-lg border border-slate-700/70 bg-[#0A0E17] p-1 shadow-2xl">
                  {matchingItems.length === 0 ? (
                    <div className="px-2.5 py-2 font-mono text-[11px] text-slate-500">
                      No matching papers
                    </div>
                  ) : (
                    matchingItems.map((item) => {
                      const dotColor = getClusterColor(dataset, item.id, item.cluster);
                      return (
                        <button
                          key={item.id}
                          type="button"
                          onMouseDown={(e) => {
                            e.preventDefault();
                            onSelectQuery(item.id);
                            setDropdownOpen(false);
                          }}
                          className={`flex w-full items-center justify-between gap-2 rounded px-2 py-1.5 text-left font-mono text-xs transition ${
                            item.id === queryId
                              ? 'bg-cyan-500/20 text-cyan-300'
                              : 'text-slate-300 hover:bg-slate-800/80'
                          }`}
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            <span
                              className="h-2 w-2 shrink-0 rounded-full"
                              style={{ backgroundColor: dotColor }}
                            />
                            <span className="truncate">{item.label}</span>
                          </span>
                          <span className="shrink-0 text-[10px] text-slate-500">
                            {item.category ? `${item.category}${item.year ? ` · ${item.year}` : ''}` : `#${item.id}`}
                          </span>
                        </button>
                      );
                    })
                  )}
                </div>
              )}
            </div>

            <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400">
              <span className="truncate">{queryCluster}</span>
              <span className="font-mono text-[10px] text-slate-500">Click any 3D dot</span>
            </div>
          </div>

          {/* 6-Algorithm Switcher */}
          <div className="border-t border-slate-800/80 pt-2.5">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Vector Engine (6 Rust Indexes)
              </span>
              <span className="font-mono text-[10px]" style={{ color: algCfg.color }}>
                {algCfg.memoryFactorLabel}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-1 rounded-lg bg-[#07090E]/95 p-1">
              {ALGORITHM_ORDER.map((id) => {
                const cfg = ALGORITHM_CONFIGS[id];
                const active = id === algorithm;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => onChangeAlgorithm(id)}
                    className={`flex items-center justify-center gap-1 rounded-md px-1.5 py-1.5 font-mono text-[10px] font-medium transition ${
                      active
                        ? 'bg-slate-800 text-slate-100 shadow-sm ring-1 ring-slate-600/70'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <span
                      className="h-1.5 w-1.5 shrink-0 rounded-full"
                      style={{ backgroundColor: cfg.color }}
                    />
                    {cfg.shortLabel}
                  </button>
                );
              })}
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">
              {algCfg.description}
            </p>
          </div>

          {/* Tuning Parameter Slider */}
          <div className="border-t border-slate-800/80 pt-2.5">
            <div className="mb-1 flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                <SlidersHorizontal className="h-3 w-3 shrink-0" />
                <span className="truncate">{PARAM_PLAIN_LABELS[algorithm]}</span>
              </span>
              <span
                className="shrink-0 font-mono text-xs font-semibold tabular-nums"
                style={{ color: algCfg.color }}
              >
                {algorithm === 'brute_force' ? 'exact (100%)' : paramValue}
              </span>
            </div>
            <input
              type="range"
              min={algCfg.paramMin}
              max={algCfg.paramMax}
              step={algCfg.paramStep}
              value={paramValue}
              disabled={algorithm === 'brute_force'}
              onChange={(e) => onChangeParam(Number(e.target.value))}
              aria-label={`Tune ${algCfg.paramName}`}
              className="va-range w-full disabled:opacity-40"
            />
            <div className="mt-0.5 flex justify-between font-mono text-[10px] text-slate-500">
              <span>{algorithm === 'brute_force' ? 'Scan every paper' : `Faster (${algCfg.paramMin})`}</span>
              <span>{algorithm === 'brute_force' ? '100% recall' : `Higher Recall (${algCfg.paramMax})`}</span>
            </div>
            {algorithm === 'ivf_pq' && (
              <div className="mt-1.5 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1 font-mono text-[10px] text-amber-300">
                Voronoi cluster spheres illuminate as nprobe expands
              </div>
            )}
          </div>

          {/* Layer Toggles */}
          <div className="border-t border-slate-800/80 pt-2.5">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                <Layers className="h-3 w-3" />
                3D Graph Layers
              </span>
              <span className="font-mono text-[10px] text-slate-500">
                {algorithm === 'hnsw' ? `L0–L${dataset.topology.max_layer} skip map` : 'Flat L0'}
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {Array.from({ length: dataset.topology.max_layer + 1 }, (_, l) => {
                const enabled = algorithm === 'hnsw' ? visibleLayers[l] : l === 0;
                const disabled = algorithm !== 'hnsw' && l > 0;
                return (
                  <button
                    key={l}
                    type="button"
                    disabled={disabled}
                    onClick={() => onToggleLayer(l)}
                    className={`rounded-md border px-2 py-1 font-mono text-[11px] transition ${
                      disabled
                        ? 'cursor-not-allowed border-slate-800/60 bg-slate-900/30 text-slate-600'
                        : enabled
                        ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                        : 'border-slate-700/60 bg-slate-900/60 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    L{l}
                  </button>
                );
              })}
            </div>
          </div>
        </>
      )}

      {/* Mode: RACE */}
      {mode === 'race' && (
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
              <Zap className="h-3.5 w-3.5" />
              Simultaneous Engine Race
            </span>
          </div>
          <p className="text-xs leading-relaxed text-slate-300">
            Runs <span className="text-cyan-300">HNSW</span>,{' '}
            <span className="text-emerald-300">Vamana</span>, and{' '}
            <span className="text-amber-300">IVF-PQ</span> side-by-side on the exact same
            query. Scrub the timeline below to compare hop efficiency.
          </p>
          <div className="space-y-1.5 rounded-lg border border-slate-800 bg-[#07090E] p-2.5 font-mono text-[11px]">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-cyan-300">
                <span className="h-2.5 w-2.5 rounded-full bg-cyan-400" /> HNSW
              </span>
              <span className="text-slate-400">ef_search={ALGORITHM_CONFIGS.hnsw.defaultParam}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-emerald-300">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" /> Vamana
              </span>
              <span className="text-slate-400">L={ALGORITHM_CONFIGS.vamana.defaultParam}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-amber-300">
                <span className="h-2.5 w-2.5 rounded-full bg-amber-400" /> IVF-PQ
              </span>
              <span className="text-slate-400">nprobe={ALGORITHM_CONFIGS.ivf_pq.defaultParam}</span>
            </div>
          </div>
          <button
            type="button"
            onClick={onReplayRace}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-cyan-400/50 bg-cyan-500/20 px-3 py-2 font-mono text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/30"
          >
            <Zap className="h-3.5 w-3.5" />
            Replay Engine Race
          </button>
        </div>
      )}

      {/* Mode: FILTER LAB */}
      {mode === 'filter_lab' && (
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
              <Filter className="h-3.5 w-3.5" />
              Why Permission Filters Break AI
            </span>
          </div>
          <p className="text-xs leading-relaxed text-slate-300">
            Restrict search to one research category (~12% of papers). Watch{' '}
            <span className="text-rose-300">Post-Filtering</span> stall while{' '}
            <span className="text-emerald-300">Inline ACORN</span> walks disallowed bridge nodes to
            recover full accuracy.
          </p>

          <div>
            <label
              htmlFor="filter-cluster-select"
              className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-slate-400"
            >
              Allowed Topic / Tenant Filter
            </label>
            <select
              id="filter-cluster-select"
              value={filterClusterId}
              onChange={(e) => onChangeFilterCluster(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#07090E] px-2.5 py-2 font-mono text-xs text-slate-100 outline-none focus:border-cyan-400"
            >
              {clusterNames.map((name, idx) => (
                <option key={idx} value={idx}>
                  {name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <span className="mb-1.5 block font-mono text-[10px] uppercase tracking-wider text-slate-400">
              3D Traversal Strategy
            </span>
            <div className="grid grid-cols-2 gap-1 rounded-lg bg-[#07090E] p-1">
              <button
                type="button"
                onClick={() => onChangeFilterStrategy('naive_post_filter')}
                className={`rounded-md px-2 py-1.5 font-mono text-[10px] font-medium transition ${
                  filterStrategy === 'naive_post_filter'
                    ? 'bg-rose-500/20 text-rose-200 ring-1 ring-rose-400/50'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Naive Post-Filter
              </button>
              <button
                type="button"
                onClick={() => onChangeFilterStrategy('inline_acorn')}
                className={`rounded-md px-2 py-1.5 font-mono text-[10px] font-medium transition ${
                  filterStrategy === 'inline_acorn'
                    ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/50'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Inline ACORN
              </button>
            </div>
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between font-mono text-[10px]">
              <span className="uppercase tracking-wider text-slate-400">Beam Width (ef_search)</span>
              <span className="text-cyan-300 tabular-nums">{filterEf}</span>
            </div>
            <input
              type="range"
              min={10}
              max={96}
              step={2}
              value={filterEf}
              onChange={(e) => onChangeFilterEf(Number(e.target.value))}
              aria-label="Filter Lab ef_search"
              className="va-range w-full"
            />
          </div>

          <div className="grid grid-cols-2 gap-x-2 gap-y-1 border-t border-slate-800/80 pt-2 font-mono text-[10px] text-slate-400">
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-cyan-400" /> Allowed Paper
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-amber-400" /> Bridge Node
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-emerald-400" /> Top Match
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-slate-600" /> Filtered Out
            </span>
          </div>
        </div>
      )}

      {/* Mode: BUILD LAB */}
      {mode === 'build_lab' && (
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
              <GitBranch className="h-3.5 w-3.5" />
              Index Construction X-Ray
            </span>
          </div>

          <div className="grid grid-cols-2 gap-1 rounded-lg bg-[#07090E] p-1">
            <button
              type="button"
              onClick={() => onChangeBuildLabKind('vamana')}
              className={`rounded-md px-2 py-1.5 font-mono text-[10px] font-medium transition ${
                buildLabKind === 'vamana'
                  ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/50'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Vamana RobustPrune
            </button>
            <button
              type="button"
              onClick={() => onChangeBuildLabKind('hnsw')}
              className={`rounded-md px-2 py-1.5 font-mono text-[10px] font-medium transition ${
                buildLabKind === 'hnsw'
                  ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/50'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              HNSW 6-Stage
            </button>
          </div>

          {buildLabKind === 'vamana' ? (
            <div className="space-y-2.5">
              <p className="text-xs leading-relaxed text-slate-300">
                Compare Vamana&apos;s two-pass <code className="text-emerald-300">RobustPrune</code>:
                Pass 2 (<span className="text-emerald-300">α={vamanaPruneDiff.pass2_alpha}</span>)
                cuts redundant short edges and adds long-range highway links.
              </p>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => onChangeVamanaPass(1)}
                  className={`rounded-lg border px-2.5 py-2 font-mono text-xs transition ${
                    vamanaPass === 1
                      ? 'border-sky-400/60 bg-sky-500/15 text-sky-200'
                      : 'border-slate-800 bg-[#07090E] text-slate-400'
                  }`}
                >
                  Pass 1 (α={vamanaPruneDiff.pass1_alpha.toFixed(1)})
                </button>
                <button
                  type="button"
                  onClick={() => onChangeVamanaPass(2)}
                  className={`rounded-lg border px-2.5 py-2 font-mono text-xs transition ${
                    vamanaPass === 2
                      ? 'border-emerald-400/60 bg-emerald-500/15 text-emerald-200'
                      : 'border-slate-800 bg-[#07090E] text-slate-400'
                  }`}
                >
                  Pass 2 (α={vamanaPruneDiff.pass2_alpha.toFixed(1)})
                </button>
              </div>
              <div className="space-y-1 font-mono text-[10px] text-slate-400">
                <div className="flex items-center gap-2">
                  <span className="h-0.5 w-4 bg-rose-400" />
                  Pruned short edges ({vamanaPruneDiff.pruned_edges.length})
                </div>
                <div className="flex items-center gap-2">
                  <span className="h-0.5 w-4 bg-emerald-400" />
                  New highway links ({vamanaPruneDiff.added_edges.length})
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-2.5">
              <p className="text-xs leading-relaxed text-slate-300">
                Scrub HNSW incremental insertion across 6 stages as papers populate Layer 0 and
                promote to upper skip-layers.
              </p>
              <div>
                <div className="mb-1 flex justify-between font-mono text-[10px] text-slate-400">
                  <span>Insertion Stage</span>
                  <span className="text-cyan-300">
                    Stage {hnswBuildStageIndex + 1} / {hnswBuildStages.length}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, hnswBuildStages.length - 1)}
                  step={1}
                  value={hnswBuildStageIndex}
                  onChange={(e) => onChangeHnswBuildStage(Number(e.target.value))}
                  aria-label="HNSW build stage scrubber"
                  className="va-range w-full"
                />
              </div>
            </div>
          )}
        </div>
      )}

      {/* Mode: BYO */}
      {mode === 'byo' && (
        <div className="space-y-2.5 border-t border-slate-800/80 pt-2.5">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-violet-300">
              <Upload className="h-3.5 w-3.5" />
              Bring Your Own Vectors
            </span>
            {isCustomByo && (
              <button
                type="button"
                onClick={onResetBaseDataset}
                className="inline-flex items-center gap-1 rounded border border-slate-700 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 hover:border-cyan-400/50 hover:text-cyan-300"
              >
                <RotateCcw className="h-2.5 w-2.5" />
                Restore ArXiv
              </button>
            )}
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const file = e.dataTransfer.files?.[0];
              if (file) handleFile(file);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`cursor-pointer rounded-lg border border-dashed p-3 text-center transition ${
              dragActive
                ? 'border-cyan-400 bg-cyan-500/10'
                : 'border-slate-700 bg-[#07090E]/85 hover:border-slate-500'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,.csv,.txt"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFile(file);
              }}
            />
            <div className="font-mono text-[11px] text-slate-200">
              Drop <code className="text-cyan-300">.json</code> or{' '}
              <code className="text-cyan-300">.csv</code> embeddings
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-slate-500">
              Projects to 3D via in-browser PCA power iteration
            </div>
          </div>

          <div className="flex flex-wrap gap-1">
            <button
              type="button"
              onClick={() => onLoadSampleManifold('gaussian_16d')}
              className="rounded border border-slate-800 bg-slate-900/90 px-2 py-1 font-mono text-[10px] text-slate-300 hover:border-cyan-400/50 hover:text-cyan-200"
            >
              16D Clusters
            </button>
            <button
              type="button"
              onClick={() => onLoadSampleManifold('swiss_roll')}
              className="rounded border border-slate-800 bg-slate-900/90 px-2 py-1 font-mono text-[10px] text-slate-300 hover:border-cyan-400/50 hover:text-cyan-200"
            >
              6D Swiss Roll
            </button>
            <button
              type="button"
              onClick={() => onLoadSampleManifold('semantic_csv')}
              className="rounded border border-slate-800 bg-slate-900/90 px-2 py-1 font-mono text-[10px] text-slate-300 hover:border-cyan-400/50 hover:text-cyan-200"
            >
              Concept CSV
            </button>
          </div>

          <textarea
            rows={3}
            value={byoDraft}
            onChange={(e) => setByoDraft(e.target.value)}
            placeholder="Or paste CSV rows (label,x1,x2,x3...) or JSON [[...], [...]]"
            aria-label="Paste custom JSON or CSV vectors"
            className="w-full rounded-lg border border-slate-800 bg-[#07090E] p-2 font-mono text-[10px] text-slate-200 outline-none focus:border-cyan-400/70"
          />
          <button
            type="button"
            disabled={!byoDraft.trim()}
            onClick={() => onLoadByoText(byoDraft, 'Pasted Vectors')}
            className="w-full rounded-lg border border-violet-400/50 bg-violet-500/20 px-3 py-1.5 font-mono text-xs font-medium text-violet-200 transition hover:bg-violet-500/30 disabled:opacity-40"
          >
            Project with PCA &amp; Build Index
          </button>

          {byoError && (
            <div className="rounded border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 font-mono text-[10px] text-rose-300">
              {byoError}
            </div>
          )}
        </div>
      )}
    </aside>
  );
};
