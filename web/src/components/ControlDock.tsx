import React, { useMemo, useState } from 'react';
import {
  ALGORITHM_CONFIGS,
  type AlgorithmId,
  type Dataset3D,
} from '../types/contracts';
import { CLUSTER_CATALOG } from '../engine/fallbackData';
import { Search, Shuffle, SlidersHorizontal, Layers } from 'lucide-react';

interface ControlDockProps {
  dataset: Dataset3D;
  algorithm: AlgorithmId;
  paramValue: number;
  queryId: number;
  visibleLayers: boolean[];
  onChangeAlgorithm: (alg: AlgorithmId) => void;
  onChangeParam: (val: number) => void;
  onSelectQuery: (nodeId: number) => void;
  onToggleLayer: (layer: number) => void;
}

const ALGORITHMS: AlgorithmId[] = ['hnsw', 'vamana', 'ivf_pq', 'brute_force'];

export const ControlDock: React.FC<ControlDockProps> = ({
  dataset,
  algorithm,
  paramValue,
  queryId,
  visibleLayers,
  onChangeAlgorithm,
  onChangeParam,
  onSelectQuery,
  onToggleLayer,
}) => {
  const [searchText, setSearchText] = useState('');
  const [dropdownOpen, setDropdownOpen] = useState(false);

  const algCfg = ALGORITHM_CONFIGS[algorithm];
  const queryLabel = dataset.labels[queryId] ?? `#${queryId}`;
  const queryClusterId = dataset.clusters[queryId] ?? 0;
  const queryCluster = dataset.name.includes('fallback')
    ? CLUSTER_CATALOG[queryClusterId % CLUSTER_CATALOG.length]?.name ??
      `Cluster #${queryClusterId + 1}`
    : `Semantic Cluster #${queryClusterId + 1}`;

  const matchingWords = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    const results: { id: number; label: string; cluster: number }[] = [];
    for (let i = 0; i < dataset.count; i++) {
      const label = dataset.labels[i];
      if (!q || label.toLowerCase().includes(q)) {
        results.push({ id: i, label, cluster: dataset.clusters[i] ?? 0 });
        if (results.length >= 28) break;
      }
    }
    return results;
  }, [dataset, searchText]);

  const handleRandomQuery = () => {
    const next = (queryId + 37 + Math.floor(dataset.count * 0.17)) % dataset.count;
    onSelectQuery(next);
  };

  return (
    <aside
      aria-label="Query and Index Controls"
      className="pointer-events-auto flex w-full flex-col gap-3 rounded-xl border border-slate-700/40 bg-[#10141E]/88 p-3.5 shadow-2xl backdrop-blur-md lg:w-[308px]"
    >
      {/* Query Picker */}
      <div>
        <div className="mb-1.5 flex items-center justify-between">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Query Vector
          </span>
          <button
            type="button"
            onClick={handleRandomQuery}
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] text-sky-400 transition hover:bg-sky-500/15"
          >
            <Shuffle className="h-3 w-3" />
            Next
          </button>
        </div>

        <div className="relative">
          <div className="flex items-center gap-2 rounded-lg border border-slate-700/60 bg-[#090B10]/90 px-2.5 py-1.5 focus-within:border-sky-400/70">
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
              placeholder="Search word label..."
              aria-label="Search query vector word"
              className="w-full bg-transparent font-mono text-xs text-slate-100 outline-none placeholder:text-slate-500"
            />
            <span className="shrink-0 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
              #{queryId}
            </span>
          </div>

          {dropdownOpen && (
            <div className="va-scroll absolute left-0 right-0 top-full z-40 mt-1 max-h-48 overflow-y-auto rounded-lg border border-slate-700/70 bg-[#0D111A] p-1 shadow-2xl">
              {matchingWords.length === 0 ? (
                <div className="px-2.5 py-2 font-mono text-[11px] text-slate-500">
                  No matching vectors
                </div>
              ) : (
                matchingWords.map((item) => {
                  const cMeta = CLUSTER_CATALOG[item.cluster % CLUSTER_CATALOG.length];
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onMouseDown={(e) => {
                        e.preventDefault();
                        onSelectQuery(item.id);
                        setDropdownOpen(false);
                      }}
                      className={`flex w-full items-center justify-between rounded px-2 py-1 text-left font-mono text-xs transition ${
                        item.id === queryId
                          ? 'bg-sky-500/20 text-sky-300'
                          : 'text-slate-300 hover:bg-slate-800/80'
                      }`}
                    >
                      <span className="flex items-center gap-2 truncate">
                        <span
                          className="h-2 w-2 shrink-0 rounded-full"
                          style={{ backgroundColor: cMeta?.color ?? '#38BDF8' }}
                        />
                        <span className="truncate">{item.label}</span>
                      </span>
                      <span className="text-[10px] text-slate-500">#{item.id}</span>
                    </button>
                  );
                })
              )}
            </div>
          )}
        </div>

        <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400">
          <span className="truncate">Domain: {queryCluster}</span>
          <span className="font-mono text-[10px] text-slate-500">Tap any 3D node</span>
        </div>
      </div>

      {/* Algorithm Switcher */}
      <div className="border-t border-slate-800/80 pt-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Index Algorithm
          </span>
          <span
            className="font-mono text-[10px]"
            style={{ color: algCfg.color }}
          >
            {algCfg.shortLabel}
          </span>
        </div>
        <div className="grid grid-cols-4 gap-1 rounded-lg bg-[#090B10]/90 p-1">
          {ALGORITHMS.map((id) => {
            const cfg = ALGORITHM_CONFIGS[id];
            const active = id === algorithm;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onChangeAlgorithm(id)}
                className={`rounded-md px-1.5 py-1.5 font-mono text-[11px] font-medium transition ${
                  active
                    ? 'bg-slate-800 text-slate-100 shadow-sm ring-1 ring-slate-600/70'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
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
        <div className="mb-1 flex items-center justify-between">
          <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            <SlidersHorizontal className="h-3 w-3" />
            {algCfg.paramName}
          </span>
          <span className="font-mono text-xs font-semibold text-sky-300 tabular-nums">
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
          <span>{algorithm === 'brute_force' ? 'Scan all' : `Fast (${algCfg.paramMin})`}</span>
          <span>{algorithm === 'brute_force' ? 'Exact' : `Accurate (${algCfg.paramMax})`}</span>
        </div>
      </div>

      {/* Layer Toggles & Legend */}
      <div className="border-t border-slate-800/80 pt-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            <Layers className="h-3 w-3" />
            Graph Layers
          </span>
          <span className="font-mono text-[10px] text-slate-500">
            {algorithm === 'hnsw' ? `L0–L${dataset.topology.max_layer}` : 'L0 flat'}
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
                    ? 'border-sky-500/50 bg-sky-500/15 text-sky-300'
                    : 'border-slate-700/60 bg-slate-900/60 text-slate-400 hover:text-slate-200'
                }`}
              >
                L{l}
              </button>
            );
          })}
        </div>

        <div className="mt-2.5 grid grid-cols-2 gap-x-2 gap-y-1 font-mono text-[10px] text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-white" /> Query Node
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" /> Top-K Result
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-sky-400" /> Visited Hop
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" /> Layer Descend
          </span>
        </div>
      </div>
    </aside>
  );
};
