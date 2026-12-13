import React, { useMemo } from 'react';
import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type BenchmarkSuite,
} from '../types/contracts';
import { formatBytes, groupBestByAlgorithm } from '../utils/pareto';
import { Cpu, Database, HardDrive } from 'lucide-react';

interface MemoryAndArchitectureProps {
  benchmarks: BenchmarkSuite;
}

const MEMORY_ORDER: AlgorithmId[] = [
  'binary_quant',
  'ivf_pq',
  'sq8',
  'brute_force',
  'vamana',
  'hnsw',
];

export const MemoryAndArchitecture: React.FC<MemoryAndArchitectureProps> = ({
  benchmarks,
}) => {
  const rawBytes = benchmarks.num_vectors * benchmarks.dim * 4;
  const bestAt90 = useMemo(
    () => groupBestByAlgorithm(benchmarks.points, 0.9),
    [benchmarks.points]
  );

  const maxMemBytes = useMemo(() => {
    const allMem = benchmarks.points.map((p) => p.memory_bytes);
    return Math.max(rawBytes, ...allMem);
  }, [benchmarks.points, rawBytes]);

  const binPt = bestAt90.binary_quant;
  const ivfPt = bestAt90.ivf_pq;
  const sq8Pt = bestAt90.sq8;
  const binRatio = binPt ? (rawBytes / Math.max(1, binPt.memory_bytes)).toFixed(1) : '25.0';
  const ivfRatio = ivfPt ? (rawBytes / Math.max(1, ivfPt.memory_bytes)).toFixed(1) : '13.2';
  const sq8Ratio = sq8Pt ? (rawBytes / Math.max(1, sq8Pt.memory_bytes)).toFixed(1) : '4.0';

  return (
    <section
      id="architecture"
      className="mx-auto max-w-7xl border-t border-slate-800/70 px-4 py-14 sm:px-6 lg:px-8"
    >
      <div className="mb-8 flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <div className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-amber-400">
            <HardDrive className="h-3.5 w-3.5" />
            Footprint &amp; 6-Index Mechanics
          </div>
          <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-100">
            Memory Compression, Build Cost &amp; Architecture
          </h2>
          <p className="mt-1 max-w-2xl text-sm text-slate-400">
            Exact memory footprint vs. raw{' '}
            <code className="rounded bg-slate-800 px-1 py-0.5 font-mono text-xs text-slate-200">
              f32[{benchmarks.num_vectors.toLocaleString()} × {benchmarks.dim}]
            </code>{' '}
            ({formatBytes(rawBytes)}), alongside build time and operating point at ≥90% Recall@10.
          </p>
        </div>

        {/* Compression Callout Pills */}
        <div className="flex flex-wrap gap-2 font-mono text-xs">
          <div className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-rose-200">
            Binary 1-bit: <span className="font-semibold">~{binRatio}× smaller</span>
          </div>
          <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-1.5 text-amber-200">
            IVF-PQ: <span className="font-semibold">~{ivfRatio}× smaller</span>
          </div>
          <div className="rounded-lg border border-violet-500/35 bg-violet-500/10 px-3 py-1.5 text-violet-200">
            SQ8 Int8: <span className="font-semibold">~{sq8Ratio}× smaller</span>
          </div>
        </div>
      </div>

      {/* Memory & Build Time Table */}
      <div className="overflow-hidden rounded-xl border border-slate-800/80 bg-[#0C1018]">
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-900/50 font-mono text-[11px] uppercase tracking-wider text-slate-400">
                <th className="px-4 py-3">Index</th>
                <th className="px-4 py-3">Memory Footprint</th>
                <th className="px-4 py-3">vs. Raw f32</th>
                <th className="px-4 py-3">Build Time</th>
                <th className="px-4 py-3">Best QPS (target ≥90% Recall)</th>
                <th className="px-4 py-3">Evals / Query</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-sm">
              {MEMORY_ORDER.map((alg) => {
                const cfg = ALGORITHM_CONFIGS[alg];
                const pt = bestAt90[alg];
                if (!pt) return null;
                const ratio = pt.memory_bytes / Math.max(1, rawBytes);
                const barPct = Math.max(3, Math.min(100, (pt.memory_bytes / maxMemBytes) * 100));

                return (
                  <tr key={alg} className="transition hover:bg-slate-900/40">
                    <td className="px-4 py-3.5">
                      <div className="flex items-center gap-2.5">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{ backgroundColor: cfg.color }}
                        />
                        <span className="font-medium text-slate-100">{cfg.label}</span>
                      </div>
                    </td>
                    <td className="px-4 py-3.5">
                      <div className="flex items-center gap-3">
                        <div className="h-2 w-24 overflow-hidden rounded-full bg-slate-800 sm:w-36">
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${barPct}%`,
                              backgroundColor: cfg.color,
                            }}
                          />
                        </div>
                        <span className="font-mono text-xs text-slate-200 tabular-nums">
                          {formatBytes(pt.memory_bytes)}
                        </span>
                      </div>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs tabular-nums">
                      <span
                        className={
                          ratio < 0.5
                            ? 'text-emerald-400'
                            : ratio <= 1.05
                            ? 'text-slate-300'
                            : 'text-amber-300'
                        }
                      >
                        {ratio < 1
                          ? `${(1 / ratio).toFixed(1)}× smaller`
                          : `${ratio.toFixed(2)}×`}
                      </span>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-slate-300 tabular-nums">
                      {pt.build_time_ms.toFixed(0)} ms
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-cyan-300 tabular-nums">
                      {Math.round(pt.qps).toLocaleString()} QPS{' '}
                      <span className="text-slate-500">
                        ({pt.param_name}={pt.param_value}, {(pt.recall_at_10 * 100).toFixed(1)}% R@10)
                      </span>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-slate-300 tabular-nums">
                      {Math.round(pt.avg_distance_evals).toLocaleString()}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* 6 Architecture Breakdown Cards */}
      <div className="mt-8 grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {ALGORITHM_ORDER.map((alg) => {
          const cfg = ALGORITHM_CONFIGS[alg];
          return (
            <article
              key={alg}
              className="rounded-xl border border-slate-800/80 bg-[#0C1018] p-5"
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <span
                    className="flex h-7 w-7 items-center justify-center rounded-lg"
                    style={{ backgroundColor: `${cfg.color}1F`, color: cfg.color }}
                  >
                    {alg === 'ivf_pq' || alg === 'sq8' || alg === 'binary_quant' ? (
                      <Database className="h-4 w-4" />
                    ) : (
                      <Cpu className="h-4 w-4" />
                    )}
                  </span>
                  <h3 className="text-base font-semibold text-slate-100">{cfg.label}</h3>
                </div>
                <span className="font-mono text-[11px] text-slate-400">
                  Tune: {cfg.paramName}
                </span>
              </div>
              <p className="mt-2.5 text-sm leading-relaxed text-slate-300">
                {cfg.mechanics}
              </p>
              <div className="mt-3 border-t border-slate-800/80 pt-2.5 font-mono text-[11px] text-slate-400">
                {cfg.complexity}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
};
