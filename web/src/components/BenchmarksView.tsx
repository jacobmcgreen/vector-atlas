import React, { useMemo } from 'react';
import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type BenchmarkSuite,
  type SweepPoint,
} from '../types/contracts';
import { formatBytes } from '../utils/pareto';
import { ParetoChart } from './ParetoChart';

interface BenchmarksViewProps {
  benchmarks: BenchmarkSuite;
}

interface EngineSummaryRow {
  algorithm: AlgorithmId;
  label: string;
  color: string;
  peakRecall: number;
  peakQps: number;
  memoryBytes: number;
  compressionRatio: number;
  buildTimeMs: number;
  summary: string;
}

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({ benchmarks }) => {
  const rows = useMemo<EngineSummaryRow[]>(() => {
    const rawPoint = benchmarks.points.find((p) => p.algorithm === 'brute_force');
    const rawMemory = rawPoint?.memory_bytes ?? benchmarks.num_vectors * benchmarks.dim * 4;

    return ALGORITHM_ORDER.map((alg) => {
      const pts = benchmarks.points.filter((p) => p.algorithm === alg);
      const cfg = ALGORITHM_CONFIGS[alg];
      if (pts.length === 0) {
        return {
          algorithm: alg,
          label: cfg.label,
          color: cfg.color,
          peakRecall: 0,
          peakQps: 0,
          memoryBytes: 0,
          compressionRatio: 1,
          buildTimeMs: 0,
          summary: cfg.summary,
        };
      }
      const bestRecall = pts.reduce((a: SweepPoint, b) =>
        b.recall_at_10 > a.recall_at_10 ? b : a
      );
      const bestQps = pts.reduce((a: SweepPoint, b) => (b.qps > a.qps ? b : a));
      const minMem = Math.min(...pts.map((p) => p.memory_bytes));
      return {
        algorithm: alg,
        label: cfg.label,
        color: cfg.color,
        peakRecall: bestRecall.recall_at_10,
        peakQps: bestQps.qps,
        memoryBytes: minMem,
        compressionRatio: minMem > 0 ? rawMemory / minMem : 1,
        buildTimeMs: bestRecall.build_time_ms,
        summary: cfg.summary,
      };
    });
  }, [benchmarks]);

  return (
    <div className="space-y-8">
      <header className="space-y-2">
        <h1 className="text-2xl font-medium tracking-tight text-zinc-100">
          Native Rust Benchmarks
        </h1>
        <p className="max-w-2xl text-sm leading-relaxed text-zinc-400">
          Measured natively with <code className="font-mono text-xs text-zinc-300">ann-bench</code>{' '}
          on {benchmarks.num_vectors.toLocaleString()} base vectors and{' '}
          {benchmarks.num_queries.toLocaleString()} held-out queries ({benchmarks.dim}d{' '}
          {benchmarks.metric}, {benchmarks.dataset_name}) using SIMD kernels (aarch64 NEON /
          x86_64 AVX2 / WASM simd128) verified against exact brute-force ground truth.
        </p>
      </header>

      <ParetoChart benchmarks={benchmarks} />

      <div className="overflow-x-auto rounded-lg border border-zinc-800/80 bg-[#111114]">
        <table className="w-full min-w-[680px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-zinc-800/80 font-mono text-[11px] uppercase tracking-wider text-zinc-500">
              <th className="px-4 py-3 font-medium">Index</th>
              <th className="px-4 py-3 font-medium">Peak Recall@10</th>
              <th className="px-4 py-3 font-medium">Peak QPS</th>
              <th className="px-4 py-3 font-medium">Memory</th>
              <th className="px-4 py-3 font-medium">vs Raw</th>
              <th className="px-4 py-3 font-medium">Build</th>
              <th className="px-4 py-3 font-medium">Architecture</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/60">
            {rows.map((row) => (
              <tr key={row.algorithm} className="text-zinc-300">
                <td className="whitespace-nowrap px-4 py-3 font-medium text-zinc-100">
                  <span className="inline-flex items-center gap-2">
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: row.color }}
                    />
                    {row.label}
                  </span>
                </td>
                <td className="whitespace-nowrap px-4 py-3 font-mono tabular-nums">
                  {(row.peakRecall * 100).toFixed(2)}%
                </td>
                <td className="whitespace-nowrap px-4 py-3 font-mono tabular-nums">
                  {Math.round(row.peakQps).toLocaleString()}
                </td>
                <td className="whitespace-nowrap px-4 py-3 font-mono tabular-nums">
                  {formatBytes(row.memoryBytes)}
                </td>
                <td className="whitespace-nowrap px-4 py-3 font-mono text-zinc-400 tabular-nums">
                  {row.compressionRatio >= 1.5
                    ? `${row.compressionRatio.toFixed(1)}× smaller`
                    : `${(1 / Math.max(0.01, row.compressionRatio)).toFixed(2)}×`}
                </td>
                <td className="whitespace-nowrap px-4 py-3 font-mono text-zinc-400 tabular-nums">
                  {row.buildTimeMs >= 1000
                    ? `${(row.buildTimeMs / 1000).toFixed(2)}s`
                    : `${row.buildTimeMs.toFixed(0)} ms`}
                </td>
                <td className="px-4 py-3 text-zinc-400">{row.summary}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="rounded-lg border border-zinc-800/80 bg-[#111114] p-4 sm:p-5">
        <div className="mb-2 flex items-center justify-between gap-2">
          <span className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
            Reproduce Locally
          </span>
          <a
            href="https://github.com/jacobmcgreen/vector-atlas"
            target="_blank"
            rel="noopener noreferrer"
            className="font-mono text-[11px] text-zinc-400 transition-colors hover:text-zinc-200"
          >
            8 Rust crates on GitHub ↗
          </a>
        </div>
        <pre className="overflow-x-auto font-mono text-xs leading-relaxed text-zinc-300">
          {`cargo test --workspace
cargo run --release -p ann-bench -- --dataset data/glove100_50k.vbin --queries 1000 --metric cosine --verify`}
        </pre>
      </div>
    </div>
  );
};
