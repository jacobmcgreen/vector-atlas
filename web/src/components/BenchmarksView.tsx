import React, { useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type BenchmarkSuite,
  type EngineMode,
  type SweepPoint,
} from '../types/contracts';
import { formatBytes } from '../utils/pareto';
import { ParetoChart } from './ParetoChart';

export interface LiveWasmBenchRow {
  algorithm: AlgorithmId;
  paramLabel: string;
  recallAt10: number;
  qps: number;
  avgLatencyMs: number;
  avgEvals: number;
  memoryBytes: number;
}

export interface BenchmarksViewProps {
  benchmarks: BenchmarkSuite;
  engineMode: EngineMode;
  datasetCount: number;
  autoRunSignal?: number;
  onRunLiveBench: () => Promise<LiveWasmBenchRow[]>;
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

function formatLiveLatency(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '<0.01 ms';
  if (ms < 1) return `${ms.toFixed(3)} ms`;
  return `${ms.toFixed(2)} ms`;
}

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({
  benchmarks,
  engineMode,
  datasetCount,
  autoRunSignal = 0,
  onRunLiveBench,
}) => {
  const [liveRows, setLiveRows] = useState<LiveWasmBenchRow[] | null>(null);
  const [liveDatasetCount, setLiveDatasetCount] = useState<number | null>(null);
  const [isRunningLive, setIsRunningLive] = useState(false);
  const [liveError, setLiveError] = useState<string | null>(null);
  const lastAutoSignalRef = React.useRef<number>(0);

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

  const handleRunLive = React.useCallback(async () => {
    setIsRunningLive(true);
    setLiveError(null);
    try {
      const results = await onRunLiveBench();
      setLiveRows(results);
      setLiveDatasetCount(datasetCount);
    } catch (err) {
      setLiveError(err instanceof Error ? err.message : 'Failed to run live browser benchmark.');
    } finally {
      setIsRunningLive(false);
    }
  }, [onRunLiveBench, datasetCount]);

  React.useEffect(() => {
    if (autoRunSignal > 0 && autoRunSignal !== lastAutoSignalRef.current) {
      lastAutoSignalRef.current = autoRunSignal;
      void handleRunLive();
    }
  }, [autoRunSignal, handleRunLive]);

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

      <section
        aria-label="Live browser benchmark"
        className="rounded-lg border border-zinc-800/80 bg-[#111114]"
      >
        <div className="flex flex-col justify-between gap-4 p-4 sm:flex-row sm:items-center sm:p-5">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2.5">
              <h2 className="text-sm font-medium text-zinc-100">Run Live Browser Benchmark</h2>
              <span className="rounded border border-zinc-800 bg-zinc-900/70 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                {engineMode === 'wasm' ? 'Rust WASM · SIMD128' : 'JS Fallback'} ·{' '}
                {datasetCount.toLocaleString()} vectors
              </span>
            </div>
            <p className="text-xs leading-relaxed text-zinc-400">
              Measures real single-threaded throughput, latency, distance evaluations, and Recall@10
              on your device across all 6 indexes.
            </p>
          </div>

          <button
            type="button"
            onClick={() => void handleRunLive()}
            disabled={isRunningLive}
            className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-md bg-zinc-100 px-3.5 py-2 text-xs font-medium text-zinc-950 transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{isRunningLive ? 'Running benchmark...' : 'Run Live WASM Benchmark'}</span>
          </button>
        </div>

        {liveError && (
          <div className="border-t border-zinc-800/80 px-4 py-3 text-xs text-rose-300 sm:px-5">
            {liveError}
          </div>
        )}

        {liveRows && liveRows.length > 0 && (
          <div className="overflow-x-auto border-t border-zinc-800/80">
            <table className="w-full min-w-[640px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-800/80 font-mono text-[11px] uppercase tracking-wider text-zinc-500">
                  <th className="px-4 py-2.5 font-medium">Index</th>
                  <th className="px-4 py-2.5 font-medium">Param</th>
                  <th className="px-4 py-2.5 font-medium">Recall@10</th>
                  <th className="px-4 py-2.5 font-medium">QPS</th>
                  <th className="px-4 py-2.5 font-medium">Avg Latency</th>
                  <th className="px-4 py-2.5 font-medium">Evals / Query</th>
                  <th className="px-4 py-2.5 font-medium">RAM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/60">
                {liveRows.map((row) => {
                  const cfg = ALGORITHM_CONFIGS[row.algorithm];
                  return (
                    <tr key={row.algorithm} className="text-zinc-300">
                      <td className="whitespace-nowrap px-4 py-2.5 font-medium text-zinc-100">
                        <span className="inline-flex items-center gap-2">
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: cfg?.color ?? '#38BDF8' }}
                          />
                          {cfg?.label ?? row.algorithm}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 font-mono text-zinc-400">
                        {row.paramLabel}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 font-mono tabular-nums">
                        {(row.recallAt10 * 100).toFixed(1)}%
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 font-mono text-sky-300 tabular-nums">
                        {Math.round(row.qps).toLocaleString()}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 font-mono tabular-nums">
                        {formatLiveLatency(row.avgLatencyMs)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 font-mono text-zinc-400 tabular-nums">
                        {Math.round(row.avgEvals).toLocaleString()}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 font-mono text-zinc-400 tabular-nums">
                        {formatBytes(row.memoryBytes)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {liveDatasetCount !== null && liveDatasetCount !== datasetCount && (
              <div className="border-t border-zinc-800/60 px-4 py-2 text-[11px] text-zinc-500">
                Measured on {liveDatasetCount.toLocaleString()} vectors. Active corpus now has{' '}
                {datasetCount.toLocaleString()} vectors — re-run to refresh.
              </div>
            )}
          </div>
        )}
      </section>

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
