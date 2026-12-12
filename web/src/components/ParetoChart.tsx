import React, { useMemo, useState } from 'react';
import {
  ALGORITHM_CONFIGS,
  type AlgorithmId,
  type BenchmarkSuite,
  type SweepPoint,
} from '../types/contracts';
import { computeParetoFrontier, formatBytes } from '../utils/pareto';
import { TrendingUp, Eye, EyeOff } from 'lucide-react';

interface ParetoChartProps {
  benchmarks: BenchmarkSuite;
}

const ALG_ORDER: AlgorithmId[] = ['hnsw', 'vamana', 'ivf_pq', 'brute_force'];

const SVG_W = 760;
const SVG_H = 400;
const PAD = { top: 26, right: 28, bottom: 48, left: 66 };

export const ParetoChart: React.FC<ParetoChartProps> = ({ benchmarks }) => {
  const [visibleAlgs, setVisibleAlgs] = useState<Record<AlgorithmId, boolean>>({
    hnsw: true,
    vamana: true,
    ivf_pq: true,
    brute_force: true,
  });
  const [zoomRecall, setZoomRecall] = useState(true);
  const [selectedPoint, setSelectedPoint] = useState<SweepPoint | null>(() => {
    return (
      benchmarks.points.find((p) => p.algorithm === 'hnsw' && p.recall_at_10 >= 0.94) ??
      benchmarks.points[0] ??
      null
    );
  });

  React.useEffect(() => {
    setSelectedPoint(
      benchmarks.points.find((p) => p.algorithm === 'hnsw' && p.recall_at_10 >= 0.94) ??
        benchmarks.points[0] ??
        null
    );
  }, [benchmarks]);

  const filteredPoints = useMemo(
    () => benchmarks.points.filter((p) => visibleAlgs[p.algorithm]),
    [benchmarks.points, visibleAlgs]
  );

  const frontier = useMemo(
    () => computeParetoFrontier(filteredPoints),
    [filteredPoints]
  );

  const { minLogQps, maxLogQps, minRecall } = useMemo(() => {
    const qpsVals = benchmarks.points.map((p) => Math.max(1, p.qps));
    const minQ = Math.min(...qpsVals);
    const maxQ = Math.max(...qpsVals);
    const minLog = Math.floor(Math.log10(minQ) * 2) / 2;
    const maxLog = Math.ceil(Math.log10(maxQ) * 2) / 2;
    return {
      minLogQps: Math.max(1, minLog - 0.1),
      maxLogQps: Math.max(minLog + 1, maxLog + 0.15),
      minRecall: zoomRecall ? 0.5 : 0.0,
    };
  }, [benchmarks.points, zoomRecall]);

  const plotW = SVG_W - PAD.left - PAD.right;
  const plotH = SVG_H - PAD.top - PAD.bottom;

  const toX = (recall: number) => {
    const clamped = Math.max(minRecall, Math.min(1.0, recall));
    return PAD.left + ((clamped - minRecall) / (1.0 - minRecall)) * plotW;
  };

  const toY = (qps: number) => {
    const logV = Math.log10(Math.max(1, qps));
    const norm = (logV - minLogQps) / (maxLogQps - minLogQps);
    return PAD.top + (1 - norm) * plotH;
  };

  const xTicks = useMemo(() => {
    return zoomRecall ? [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0] : [0.0, 0.25, 0.5, 0.75, 1.0];
  }, [zoomRecall]);

  const yTicks = useMemo(() => {
    const ticks: number[] = [];
    const startPow = Math.ceil(minLogQps);
    const endPow = Math.floor(maxLogQps);
    for (let p = startPow; p <= endPow; p++) {
      ticks.push(Math.pow(10, p));
    }
    return ticks;
  }, [minLogQps, maxLogQps]);

  const frontierPath = useMemo(() => {
    const visibleFrontier = frontier.filter((p) => p.recall_at_10 >= minRecall);
    if (visibleFrontier.length < 2) return '';
    return visibleFrontier
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.recall_at_10).toFixed(1)} ${toY(p.qps).toFixed(1)}`)
      .join(' ');
  }, [frontier, minRecall, minLogQps, maxLogQps]);

  const toggleAlg = (alg: AlgorithmId) => {
    setVisibleAlgs((prev) => ({ ...prev, [alg]: !prev[alg] }));
  };

  const activePt =
    selectedPoint && visibleAlgs[selectedPoint.algorithm]
      ? selectedPoint
      : filteredPoints[0] ?? null;

  return (
    <section
      id="benchmarks"
      className="mx-auto max-w-7xl px-4 py-14 sm:px-6 lg:px-8"
    >
      <div className="mb-6 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <div className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-sky-400">
            <TrendingUp className="h-3.5 w-3.5" />
            Pareto Frontier Analysis
          </div>
          <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-100">
            Recall@10 vs. Throughput (QPS)
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            {benchmarks.dataset_name} · {benchmarks.num_vectors.toLocaleString()} vectors ×{' '}
            {benchmarks.dim}d ({benchmarks.metric}) · {benchmarks.hardware}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {ALG_ORDER.map((alg) => {
            const cfg = ALGORITHM_CONFIGS[alg];
            const on = visibleAlgs[alg];
            return (
              <button
                key={alg}
                type="button"
                onClick={() => toggleAlg(alg)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 font-mono text-xs transition ${
                  on
                    ? 'border-slate-600/70 bg-slate-900/90 text-slate-100'
                    : 'border-slate-800 bg-slate-950/50 text-slate-500'
                }`}
              >
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: on ? cfg.color : '#475569' }}
                />
                {cfg.shortLabel}
                {on ? <Eye className="h-3 w-3 text-slate-400" /> : <EyeOff className="h-3 w-3" />}
              </button>
            );
          })}

          <button
            type="button"
            onClick={() => setZoomRecall((z) => !z)}
            className="rounded-lg border border-slate-700/70 bg-slate-900/80 px-2.5 py-1.5 font-mono text-xs text-sky-300 transition hover:border-sky-400/50"
          >
            {zoomRecall ? 'Zoom: 0.5–1.0' : 'Full: 0.0–1.0'}
          </button>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-12">
        {/* SVG Plot */}
        <div className="rounded-xl border border-slate-800 bg-[#0D111A] p-3 sm:p-4 lg:col-span-8">
          <svg
            viewBox={`0 0 ${SVG_W} ${SVG_H}`}
            className="h-auto w-full select-none"
            role="img"
            aria-label="Recall at 10 versus Queries Per Second scatter plot"
          >
            {/* Gridlines Y (log QPS) */}
            {yTicks.map((val) => {
              const y = toY(val);
              return (
                <g key={`y-${val}`}>
                  <line
                    x1={PAD.left}
                    y1={y}
                    x2={SVG_W - PAD.right}
                    y2={y}
                    stroke="rgba(148, 163, 184, 0.12)"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={PAD.left - 10}
                    y={y + 4}
                    textAnchor="end"
                    fill="#94A3B8"
                    fontSize="11"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {val >= 1000 ? `${val / 1000}k` : val}
                  </text>
                </g>
              );
            })}

            {/* Gridlines X (Recall) */}
            {xTicks.map((val) => {
              const x = toX(val);
              return (
                <g key={`x-${val}`}>
                  <line
                    x1={x}
                    y1={PAD.top}
                    x2={x}
                    y2={SVG_H - PAD.bottom}
                    stroke="rgba(148, 163, 184, 0.12)"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={x}
                    y={SVG_H - PAD.bottom + 18}
                    textAnchor="middle"
                    fill="#94A3B8"
                    fontSize="11"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {Math.round(val * 100)}%
                  </text>
                </g>
              );
            })}

            {/* Axes */}
            <line
              x1={PAD.left}
              y1={PAD.top}
              x2={PAD.left}
              y2={SVG_H - PAD.bottom}
              stroke="rgba(148, 163, 184, 0.3)"
            />
            <line
              x1={PAD.left}
              y1={SVG_H - PAD.bottom}
              x2={SVG_W - PAD.right}
              y2={SVG_H - PAD.bottom}
              stroke="rgba(148, 163, 184, 0.3)"
            />

            {/* Axis labels */}
            <text
              x={PAD.left + plotW / 2}
              y={SVG_H - 10}
              textAnchor="middle"
              fill="#CBD5E1"
              fontSize="11"
              fontFamily="JetBrains Mono, monospace"
            >
              Recall@10 (higher is more accurate →)
            </text>
            <text
              x={18}
              y={PAD.top + plotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 18 ${PAD.top + plotH / 2})`}
              fill="#CBD5E1"
              fontSize="11"
              fontFamily="JetBrains Mono, monospace"
            >
              Throughput QPS (log₁₀ scale →)
            </text>

            {/* Pareto frontier dashed envelope */}
            {frontierPath && (
              <path
                d={frontierPath}
                fill="none"
                stroke="#34D399"
                strokeWidth="1.5"
                strokeDasharray="5 4"
                opacity="0.65"
              />
            )}

            {/* Sweep curves per algorithm */}
            {ALG_ORDER.map((alg) => {
              if (!visibleAlgs[alg]) return null;
              const cfg = ALGORITHM_CONFIGS[alg];
              const pts = benchmarks.points
                .filter((p) => p.algorithm === alg && p.recall_at_10 >= minRecall)
                .sort((a, b) => a.recall_at_10 - b.recall_at_10);
              if (pts.length === 0) return null;

              const pathD = pts
                .map(
                  (p, idx) =>
                    `${idx === 0 ? 'M' : 'L'} ${toX(p.recall_at_10).toFixed(1)} ${toY(p.qps).toFixed(1)}`
                )
                .join(' ');

              return (
                <g key={alg}>
                  {pts.length > 1 && (
                    <path
                      d={pathD}
                      fill="none"
                      stroke={cfg.color}
                      strokeWidth="2.2"
                      strokeOpacity="0.82"
                    />
                  )}
                  {pts.map((pt) => {
                    const cx = toX(pt.recall_at_10);
                    const cy = toY(pt.qps);
                    const isSelected =
                      activePt &&
                      activePt.algorithm === pt.algorithm &&
                      activePt.param_value === pt.param_value;

                    return (
                      <g
                        key={`${pt.algorithm}-${pt.param_value}`}
                        onMouseEnter={() => setSelectedPoint(pt)}
                        onClick={() => setSelectedPoint(pt)}
                        className="cursor-pointer"
                      >
                        {/* Touch-friendly invisible hit target */}
                        <circle cx={cx} cy={cy} r={14} fill="transparent" />
                        {isSelected && (
                          <circle
                            cx={cx}
                            cy={cy}
                            r={9}
                            fill="none"
                            stroke={cfg.color}
                            strokeWidth="1.5"
                            opacity="0.7"
                          />
                        )}
                        <circle
                          cx={cx}
                          cy={cy}
                          r={isSelected ? 5.5 : 4.2}
                          fill={cfg.color}
                          stroke="#090B10"
                          strokeWidth="1.5"
                        />
                      </g>
                    );
                  })}
                </g>
              );
            })}
          </svg>

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5 font-mono text-[11px] text-slate-400">
            <span className="flex items-center gap-2">
              <span className="inline-block h-0.5 w-5 border-t-2 border-dashed border-emerald-400" />
              Pareto-optimal frontier (upper-right = faster &amp; more accurate)
            </span>
            <span>Tap or hover any point to inspect sweep parameters</span>
          </div>
        </div>

        {/* Linked Parameter Callout Card */}
        <div className="flex flex-col justify-between gap-4 rounded-xl border border-slate-800 bg-[#0D111A] p-4 lg:col-span-4">
          {activePt ? (
            <div>
              <div className="flex items-center justify-between">
                <span
                  className="rounded-md px-2 py-0.5 font-mono text-xs font-semibold"
                  style={{
                    backgroundColor: `${ALGORITHM_CONFIGS[activePt.algorithm].color}22`,
                    color: ALGORITHM_CONFIGS[activePt.algorithm].color,
                  }}
                >
                  {ALGORITHM_CONFIGS[activePt.algorithm].label}
                </span>
                <span className="font-mono text-xs text-slate-300">
                  {activePt.param_name}={activePt.param_value}
                </span>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-2.5">
                <div className="rounded-lg border border-slate-800 bg-[#090B10] p-3">
                  <div className="font-mono text-[10px] text-slate-500">Recall@10</div>
                  <div className="mt-0.5 font-mono text-xl font-semibold text-emerald-400 tabular-nums">
                    {(activePt.recall_at_10 * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#090B10] p-3">
                  <div className="font-mono text-[10px] text-slate-500">Throughput</div>
                  <div className="mt-0.5 font-mono text-xl font-semibold text-sky-300 tabular-nums">
                    {Math.round(activePt.qps).toLocaleString()}
                    <span className="ml-1 text-xs text-slate-500">QPS</span>
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#090B10] p-3">
                  <div className="font-mono text-[10px] text-slate-500">Avg Latency</div>
                  <div className="mt-0.5 font-mono text-base font-semibold text-slate-100 tabular-nums">
                    {activePt.avg_latency_ms.toFixed(3)} ms
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#090B10] p-3">
                  <div className="font-mono text-[10px] text-slate-500">Dist Evals</div>
                  <div className="mt-0.5 font-mono text-base font-semibold text-slate-100 tabular-nums">
                    {Math.round(activePt.avg_distance_evals).toLocaleString()}
                  </div>
                </div>
              </div>

              <div className="mt-3 flex items-center justify-between rounded-lg border border-slate-800/80 bg-[#090B10]/70 px-3 py-2 font-mono text-xs">
                <span className="text-slate-400">Index Memory</span>
                <span className="text-slate-200">{formatBytes(activePt.memory_bytes)}</span>
              </div>
              <div className="mt-2 flex items-center justify-between rounded-lg border border-slate-800/80 bg-[#090B10]/70 px-3 py-2 font-mono text-xs">
                <span className="text-slate-400">Build Time</span>
                <span className="text-slate-200">{activePt.build_time_ms.toFixed(0)} ms</span>
              </div>
            </div>
          ) : (
            <div className="font-mono text-xs text-slate-400">
              Enable at least one algorithm to inspect sweep metrics.
            </div>
          )}

          {/* Quick sweep point pills */}
          <div className="border-t border-slate-800 pt-3">
            <div className="mb-2 font-mono text-[10px] uppercase tracking-wider text-slate-500">
              Pareto Frontier Configurations
            </div>
            <div className="flex flex-wrap gap-1.5">
              {frontier.slice(0, 6).map((pt) => {
                const cfg = ALGORITHM_CONFIGS[pt.algorithm];
                const isSel =
                  activePt?.algorithm === pt.algorithm &&
                  activePt?.param_value === pt.param_value;
                return (
                  <button
                    key={`fp-${pt.algorithm}-${pt.param_value}`}
                    type="button"
                    onClick={() => setSelectedPoint(pt)}
                    className={`rounded-md border px-2 py-1 font-mono text-[11px] transition ${
                      isSel
                        ? 'border-sky-400/60 bg-sky-500/15 text-slate-100'
                        : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <span style={{ color: cfg.color }}>{cfg.shortLabel}</span>{' '}
                    {(pt.recall_at_10 * 100).toFixed(0)}%
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
