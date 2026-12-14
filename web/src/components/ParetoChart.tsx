import React, { useMemo, useState } from 'react';
import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type BenchmarkSuite,
  type SweepPoint,
} from '../types/contracts';
import { computeParetoFrontier, formatBytes } from '../utils/pareto';

interface ParetoChartProps {
  benchmarks: BenchmarkSuite;
}

const SVG_W = 760;
const SVG_H = 360;
const PAD = { top: 22, right: 24, bottom: 44, left: 62 };

export const ParetoChart: React.FC<ParetoChartProps> = ({ benchmarks }) => {
  const [visibleAlgs, setVisibleAlgs] = useState<Record<AlgorithmId, boolean>>({
    hnsw: true,
    vamana: true,
    ivf_pq: true,
    sq8: true,
    binary_quant: true,
    brute_force: true,
  });
  const [zoomRecall, setZoomRecall] = useState(true);
  const [selectedPoint, setSelectedPoint] = useState<SweepPoint | null>(
    () =>
      benchmarks.points.find((p) => p.algorithm === 'hnsw' && p.recall_at_10 >= 0.94) ??
      benchmarks.points[0] ??
      null
  );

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

  const frontier = useMemo(() => computeParetoFrontier(filteredPoints), [filteredPoints]);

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

  const xTicks = useMemo(
    () => (zoomRecall ? [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0] : [0.0, 0.25, 0.5, 0.75, 1.0]),
    [zoomRecall]
  );

  const yTicks = useMemo(() => {
    const ticks: number[] = [];
    for (let p = Math.ceil(minLogQps); p <= Math.floor(maxLogQps); p++) {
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
    selectedPoint && visibleAlgs[selectedPoint.algorithm] ? selectedPoint : filteredPoints[0] ?? null;

  return (
    <div className="rounded-lg border border-zinc-800/80 bg-[#111114] p-4 sm:p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {ALGORITHM_ORDER.map((alg) => {
            const cfg = ALGORITHM_CONFIGS[alg];
            const on = visibleAlgs[alg];
            return (
              <button
                key={alg}
                type="button"
                onClick={() => toggleAlg(alg)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 font-mono text-[11px] transition-colors ${
                  on
                    ? 'border-zinc-700 bg-zinc-900 text-zinc-200'
                    : 'border-zinc-800/70 bg-transparent text-zinc-600'
                }`}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: on ? cfg.color : '#3f3f46' }}
                />
                {cfg.shortLabel}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={() => setZoomRecall((z) => !z)}
          className="rounded-md border border-zinc-800 bg-zinc-900/70 px-2.5 py-1 font-mono text-[11px] text-zinc-300 transition-colors hover:border-zinc-700"
        >
          {zoomRecall ? 'Recall 50–100%' : 'Recall 0–100%'}
        </button>
      </div>

      <svg
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        className="h-auto w-full select-none"
        role="img"
        aria-label="Recall at 10 versus Queries Per Second scatter plot across 6 ANN indexes"
      >
        {yTicks.map((val) => {
          const y = toY(val);
          return (
            <g key={`y-${val}`}>
              <line
                x1={PAD.left}
                y1={y}
                x2={SVG_W - PAD.right}
                y2={y}
                stroke="rgba(161, 161, 170, 0.1)"
                strokeDasharray="3 3"
              />
              <text
                x={PAD.left - 10}
                y={y + 4}
                textAnchor="end"
                fill="#71717a"
                fontSize="11"
                fontFamily="JetBrains Mono, monospace"
              >
                {val >= 1000 ? `${val / 1000}k` : val}
              </text>
            </g>
          );
        })}

        {xTicks.map((val) => {
          const x = toX(val);
          return (
            <g key={`x-${val}`}>
              <line
                x1={x}
                y1={PAD.top}
                x2={x}
                y2={SVG_H - PAD.bottom}
                stroke="rgba(161, 161, 170, 0.1)"
                strokeDasharray="3 3"
              />
              <text
                x={x}
                y={SVG_H - PAD.bottom + 18}
                textAnchor="middle"
                fill="#71717a"
                fontSize="11"
                fontFamily="JetBrains Mono, monospace"
              >
                {Math.round(val * 100)}%
              </text>
            </g>
          );
        })}

        <line
          x1={PAD.left}
          y1={PAD.top}
          x2={PAD.left}
          y2={SVG_H - PAD.bottom}
          stroke="rgba(161, 161, 170, 0.25)"
        />
        <line
          x1={PAD.left}
          y1={SVG_H - PAD.bottom}
          x2={SVG_W - PAD.right}
          y2={SVG_H - PAD.bottom}
          stroke="rgba(161, 161, 170, 0.25)"
        />

        <text
          x={PAD.left + plotW / 2}
          y={SVG_H - 8}
          textAnchor="middle"
          fill="#a1a1aa"
          fontSize="11"
          fontFamily="JetBrains Mono, monospace"
        >
          Recall@10 (higher is more accurate)
        </text>
        <text
          x={16}
          y={PAD.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 16 ${PAD.top + plotH / 2})`}
          fill="#a1a1aa"
          fontSize="11"
          fontFamily="JetBrains Mono, monospace"
        >
          Throughput QPS (log scale)
        </text>

        {frontierPath && (
          <path
            d={frontierPath}
            fill="none"
            stroke="#e4e4e7"
            strokeWidth="1.25"
            strokeDasharray="4 4"
            opacity="0.45"
          />
        )}

        {ALGORITHM_ORDER.map((alg) => {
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
                  strokeWidth="1.8"
                  strokeOpacity="0.8"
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
                    <circle cx={cx} cy={cy} r={14} fill="transparent" />
                    {isSelected && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={7}
                        fill="none"
                        stroke={cfg.color}
                        strokeWidth="1.5"
                        strokeOpacity="0.6"
                      />
                    )}
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isSelected ? 4.5 : 3.5}
                      fill={cfg.color}
                      stroke="#09090b"
                      strokeWidth="1.2"
                    />
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>

      {activePt && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-zinc-800/80 pt-3 font-mono text-xs text-zinc-400">
          <div className="flex items-center gap-2 text-zinc-200">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: ALGORITHM_CONFIGS[activePt.algorithm].color }}
            />
            <span>{ALGORITHM_CONFIGS[activePt.algorithm].label}</span>
            <span className="text-zinc-500">
              ({activePt.param_name}={activePt.param_value})
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-4 tabular-nums">
            <span>Recall@10 {(activePt.recall_at_10 * 100).toFixed(2)}%</span>
            <span>{Math.round(activePt.qps).toLocaleString()} QPS</span>
            <span>{activePt.avg_latency_ms.toFixed(3)} ms</span>
            <span>{formatBytes(activePt.memory_bytes)}</span>
          </div>
        </div>
      )}
    </div>
  );
};
