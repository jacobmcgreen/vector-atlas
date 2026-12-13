import React, { useMemo, useState } from 'react';
import type { BenchmarkSuite } from '../types/contracts';
import {
  formatCompactCount,
  formatStorageBytes,
  formatUsd,
  simulateEnterpriseCost,
  type EnterpriseWorkload,
} from '../utils/costModel';
import { BLUEPRINTS } from '../data/blueprints';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Code2,
  Copy,
  Cpu,
  Database,
  DollarSign,
  HardDrive,
  Server,
  ShieldCheck,
  Sparkles,
  Terminal,
} from 'lucide-react';

export interface EnterpriseSimulatorProps {
  benchmarks: BenchmarkSuite;
  workload: EnterpriseWorkload;
  onWorkloadChange: (next: EnterpriseWorkload) => void;
  paretoSlot?: React.ReactNode;
}

const DIM_OPTIONS = [384, 768, 1024, 1536, 3072] as const;
const SCALE_PRESETS = [
  { label: '100K', value: 100_000 },
  { label: '1M', value: 1_000_000 },
  { label: '10M', value: 10_000_000 },
  { label: '100M', value: 100_000_000 },
  { label: '1B', value: 1_000_000_000 },
] as const;

const MIN_LOG_CORPUS = Math.log10(100_000); // 5
const MAX_LOG_CORPUS = Math.log10(1_000_000_000); // 9
const MIN_LOG_QPS = Math.log10(50);
const MAX_LOG_QPS = Math.log10(10_000);

function roundNiceCorpus(val: number): number {
  if (val >= 100_000_000) return Math.round(val / 10_000_000) * 10_000_000;
  if (val >= 10_000_000) return Math.round(val / 1_000_000) * 1_000_000;
  if (val >= 1_000_000) return Math.round(val / 100_000) * 100_000;
  return Math.round(val / 25_000) * 25_000;
}

function roundNiceQps(val: number): number {
  if (val >= 1000) return Math.round(val / 100) * 100;
  if (val >= 200) return Math.round(val / 25) * 25;
  return Math.round(val / 10) * 10;
}

export const EnterpriseSimulator: React.FC<EnterpriseSimulatorProps> = ({
  benchmarks,
  workload,
  onWorkloadChange,
  paretoSlot,
}) => {
  const [specExpanded, setSpecExpanded] = useState(false);
  const [specTab, setSpecTab] = useState<'rust' | 'k8s'>('rust');
  const [copied, setCopied] = useState(false);

  const sim = useMemo(
    () => simulateEnterpriseCost(workload, benchmarks),
    [workload, benchmarks]
  );

  const activeBlueprint = useMemo(
    () => BLUEPRINTS.find((b) => b.id === workload.activeBlueprintId) ?? null,
    [workload.activeBlueprintId]
  );

  const corpusLog = Math.min(
    MAX_LOG_CORPUS,
    Math.max(MIN_LOG_CORPUS, Math.log10(Math.max(100_000, workload.corpusSize)))
  );
  const qpsLog = Math.min(
    MAX_LOG_QPS,
    Math.max(MIN_LOG_QPS, Math.log10(Math.max(50, workload.targetQps)))
  );

  const updateWorkload = (patch: Partial<EnterpriseWorkload>) => {
    onWorkloadChange({
      ...workload,
      ...patch,
      activeBlueprintId: undefined,
    });
  };

  const handleCopySpec = async () => {
    const text = specTab === 'rust' ? sim.rustSdkSnippet : sim.k8sYamlSnippet;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API unavailable in non-secure contexts
    }
  };

  const rec = sim.recommended;
  const hnsw = sim.hnswBaseline;
  const hasSavings = rec.savingsVsHnswUsd > 0;

  return (
    <section
      id="enterprise-simulator"
      className="mx-auto max-w-7xl border-t border-slate-800/70 px-4 py-16 sm:px-6 lg:px-8"
    >
      {/* Header */}
      <div className="mb-8 flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <div className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-cyan-400">
            <Server className="h-3.5 w-3.5" />
            Act 4 · Enterprise Scale, SLA &amp; Cloud Cost Flight Simulator
          </div>
          <h2 className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-100 sm:text-3xl">
            Size Your Production Vector Cluster
          </h2>
          <p className="mt-1.5 max-w-2xl text-sm text-slate-400">
            Dial in corpus scale, embedding dimensionality, throughput, and tenant predicate
            selectivity. Vector Atlas compares all 6 engines on AWS{' '}
            <code className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-xs text-slate-200">
              r7g.2xlarge
            </code>{' '}
            RAM and{' '}
            <code className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-xs text-slate-200">
              i4i.2xlarge
            </code>{' '}
            NVMe tiers.
          </p>
        </div>

        {activeBlueprint && (
          <div className="inline-flex items-center gap-2 self-start rounded-full border border-cyan-500/35 bg-cyan-500/10 px-3.5 py-1.5 font-mono text-xs text-cyan-200">
            <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
            Preset: {activeBlueprint.title}
          </div>
        )}
      </div>

      {/* Main Stripe-inspired 2-column configurator */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Workload Controls */}
        <div className="rounded-2xl border border-slate-800/90 bg-[#0D111A] p-5 sm:p-6 lg:col-span-5">
          <div className="mb-5 flex items-center justify-between border-b border-slate-800/80 pb-3.5">
            <span className="font-mono text-xs uppercase tracking-wider text-slate-400">
              Workload Parameters
            </span>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              Raw FP32: <strong className="text-slate-200">{formatStorageBytes(sim.rawFp32Bytes)}</strong>
            </span>
          </div>

          <div className="space-y-6">
            {/* 1. Corpus Scale */}
            <div>
              <div className="mb-2 flex items-baseline justify-between">
                <label
                  htmlFor="va-corpus-scale"
                  className="text-sm font-medium text-slate-200"
                >
                  Corpus Scale
                </label>
                <span className="font-mono text-sm font-semibold text-cyan-300 tabular-nums">
                  {formatCompactCount(workload.corpusSize)} vectors
                </span>
              </div>
              <input
                id="va-corpus-scale"
                type="range"
                min={MIN_LOG_CORPUS}
                max={MAX_LOG_CORPUS}
                step={0.02}
                value={corpusLog}
                onChange={(e) => {
                  const next = roundNiceCorpus(Math.pow(10, Number(e.target.value)));
                  updateWorkload({ corpusSize: next });
                }}
                className="va-range w-full"
              />
              <div className="mt-2.5 flex flex-wrap gap-1.5">
                {SCALE_PRESETS.map((preset) => {
                  const isActive =
                    Math.abs(Math.log10(workload.corpusSize) - Math.log10(preset.value)) < 0.08;
                  return (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => updateWorkload({ corpusSize: preset.value })}
                      className={`rounded-md border px-2.5 py-1 font-mono text-[11px] transition ${
                        isActive
                          ? 'border-cyan-500/60 bg-cyan-500/15 text-cyan-200'
                          : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 2. Embedding Dimension */}
            <div>
              <div className="mb-2 flex items-baseline justify-between">
                <span className="text-sm font-medium text-slate-200">
                  Embedding Dimension
                </span>
                <span className="font-mono text-xs text-slate-400 tabular-nums">
                  {(workload.dim * 4).toLocaleString()} B/vec raw f32
                </span>
              </div>
              <div className="grid grid-cols-5 gap-1.5">
                {DIM_OPTIONS.map((dim) => {
                  const active = workload.dim === dim;
                  return (
                    <button
                      key={dim}
                      type="button"
                      onClick={() => updateWorkload({ dim })}
                      className={`rounded-lg border py-2 font-mono text-xs transition ${
                        active
                          ? 'border-cyan-500/60 bg-cyan-500/15 font-semibold text-cyan-200'
                          : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                      }`}
                    >
                      {dim}d
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 3. Target QPS */}
            <div>
              <div className="mb-2 flex items-baseline justify-between">
                <label
                  htmlFor="va-target-qps"
                  className="text-sm font-medium text-slate-200"
                >
                  Target Throughput
                </label>
                <span className="font-mono text-sm font-semibold text-slate-100 tabular-nums">
                  {workload.targetQps.toLocaleString()} QPS
                </span>
              </div>
              <input
                id="va-target-qps"
                type="range"
                min={MIN_LOG_QPS}
                max={MAX_LOG_QPS}
                step={0.02}
                value={qpsLog}
                onChange={(e) => {
                  const next = roundNiceQps(Math.pow(10, Number(e.target.value)));
                  updateWorkload({ targetQps: next });
                }}
                className="va-range w-full"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
                <span>50 QPS</span>
                <span>500 QPS</span>
                <span>2,500 QPS</span>
                <span>10,000 QPS</span>
              </div>
            </div>

            {/* 4. Min Recall SLA */}
            <div>
              <div className="mb-2 flex items-baseline justify-between">
                <label
                  htmlFor="va-min-recall"
                  className="text-sm font-medium text-slate-200"
                >
                  Minimum Recall@10 SLA
                </label>
                <span className="font-mono text-sm font-semibold text-emerald-300 tabular-nums">
                  {(workload.minRecall * 100).toFixed(0)}%
                </span>
              </div>
              <input
                id="va-min-recall"
                type="range"
                min={0.85}
                max={0.99}
                step={0.01}
                value={workload.minRecall}
                onChange={(e) => updateWorkload({ minRecall: Number(e.target.value) })}
                className="va-range w-full"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
                <span>85% (Quantized)</span>
                <span>92% (Production)</span>
                <span>99% (Exact/Graph)</span>
              </div>
            </div>

            {/* 5. Tenant Filter Selectivity */}
            <div>
              <div className="mb-2 flex items-baseline justify-between">
                <label
                  htmlFor="va-filter-sel"
                  className="text-sm font-medium text-slate-200"
                >
                  Tenant Filter Selectivity
                </label>
                <span className="font-mono text-sm font-semibold text-amber-300 tabular-nums">
                  {Math.round(workload.filterSelectivity * 100)}% match
                </span>
              </div>
              <input
                id="va-filter-sel"
                type="range"
                min={0.05}
                max={1.0}
                step={0.05}
                value={workload.filterSelectivity}
                onChange={(e) =>
                  updateWorkload({ filterSelectivity: Number(e.target.value) })
                }
                className="va-range w-full"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
                <span>5% (Strict tenant ACL)</span>
                <span>50%</span>
                <span>100% (Unfiltered)</span>
              </div>
            </div>
          </div>
        </div>

        {/* Right: Hero Savings Callout + Key Telemetry Cards */}
        <div className="flex flex-col gap-5 lg:col-span-7">
          {/* Monthly Cloud Savings Hero Card */}
          <div className="relative overflow-hidden rounded-2xl border border-slate-800/90 bg-gradient-to-br from-[#0F1623] via-[#0C1019] to-[#090B10] p-6">
            <div className="flex flex-col justify-between gap-6 sm:flex-row sm:items-start">
              <div>
                <div className="inline-flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-emerald-400">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  Recommended SLA-Meeting Engine
                </div>
                <div className="mt-2 flex flex-wrap items-center gap-3">
                  <span
                    className="h-3 w-3 rounded-full"
                    style={{ backgroundColor: rec.color }}
                  />
                  <h3 className="text-2xl font-semibold tracking-tight text-slate-50">
                    {rec.label}
                  </h3>
                  <span className="rounded-md border border-slate-700/80 bg-slate-900/90 px-2 py-0.5 font-mono text-xs text-slate-300">
                    {rec.nodesNeeded} × {rec.instanceType}
                  </span>
                </div>
                <p className="mt-2 max-w-xl text-sm text-slate-400">
                  {rec.architectureNote}
                </p>
              </div>

              <div className="shrink-0 rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-3 text-left sm:text-right">
                <div className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                  Est. Monthly Cloud Bill
                </div>
                <div className="mt-1 font-mono text-3xl font-semibold text-slate-50 tabular-nums">
                  {formatUsd(rec.monthlyUsd)}
                  <span className="text-sm font-normal text-slate-400">/mo</span>
                </div>
                <div className="mt-0.5 font-mono text-xs text-slate-500 tabular-nums">
                  {formatUsd(rec.annualUsd)}/yr run-rate
                </div>
              </div>
            </div>

            {/* Savings vs HNSW Banner */}
            <div className="mt-6 grid grid-cols-1 gap-3 border-t border-slate-800/80 pt-5 sm:grid-cols-3">
              <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/8 px-4 py-3">
                <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-emerald-300/90">
                  <DollarSign className="h-3.5 w-3.5" />
                  Savings vs. HNSW
                </div>
                <div className="mt-1 font-mono text-xl font-semibold text-emerald-300 tabular-nums">
                  {hasSavings ? (
                    <>
                      {formatUsd(rec.savingsVsHnswUsd)}/mo{' '}
                      <span className="text-xs font-medium text-emerald-400">
                        ({rec.savingsPct.toFixed(0)}% less)
                      </span>
                    </>
                  ) : (
                    <span className="text-base text-cyan-200">HNSW is optimal</span>
                  )}
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-slate-400 tabular-nums">
                  HNSW baseline: {formatUsd(hnsw.monthlyUsd)}/mo ({hnsw.nodesNeeded} nodes)
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950/55 px-4 py-3">
                <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-slate-400">
                  <Cpu className="h-3.5 w-3.5 text-cyan-400" />
                  Projected Latency &amp; Recall
                </div>
                <div className="mt-1 font-mono text-xl font-semibold text-slate-100 tabular-nums">
                  {rec.projectedP99Ms.toFixed(2)} ms{' '}
                  <span className="text-xs font-normal text-slate-400">p99</span>
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-slate-400 tabular-nums">
                  {(rec.expectedRecall * 100).toFixed(1)}% Recall@10 ·{' '}
                  {rec.projectedQpsCapacity.toLocaleString()} QPS cap
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950/55 px-4 py-3">
                <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-slate-400">
                  <HardDrive className="h-3.5 w-3.5 text-amber-400" />
                  Memory &amp; NVMe Tier
                </div>
                <div className="mt-1 font-mono text-xl font-semibold text-slate-100 tabular-nums">
                  {formatStorageBytes(rec.ramBytes)}{' '}
                  <span className="text-xs font-normal text-slate-400">RAM</span>
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-slate-400 tabular-nums">
                  {rec.nvmeBytes > 0
                    ? `+ ${formatStorageBytes(rec.nvmeBytes)} NVMe rescore`
                    : `${(sim.rawFp32Bytes / Math.max(1, rec.ramBytes)).toFixed(1)}× vs raw f32`}
                </div>
              </div>
            </div>

            <p className="mt-4 font-mono text-[11px] text-slate-500">
              Modeled from live measured Rust SIMD benchmarks (
              <span className="text-slate-300">{benchmarks.dataset_name}</span> ·{' '}
              {benchmarks.num_vectors.toLocaleString()} vectors × {benchmarks.dim}d on{' '}
              {benchmarks.hardware}), scaled across AWS r7g.2xlarge ($310/mo, 64 GiB RAM) and
              i4i.2xlarge ($485/mo, 1.75 TiB NVMe).
            </p>
          </div>

          {/* Expandable Export Production Spec */}
          <div className="rounded-2xl border border-slate-800/90 bg-[#0D111A]">
            <button
              type="button"
              onClick={() => setSpecExpanded((v) => !v)}
              aria-expanded={specExpanded}
              className="flex w-full items-center justify-between px-5 py-4 text-left transition hover:bg-slate-900/40"
            >
              <div className="flex items-center gap-3">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700/70 bg-slate-900 text-cyan-300">
                  <Terminal className="h-4 w-4" />
                </div>
                <div>
                  <div className="text-sm font-medium text-slate-100">
                    Export Production Spec
                  </div>
                  <div className="font-mono text-xs text-slate-400">
                    Pre-filled Rust SDK (`ann-core`) &amp; Kubernetes StatefulSet YAML for{' '}
                    <span className="text-slate-200">{rec.shortLabel}</span>
                  </div>
                </div>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-1.5 font-mono text-xs text-slate-200">
                {specExpanded ? 'Hide Spec' : 'View Spec'}
                {specExpanded ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
              </span>
            </button>

            {specExpanded && (
              <div className="border-t border-slate-800/80 p-5 pt-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      onClick={() => setSpecTab('rust')}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-mono text-xs transition ${
                        specTab === 'rust'
                          ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-200'
                          : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      <Code2 className="h-3.5 w-3.5" />
                      Rust SDK
                    </button>
                    <button
                      type="button"
                      onClick={() => setSpecTab('k8s')}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-mono text-xs transition ${
                        specTab === 'k8s'
                          ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-200'
                          : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      <Database className="h-3.5 w-3.5" />
                      Kubernetes YAML
                    </button>
                  </div>

                  <button
                    type="button"
                    onClick={handleCopySpec}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 font-mono text-xs text-slate-200 transition hover:border-slate-600 hover:bg-slate-800"
                  >
                    {copied ? (
                      <>
                        <Check className="h-3.5 w-3.5 text-emerald-400" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="h-3.5 w-3.5 text-slate-400" />
                        Copy {specTab === 'rust' ? 'Rust' : 'YAML'}
                      </>
                    )}
                  </button>
                </div>

                <pre className="va-scroll max-h-80 overflow-auto rounded-xl border border-slate-800/90 bg-[#07090E] p-4 font-mono text-xs leading-relaxed text-slate-200">
                  <code>
                    {specTab === 'rust' ? sim.rustSdkSnippet : sim.k8sYamlSnippet}
                  </code>
                </pre>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* 6-Engine Comparison Table */}
      <div className="mt-6 overflow-hidden rounded-2xl border border-slate-800/90 bg-[#0D111A]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-5 py-3.5">
          <div className="font-mono text-xs uppercase tracking-wider text-slate-300">
            6-Engine Cost &amp; SLA Comparison
          </div>
          <div className="font-mono text-xs text-slate-400 tabular-nums">
            Target: {formatCompactCount(workload.corpusSize)} × {workload.dim}d ·{' '}
            {workload.targetQps.toLocaleString()} QPS · ≥{(workload.minRecall * 100).toFixed(0)}%
            Recall
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-slate-800 bg-slate-900/50 font-mono text-[11px] uppercase tracking-wider text-slate-400">
                <th className="px-4 py-3">Engine</th>
                <th className="px-4 py-3">AWS Instance</th>
                <th className="px-4 py-3">RAM / NVMe</th>
                <th className="px-4 py-3">Nodes</th>
                <th className="px-4 py-3">Est. Recall@10</th>
                <th className="px-4 py-3">Projected p99</th>
                <th className="px-4 py-3">Monthly Cost</th>
                <th className="px-4 py-3">vs. HNSW</th>
                <th className="px-4 py-3">SLA</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-sm">
              {sim.estimates.map((est) => {
                const isRec = est.algorithm === rec.algorithm;
                return (
                  <tr
                    key={est.algorithm}
                    className={`transition ${
                      isRec
                        ? 'bg-emerald-500/[0.06] hover:bg-emerald-500/[0.09]'
                        : 'hover:bg-slate-900/40'
                    }`}
                  >
                    <td className="px-4 py-3.5">
                      <div className="flex items-center gap-2.5">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{ backgroundColor: est.color }}
                        />
                        <span className="font-medium text-slate-100">{est.label}</span>
                        {isRec && (
                          <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide text-emerald-300">
                            Best
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-slate-300">
                      {est.instanceType}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-slate-200 tabular-nums">
                      <div>{formatStorageBytes(est.ramBytes)}</div>
                      {est.nvmeBytes > 0 && (
                        <div className="text-[11px] text-amber-300/90">
                          + {formatStorageBytes(est.nvmeBytes)} NVMe
                        </div>
                      )}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-slate-200 tabular-nums">
                      {est.nodesNeeded}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs tabular-nums">
                      <span
                        className={
                          est.meetsRecallSla ? 'text-emerald-300' : 'text-rose-400'
                        }
                      >
                        {(est.expectedRecall * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-slate-200 tabular-nums">
                      {est.projectedP99Ms.toFixed(2)} ms
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs font-semibold text-slate-100 tabular-nums">
                      {formatUsd(est.monthlyUsd)}/mo
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs tabular-nums">
                      {est.algorithm === 'hnsw' ? (
                        <span className="text-slate-500">Baseline</span>
                      ) : est.savingsVsHnswUsd > 0 ? (
                        <span className="text-emerald-400">
                          −{formatUsd(est.savingsVsHnswUsd)} ({est.savingsPct.toFixed(0)}%)
                        </span>
                      ) : est.savingsVsHnswUsd < 0 ? (
                        <span className="text-rose-400">
                          +{formatUsd(Math.abs(est.savingsVsHnswUsd))}
                        </span>
                      ) : (
                        <span className="text-slate-400">$0 (Parity)</span>
                      )}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-[11px]">
                      {est.meetsSla ? (
                        <span className="inline-flex rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                          MEETS SLA
                        </span>
                      ) : (
                        <span className="inline-flex rounded-full border border-rose-500/35 bg-rose-500/10 px-2 py-0.5 text-rose-300">
                          RECALL &lt; {(workload.minRecall * 100).toFixed(0)}%
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Optional Embedded Pareto Frontier Slot */}
      {paretoSlot && (
        <div className="mt-8 rounded-2xl border border-slate-800/80 bg-[#0B0E16]">
          {paretoSlot}
        </div>
      )}
    </section>
  );
};
