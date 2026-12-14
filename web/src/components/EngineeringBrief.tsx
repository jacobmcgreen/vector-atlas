import React from 'react';
import { ArrowRight } from 'lucide-react';

export type ProofPresetId = 'filter_collapse' | 'binary_compression' | 'live_cpu_bench';

export interface EngineeringBriefProps {
  paperCount: number;
  activeProof: ProofPresetId | null;
  onRunProof: (id: ProofPresetId) => void;
}

const PROOF_CARDS: {
  id: ProofPresetId;
  num: string;
  title: string;
  description: string;
  cta: string;
}[] = [
  {
    id: 'filter_collapse',
    num: '01',
    title: 'Filtered Search Failure',
    description:
      'Watch a narrow topic filter break standard HNSW (~0–20% recall), then recover 100% inline.',
    cta: 'Compare live',
  },
  {
    id: 'binary_compression',
    num: '02',
    title: '25× Memory Compression',
    description:
      'Compare full 32-bit HNSW side-by-side against 1-bit Binary Quantization (16 bytes/vector).',
    cta: 'Compare live',
  },
  {
    id: 'live_cpu_bench',
    num: '03',
    title: 'Benchmark Your CPU',
    description:
      'Run live Rust WASM simd128 queries across all 6 indexes directly on your machine.',
    cta: 'Run benchmark',
  },
];

export const EngineeringBrief: React.FC<EngineeringBriefProps> = ({
  paperCount,
  activeProof,
  onRunProof,
}) => {
  return (
    <section aria-label="Engineering overview" className="space-y-4">
      <div className="space-y-2">
        <h1 className="text-xl font-medium tracking-tight text-zinc-100 sm:text-2xl">
          Six AI search engines written from scratch in Rust — running inside your browser.
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-zinc-400">
          AI apps search documents by turning text into 100-dimensional coordinates. Checking every
          document one by one breaks at scale, while naive shortcuts silently miss answers. This
          repo implements six vector indexes (HNSW, DiskANN/Vamana, IVF-PQ, SQ8, 1-bit Binary, SIMD
          exact) plus BM25 from scratch in Rust with zero search-library dependencies, compiled to
          WebAssembly (<code className="font-mono text-xs text-zinc-300">simd128</code>) over{' '}
          {paperCount.toLocaleString()} real ArXiv papers.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 border-y border-zinc-800/80 py-2.5 font-mono text-xs text-zinc-400 tabular-nums">
        <span>
          <strong className="font-medium text-zinc-100">36× faster</strong> HNSW vs. exact scan (50k)
        </span>
        <span className="text-zinc-700">·</span>
        <span>
          <strong className="font-medium text-zinc-100">25× less RAM</strong> 1-bit Binary
        </span>
        <span className="text-zinc-700">·</span>
        <span>
          <strong className="font-medium text-zinc-100">0% → 100%</strong> filtered search recovery
        </span>
        <span className="text-zinc-700">·</span>
        <span>
          <strong className="font-medium text-zinc-100">8 Rust crates</strong> · 51 unit tests
        </span>
      </div>

      <div className="grid gap-2.5 sm:grid-cols-3">
        {PROOF_CARDS.map((card) => {
          const isActive = activeProof === card.id;
          return (
            <button
              key={card.id}
              type="button"
              onClick={() => onRunProof(card.id)}
              className={`group flex flex-col justify-between rounded-lg border p-3.5 text-left transition-colors ${
                isActive
                  ? 'border-sky-400/50 bg-zinc-900/90'
                  : 'border-zinc-800/80 bg-[#111114] hover:border-zinc-700 hover:bg-zinc-900/60'
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[11px] text-zinc-500">{card.num}</span>
                  <span
                    className={`inline-flex items-center gap-1 font-mono text-[11px] transition-colors ${
                      isActive ? 'text-sky-300' : 'text-zinc-500 group-hover:text-zinc-200'
                    }`}
                  >
                    {card.cta}
                    <ArrowRight className="h-3 w-3" />
                  </span>
                </div>
                <div className="mt-1 text-sm font-medium text-zinc-100">{card.title}</div>
                <p className="mt-1 text-xs leading-relaxed text-zinc-400">{card.description}</p>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
};
