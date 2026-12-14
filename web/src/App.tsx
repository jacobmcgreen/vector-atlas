import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Search } from 'lucide-react';
import { AnnEngineAdapter } from './engine/annEngine';
import { FALLBACK_BENCHMARKS, getFallbackDataset } from './engine/fallbackData';
import { PaperResultsPanel } from './components/PaperResultsPanel';
import { BenchmarksView } from './components/BenchmarksView';
import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type BenchmarkSuite,
  type Dataset3D,
  type EngineMode,
  type FilterStrategy,
  type HybridSearchResult,
  type RetrievalMode,
} from './types/contracts';

type ActiveTab = 'search' | 'benchmarks';

const EXAMPLE_QUERIES = [
  'FlashAttention memory bandwidth',
  'Mixture of Experts routing',
  'Robotic manipulation diffusion',
  'Distributed consensus fault tolerance',
];

function formatLatency(elapsedUs: number): string {
  if (elapsedUs <= 0) return '<0.1 ms';
  if (elapsedUs < 1000) return `${Math.round(elapsedUs)} µs`;
  return `${(elapsedUs / 1000).toFixed(2)} ms`;
}

export function App() {
  const engineRef = useRef<AnnEngineAdapter | null>(null);
  if (!engineRef.current) {
    engineRef.current = new AnnEngineAdapter(getFallbackDataset(), FALLBACK_BENCHMARKS);
  }

  const [tab, setTab] = useState<ActiveTab>('search');
  const [engineMode, setEngineMode] = useState<EngineMode>('fallback');
  const [dataset, setDataset] = useState<Dataset3D>(() => engineRef.current!.getDataset());
  const [benchmarks, setBenchmarks] = useState<BenchmarkSuite>(() =>
    engineRef.current!.getBenchmarks()
  );

  const [queryInput, setQueryInput] = useState<string>(EXAMPLE_QUERIES[0]);
  const [activeQuery, setActiveQuery] = useState<string>(EXAMPLE_QUERIES[0]);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('hybrid');
  const [algorithm, setAlgorithm] = useState<AlgorithmId>('hnsw');
  const [filterCategory, setFilterCategory] = useState<number | null>(null);
  const [filterStrategy, setFilterStrategy] = useState<FilterStrategy>('inline');
  const [result, setResult] = useState<HybridSearchResult>(() =>
    engineRef.current!.searchHybrid(EXAMPLE_QUERIES[0], 'hnsw', undefined, 'hybrid', null, 'inline')
  );

  const [playReveal] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    try {
      const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
      if (reduced || window.sessionStorage.getItem('va_reveal_seen')) return false;
      window.sessionStorage.setItem('va_reveal_seen', '1');
      return true;
    } catch {
      return false;
    }
  });

  useEffect(() => {
    let cancelled = false;
    const engine = engineRef.current!;

    void engine.init().then(({ mode }) => {
      if (cancelled) return;
      setEngineMode(mode);
      setDataset(engine.getDataset());
      setBenchmarks(engine.getBenchmarks());
      setResult(
        engine.searchHybrid(
          activeQuery,
          algorithm,
          ALGORITHM_CONFIGS[algorithm].defaultParam,
          retrievalMode,
          filterCategory,
          filterStrategy
        )
      );
    });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const engine = engineRef.current!;
    setResult(
      engine.searchHybrid(
        activeQuery,
        algorithm,
        ALGORITHM_CONFIGS[algorithm].defaultParam,
        retrievalMode,
        filterCategory,
        filterStrategy
      )
    );
  }, [activeQuery, algorithm, retrievalMode, filterCategory, filterStrategy]);

  const categories = useMemo(() => {
    const names = dataset.cluster_names ?? [];
    return names.map((name, idx) => ({ id: idx, name }));
  }, [dataset.cluster_names]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = queryInput.trim();
    if (q) setActiveQuery(q);
  };

  const handlePreset = (preset: string) => {
    setQueryInput(preset);
    setActiveQuery(preset);
  };

  return (
    <div
      className={`min-h-screen bg-[#09090B] text-zinc-100 ${playReveal ? 'va-hero-reveal' : ''}`}
    >
      <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-[#09090B]/90 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-4xl items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="text-sm font-medium tracking-tight text-zinc-100">Vector Atlas</span>
            <span className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900/70 px-2 py-0.5 font-mono text-[11px] text-zinc-400">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  engineMode === 'wasm' ? 'bg-emerald-400' : 'bg-zinc-500'
                }`}
              />
              {engineMode === 'wasm' ? 'Rust WASM · SIMD128' : 'JS Fallback'}
            </span>
          </div>

          <nav className="flex items-center gap-1" aria-label="Primary navigation">
            <button
              type="button"
              onClick={() => setTab('search')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                tab === 'search'
                  ? 'bg-zinc-800/90 text-zinc-100'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Search
            </button>
            <button
              type="button"
              onClick={() => setTab('benchmarks')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                tab === 'benchmarks'
                  ? 'bg-zinc-800/90 text-zinc-100'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Benchmarks
            </button>
            <a
              href="https://github.com/jacobmcgreen/vector-atlas"
              target="_blank"
              rel="noopener noreferrer"
              className="ml-2 rounded-md px-2.5 py-1.5 font-mono text-xs text-zinc-400 transition-colors hover:text-zinc-200"
            >
              GitHub ↗
            </a>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-4xl px-4 py-10 sm:px-6 sm:py-14">
        {tab === 'search' ? (
          <div className="space-y-6">
            <div className="space-y-1.5">
              <h1 className="text-2xl font-medium tracking-tight text-zinc-100">
                Local hybrid search over {dataset.count.toLocaleString()} ArXiv papers.
              </h1>
              <p className="text-sm text-zinc-400">
                Six ANN indexes and a BM25 ranker written from scratch in Rust, running
                client-side in WebAssembly.
              </p>
            </div>

            <form onSubmit={handleSubmit} className="space-y-2.5">
              <div className="relative">
                <Search className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-zinc-500" />
                <input
                  type="text"
                  value={queryInput}
                  onChange={(e) => setQueryInput(e.target.value)}
                  placeholder="Search papers or vector math (e.g. king - man + woman)..."
                  aria-label="Search ArXiv papers"
                  className="w-full rounded-lg border border-zinc-800 bg-[#111114] py-2.5 pr-20 pl-10 text-sm text-zinc-100 placeholder-zinc-500 transition-colors focus:border-zinc-600 focus:outline-none"
                />
                <button
                  type="submit"
                  className="absolute top-1/2 right-1.5 -translate-y-1/2 rounded-md bg-zinc-100 px-3 py-1 text-xs font-medium text-zinc-950 transition-colors hover:bg-white"
                >
                  Search
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-zinc-500">
                <span>Try:</span>
                {EXAMPLE_QUERIES.map((example) => (
                  <button
                    key={example}
                    type="button"
                    onClick={() => handlePreset(example)}
                    className={`transition-colors hover:text-zinc-200 ${
                      activeQuery === example ? 'text-zinc-200 underline underline-offset-4' : ''
                    }`}
                  >
                    {example}
                  </button>
                ))}
              </div>
            </form>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="flex flex-wrap items-center gap-2">
                <div
                  role="group"
                  aria-label="Retrieval mode"
                  className="inline-flex rounded-md border border-zinc-800 bg-[#111114] p-0.5 text-xs"
                >
                  {(
                    [
                      ['hybrid', 'Hybrid'],
                      ['dense', 'Vector'],
                      ['bm25', 'BM25'],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setRetrievalMode(id)}
                      className={`rounded px-2.5 py-1 transition-colors ${
                        retrievalMode === id
                          ? 'bg-zinc-800 text-zinc-100'
                          : 'text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {retrievalMode !== 'bm25' && (
                  <select
                    aria-label="Vector index"
                    value={algorithm}
                    onChange={(e) => setAlgorithm(e.target.value as AlgorithmId)}
                    className="rounded-md border border-zinc-800 bg-[#111114] px-2.5 py-1.5 text-xs text-zinc-200 focus:border-zinc-600 focus:outline-none"
                  >
                    {ALGORITHM_ORDER.map((alg) => (
                      <option key={alg} value={alg}>
                        {ALGORITHM_CONFIGS[alg].label}
                      </option>
                    ))}
                  </select>
                )}

                <select
                  aria-label="Topic filter"
                  value={filterCategory === null ? '' : String(filterCategory)}
                  onChange={(e) =>
                    setFilterCategory(e.target.value === '' ? null : Number(e.target.value))
                  }
                  className="rounded-md border border-zinc-800 bg-[#111114] px-2.5 py-1.5 text-xs text-zinc-200 focus:border-zinc-600 focus:outline-none"
                >
                  <option value="">All domains</option>
                  {categories.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>

                {filterCategory !== null && retrievalMode !== 'bm25' && (
                  <button
                    type="button"
                    onClick={() =>
                      setFilterStrategy((prev) => (prev === 'inline' ? 'post' : 'inline'))
                    }
                    className="rounded-md border border-zinc-800 bg-[#111114] px-2.5 py-1.5 font-mono text-[11px] text-zinc-300 transition-colors hover:border-zinc-700"
                    title="Toggle between inline predicate-aware graph search (ACORN) and naive post-filtering"
                  >
                    {filterStrategy === 'inline' ? 'Inline filter' : 'Post-filter'}
                  </button>
                )}
              </div>

              <div className="flex items-center gap-3 font-mono text-xs text-zinc-500 tabular-nums">
                <span>Recall@10 {(result.exact_recall_at_10 * 100).toFixed(0)}%</span>
                <span>·</span>
                <span>{result.trace.distance_evals.toLocaleString()} evals</span>
                <span>·</span>
                <span>{formatLatency(result.trace.elapsed_us)}</span>
              </div>
            </div>

            <PaperResultsPanel
              papers={dataset.papers}
              hits={result.hits}
              labels={dataset.labels}
            />
          </div>
        ) : (
          <BenchmarksView benchmarks={benchmarks} />
        )}
      </main>
    </div>
  );
}

export default App;
