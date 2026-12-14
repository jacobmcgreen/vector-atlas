import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Search } from 'lucide-react';
import { AnnEngineAdapter } from './engine/annEngine';
import { FALLBACK_BENCHMARKS, getFallbackDataset } from './engine/fallbackData';
import { PaperResultsPanel } from './components/PaperResultsPanel';
import { PaperInspectorDrawer } from './components/PaperInspectorDrawer';
import { ComparePanel, type CompareSideConfig } from './components/ComparePanel';
import { MyCorpusView, type CustomCorpusStats } from './components/MyCorpusView';
import { BenchmarksView } from './components/BenchmarksView';
import { EngineeringBrief, type ProofPresetId } from './components/EngineeringBrief';
import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type BenchmarkSuite,
  type CorpusDocumentInput,
  type Dataset3D,
  type EngineMode,
  type FilterStrategy,
  type HybridSearchHit,
  type HybridSearchResult,
  type RetrievalMode,
} from './types/contracts';

type ActiveTab = 'search' | 'corpus' | 'benchmarks';
type SearchViewMode = 'list' | 'compare';

interface InspectorState {
  docId: number;
  hit: HybridSearchHit | null;
  retrievalMode: RetrievalMode;
  algorithm: AlgorithmId;
}

interface PermalinkState {
  tab: ActiveTab;
  q: string;
  mode: RetrievalMode;
  algo: AlgorithmId;
  param: number;
  cat: number | null;
  filter: FilterStrategy;
}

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

function clampAlgoParam(algo: AlgorithmId, raw: number): number {
  const cfg = ALGORITHM_CONFIGS[algo];
  if (!Number.isFinite(raw)) return cfg.defaultParam;
  return Math.max(cfg.minParam, Math.min(cfg.maxParam, Math.round(raw)));
}

function readInitialPermalinkState(): PermalinkState {
  const defaults: PermalinkState = {
    tab: 'search',
    q: EXAMPLE_QUERIES[0],
    mode: 'hybrid',
    algo: 'hnsw',
    param: ALGORITHM_CONFIGS.hnsw.defaultParam,
    cat: null,
    filter: 'inline',
  };

  if (typeof window === 'undefined') return defaults;

  try {
    const params = new URLSearchParams(window.location.search);
    const rawTab = params.get('tab');
    const tab: ActiveTab =
      rawTab === 'corpus' || rawTab === 'benchmarks' || rawTab === 'search' ? rawTab : 'search';

    const rawQ = params.get('q')?.trim();
    const q = rawQ && rawQ.length > 0 ? rawQ : defaults.q;

    const rawMode = params.get('mode');
    const mode: RetrievalMode =
      rawMode === 'hybrid' || rawMode === 'dense' || rawMode === 'bm25' ? rawMode : defaults.mode;

    const rawAlgo = params.get('algo');
    const algo: AlgorithmId =
      rawAlgo && (ALGORITHM_ORDER as string[]).includes(rawAlgo)
        ? (rawAlgo as AlgorithmId)
        : defaults.algo;

    const rawParam = params.get('param');
    const param =
      rawParam !== null && rawParam !== ''
        ? clampAlgoParam(algo, Number(rawParam))
        : ALGORITHM_CONFIGS[algo].defaultParam;

    const rawCat = params.get('cat');
    const parsedCat = rawCat !== null && rawCat !== '' ? Number(rawCat) : NaN;
    const cat = Number.isInteger(parsedCat) && parsedCat >= 0 ? parsedCat : null;

    const rawFilter = params.get('filter');
    const filter: FilterStrategy = rawFilter === 'post' ? 'post' : 'inline';

    return { tab, q, mode, algo, param, cat, filter };
  } catch {
    return defaults;
  }
}

function deriveCorpusSeedQuery(docs: CorpusDocumentInput[]): string {
  const first = docs[0];
  if (!first) return EXAMPLE_QUERIES[0];
  const words = first.title
    .replace(/[^\w\s-]/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (words.length > 0) {
    return words.slice(0, 5).join(' ');
  }
  const absWords = first.abstract_text
    .replace(/[^\w\s-]/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  return absWords.slice(0, 5).join(' ') || EXAMPLE_QUERIES[0];
}

export function App() {
  const initialPermalink = useMemo(() => readInitialPermalinkState(), []);

  const engineRef = useRef<AnnEngineAdapter | null>(null);
  if (!engineRef.current) {
    engineRef.current = new AnnEngineAdapter(getFallbackDataset(), FALLBACK_BENCHMARKS);
  }
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  const [tab, setTab] = useState<ActiveTab>(initialPermalink.tab);
  const [searchViewMode, setSearchViewMode] = useState<SearchViewMode>('list');
  const [engineMode, setEngineMode] = useState<EngineMode>('fallback');
  const [dataset, setDataset] = useState<Dataset3D>(() => engineRef.current!.getDataset());
  const [benchmarks, setBenchmarks] = useState<BenchmarkSuite>(() =>
    engineRef.current!.getBenchmarks()
  );

  const [corpusStats, setCorpusStats] = useState<CustomCorpusStats>(() => ({
    name: engineRef.current!.getDataset().name,
    docCount: engineRef.current!.getDataset().count,
    buildTimeMs: 0,
    isCustom: false,
    memorySummary: engineRef.current!.getMemorySummary(),
  }));

  const [queryInput, setQueryInput] = useState<string>(initialPermalink.q);
  const [activeQuery, setActiveQuery] = useState<string>(initialPermalink.q);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>(initialPermalink.mode);
  const [algorithm, setAlgorithm] = useState<AlgorithmId>(initialPermalink.algo);
  const [paramValue, setParamValue] = useState<number>(initialPermalink.param);
  const [filterCategory, setFilterCategory] = useState<number | null>(initialPermalink.cat);
  const [filterStrategy, setFilterStrategy] = useState<FilterStrategy>(initialPermalink.filter);
  const [result, setResult] = useState<HybridSearchResult>(() =>
    engineRef.current!.searchHybrid(
      initialPermalink.q,
      initialPermalink.algo,
      initialPermalink.param,
      initialPermalink.mode,
      initialPermalink.cat,
      initialPermalink.filter
    )
  );
  const [inspector, setInspector] = useState<InspectorState | null>(null);
  const [activeProof, setActiveProof] = useState<ProofPresetId | null>(null);
  const [autoBenchSignal, setAutoBenchSignal] = useState<number>(0);
  const [comparePreset, setComparePreset] = useState<{
    sideA: CompareSideConfig;
    sideB: CompareSideConfig;
    paramA?: number;
    paramB?: number;
    version: number;
    takeaway: string;
  } | null>(null);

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
      const ds = engine.getDataset();
      setEngineMode(mode);
      setDataset(ds);
      setBenchmarks(engine.getBenchmarks());
      setCorpusStats({
        name: ds.name,
        docCount: ds.count,
        buildTimeMs: 0,
        isCustom: engine.getIsCustomCorpus(),
        memorySummary: engine.getMemorySummary(),
      });
      setResult(
        engine.searchHybrid(
          activeQuery,
          algorithm,
          paramValue,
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
        paramValue,
        retrievalMode,
        filterCategory,
        filterStrategy
      )
    );
  }, [activeQuery, algorithm, paramValue, retrievalMode, filterCategory, filterStrategy, dataset]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    try {
      const params = new URLSearchParams();
      if (tab !== 'search') params.set('tab', tab);
      params.set('q', activeQuery);
      params.set('mode', retrievalMode);
      params.set('algo', algorithm);
      params.set('param', String(paramValue));
      if (filterCategory !== null) {
        params.set('cat', String(filterCategory));
        params.set('filter', filterStrategy);
      }
      const nextSearch = params.toString();
      const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ''}`;
      window.history.replaceState(null, '', nextUrl);
    } catch {
      // Ignore history errors in restricted environments
    }
  }, [tab, activeQuery, retrievalMode, algorithm, paramValue, filterCategory, filterStrategy]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toUpperCase();
      if (
        tag === 'INPUT' ||
        tag === 'TEXTAREA' ||
        tag === 'SELECT' ||
        target?.isContentEditable
      ) {
        return;
      }
      e.preventDefault();
      setTab('search');
      window.requestAnimationFrame(() => {
        searchInputRef.current?.focus();
        searchInputRef.current?.select();
      });
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const categories = useMemo(() => {
    const names = dataset.cluster_names ?? [];
    return names.map((name, idx) => ({ id: idx, name }));
  }, [dataset.cluster_names]);

  const algoConfig = ALGORITHM_CONFIGS[algorithm];
  const showParamSlider = retrievalMode !== 'bm25' && algorithm !== 'brute_force';

  const explainBm25 = useCallback(
    (q: string, docId: number) => engineRef.current!.explainBm25(q, docId),
    [dataset]
  );

  const findSimilar = useCallback(
    (docId: number, alg: AlgorithmId, param?: number, k = 8) =>
      engineRef.current!.findSimilar(
        docId,
        alg,
        param ?? (alg === algorithm ? paramValue : ALGORITHM_CONFIGS[alg].defaultParam),
        k
      ),
    [algorithm, paramValue, dataset]
  );

  const runSearch = useCallback(
    (
      q: string,
      alg: AlgorithmId,
      param: number | undefined,
      mode: RetrievalMode,
      cat: number | null,
      strategy: FilterStrategy,
      k = 10
    ) => engineRef.current!.searchHybrid(q, alg, param, mode, cat, strategy, k),
    [dataset]
  );

  const handleAlgorithmChange = (nextAlg: AlgorithmId) => {
    setAlgorithm(nextAlg);
    setParamValue(ALGORITHM_CONFIGS[nextAlg].defaultParam);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = queryInput.trim();
    if (q) {
      setActiveProof(null);
      setComparePreset(null);
      setActiveQuery(q);
    }
  };

  const handlePreset = (preset: string) => {
    setActiveProof(null);
    setComparePreset(null);
    setQueryInput(preset);
    setActiveQuery(preset);
  };

  const handleRunProof = async (proofId: ProofPresetId) => {
    setActiveProof(proofId);
    setInspector(null);

    if (proofId === 'live_cpu_bench') {
      setTab('benchmarks');
      setAutoBenchSignal((n) => n + 1);
      return;
    }

    if (corpusStats.isCustom) {
      await handleResetToArxiv();
    }

    if (proofId === 'filter_collapse') {
      const q = 'FlashAttention memory bandwidth';
      setTab('search');
      setQueryInput(q);
      setActiveQuery(q);
      setFilterCategory(6);
      setSearchViewMode('compare');
      setComparePreset((prev) => ({
        sideA: { retrievalMode: 'dense', algorithm: 'hnsw', filterStrategy: 'post' },
        sideB: { retrievalMode: 'dense', algorithm: 'hnsw', filterStrategy: 'inline' },
        paramA: 16,
        paramB: 16,
        version: (prev?.version ?? 0) + 1,
        takeaway:
          'Proof 01 — Narrow domain filter ("Security & Privacy", ~12.5% of corpus): naive Post-filtering inspects standard neighbors and misses matching papers, while Inline ACORN traversal routes through non-matching bridge nodes to recover 100% Recall@10.',
      }));
      return;
    }

    if (proofId === 'binary_compression') {
      const q = 'Distributed consensus fault tolerance';
      setTab('search');
      setQueryInput(q);
      setActiveQuery(q);
      setFilterCategory(null);
      setSearchViewMode('compare');
      setComparePreset((prev) => ({
        sideA: { retrievalMode: 'dense', algorithm: 'hnsw', filterStrategy: 'inline' },
        sideB: { retrievalMode: 'dense', algorithm: 'binary_quant', filterStrategy: 'inline' },
        paramA: 48,
        paramB: 80,
        version: (prev?.version ?? 0) + 1,
        takeaway:
          'Proof 02 — Full 32-bit HNSW graph vs. 1-bit Binary Quantization (16 bytes/vector, 25× less RAM) using popcnt Hamming distance + top-80 exact rescore.',
      }));
    }
  };

  const handleInspectResultHit = (hit: HybridSearchHit) => {
    setInspector({
      docId: hit.id,
      hit,
      retrievalMode,
      algorithm,
    });
  };

  const handleInspectCompareHit = (hit: HybridSearchHit, side: CompareSideConfig) => {
    setInspector({
      docId: hit.id,
      hit,
      retrievalMode: side.retrievalMode,
      algorithm: side.algorithm,
    });
  };

  const handleNavigateInspectorDoc = (nextDocId: number) => {
    const matchingHit = result.hits.find((h) => h.id === nextDocId) ?? null;
    setInspector((prev) => ({
      docId: nextDocId,
      hit: matchingHit,
      retrievalMode: prev?.retrievalMode ?? retrievalMode,
      algorithm: prev?.algorithm ?? algorithm,
    }));
  };

  const handleIndexCorpus = async (name: string, docs: CorpusDocumentInput[]) => {
    const engine = engineRef.current!;
    const res = await engine.indexCustomCorpus(name, docs);
    const nextDataset = engine.getDataset();
    const seedQuery = deriveCorpusSeedQuery(docs);

    setEngineMode(engine.getMode());
    setDataset(nextDataset);
    setFilterCategory(null);
    setInspector(null);
    setQueryInput(seedQuery);
    setActiveQuery(seedQuery);
    setCorpusStats({
      name: nextDataset.name,
      docCount: res.docCount,
      buildTimeMs: res.buildTimeMs,
      isCustom: true,
      memorySummary: res.memorySummary,
    });
  };

  const handleResetToArxiv = async () => {
    const engine = engineRef.current!;
    await engine.resetToArxiv();
    const nextDataset = engine.getDataset();

    setEngineMode(engine.getMode());
    setDataset(nextDataset);
    setFilterCategory(null);
    setInspector(null);
    setQueryInput(EXAMPLE_QUERIES[0]);
    setActiveQuery(EXAMPLE_QUERIES[0]);
    setCorpusStats({
      name: nextDataset.name,
      docCount: nextDataset.count,
      buildTimeMs: 0,
      isCustom: false,
      memorySummary: engine.getMemorySummary(),
    });
  };

  const handleExportVbin = () => {
    const bytes = engineRef.current!.exportVbinBytes();
    if (!bytes || bytes.byteLength === 0) return;
    const slug = corpusStats.name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '') || 'vector-atlas';
    const blob = new Blob([new Uint8Array(bytes)], { type: 'application/octet-stream' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${slug}.vbin`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className={`min-h-screen bg-[#09090B] text-zinc-100 ${playReveal ? 'va-hero-reveal' : ''}`}
    >
      <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-[#09090B]/90 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-4xl items-center justify-between gap-2 px-3 sm:px-6">
          <div className="flex min-w-0 shrink-0 items-center gap-2 sm:gap-3">
            <span className="whitespace-nowrap text-sm font-medium tracking-tight text-zinc-100">
              Vector Atlas
            </span>
            <span className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md border border-zinc-800 bg-zinc-900/70 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400 sm:px-2 sm:text-[11px]">
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                  engineMode === 'wasm' ? 'bg-emerald-400' : 'bg-zinc-500'
                }`}
              />
              <span className="hidden sm:inline">
                {engineMode === 'wasm' ? 'Rust WASM · SIMD128' : 'JS Fallback'}
              </span>
              <span className="sm:hidden">
                {engineMode === 'wasm' ? 'WASM' : 'JS'}
              </span>
            </span>
          </div>

          <nav className="flex shrink-0 items-center gap-0.5 sm:gap-1" aria-label="Primary navigation">
            <button
              type="button"
              onClick={() => setTab('search')}
              className={`whitespace-nowrap rounded-md px-2 py-1.5 text-[11px] font-medium transition-colors sm:px-3 sm:text-xs ${
                tab === 'search'
                  ? 'bg-zinc-800/90 text-zinc-100'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Search
            </button>
            <button
              type="button"
              onClick={() => setTab('corpus')}
              className={`whitespace-nowrap rounded-md px-2 py-1.5 text-[11px] font-medium transition-colors sm:px-3 sm:text-xs ${
                tab === 'corpus'
                  ? 'bg-zinc-800/90 text-zinc-100'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              My Corpus
            </button>
            <button
              type="button"
              onClick={() => setTab('benchmarks')}
              className={`whitespace-nowrap rounded-md px-2 py-1.5 text-[11px] font-medium transition-colors sm:px-3 sm:text-xs ${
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
              className="ml-2 hidden whitespace-nowrap rounded-md px-2.5 py-1.5 font-mono text-xs text-zinc-400 transition-colors hover:text-zinc-200 sm:inline-block"
            >
              GitHub ↗
            </a>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-4xl px-4 py-10 sm:px-6 sm:py-14">
        {tab === 'search' && (
          <div className="space-y-6">
            {corpusStats.isCustom ? (
              <div className="space-y-1.5">
                <h1 className="text-2xl font-medium tracking-tight text-zinc-100">
                  Local hybrid search over {dataset.count.toLocaleString()} indexed chunks.
                </h1>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-sm text-zinc-400">
                    Active custom corpus:{' '}
                    <span className="text-zinc-200">{corpusStats.name}</span>. Indexed locally in
                    WebAssembly.
                  </p>
                  <button
                    type="button"
                    onClick={() => void handleResetToArxiv()}
                    className="font-mono text-xs text-sky-400 transition-colors hover:text-sky-300"
                  >
                    Restore ArXiv
                  </button>
                </div>
              </div>
            ) : (
              <EngineeringBrief
                paperCount={dataset.count}
                activeProof={activeProof}
                onRunProof={(id) => void handleRunProof(id)}
              />
            )}

            <form onSubmit={handleSubmit} className="space-y-2.5">
              <div className="relative">
                <Search className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-zinc-500" />
                <input
                  ref={searchInputRef}
                  type="text"
                  value={queryInput}
                  onChange={(e) => setQueryInput(e.target.value)}
                  placeholder={
                    corpusStats.isCustom
                      ? 'Search your local notes...'
                      : 'Search papers or vector math (e.g. king - man + woman)...'
                  }
                  aria-label="Search corpus"
                  className="w-full rounded-lg border border-zinc-800 bg-[#111114] py-2.5 pr-28 pl-10 text-sm text-zinc-100 placeholder-zinc-500 transition-colors focus:border-zinc-600 focus:outline-none"
                />
                <div className="absolute top-1/2 right-1.5 flex -translate-y-1/2 items-center gap-2">
                  <kbd className="hidden rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-500 sm:inline-block">
                    /
                  </kbd>
                  <button
                    type="submit"
                    className="rounded-md bg-zinc-100 px-3 py-1 text-xs font-medium text-zinc-950 transition-colors hover:bg-white"
                  >
                    Search
                  </button>
                </div>
              </div>

              {!corpusStats.isCustom && (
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
              )}
            </form>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="flex flex-wrap items-center gap-2">
                {searchViewMode === 'list' && (
                  <>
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
                        onChange={(e) => handleAlgorithmChange(e.target.value as AlgorithmId)}
                        className="rounded-md border border-zinc-800 bg-[#111114] px-2.5 py-1.5 text-xs text-zinc-200 focus:border-zinc-600 focus:outline-none"
                      >
                        {ALGORITHM_ORDER.map((alg) => (
                          <option key={alg} value={alg}>
                            {ALGORITHM_CONFIGS[alg].label}
                          </option>
                        ))}
                      </select>
                    )}

                    {showParamSlider && (
                      <label className="inline-flex items-center gap-2 rounded-md border border-zinc-800 bg-[#111114] px-2.5 py-1 text-xs text-zinc-300">
                        <span className="font-mono text-[11px] text-zinc-400">
                          {algoConfig.paramLabel}
                        </span>
                        <input
                          type="range"
                          aria-label={`Tune ${algoConfig.paramLabel}`}
                          min={algoConfig.minParam}
                          max={algoConfig.maxParam}
                          step={algoConfig.stepParam}
                          value={paramValue}
                          onChange={(e) => setParamValue(Number(e.target.value))}
                          className="h-1 w-20 cursor-pointer accent-sky-400"
                        />
                        <span className="w-7 text-right font-mono text-[11px] text-zinc-200 tabular-nums">
                          {paramValue}
                        </span>
                      </label>
                    )}
                  </>
                )}

                {categories.length > 1 && (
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
                )}

                {searchViewMode === 'list' && filterCategory !== null && retrievalMode !== 'bm25' && (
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

                <div
                  role="group"
                  aria-label="Results view mode"
                  className="inline-flex rounded-md border border-zinc-800 bg-[#111114] p-0.5 text-xs"
                >
                  <button
                    type="button"
                    onClick={() => {
                      setActiveProof(null);
                      setComparePreset(null);
                      setSearchViewMode('list');
                    }}
                    className={`rounded px-2.5 py-1 transition-colors ${
                      searchViewMode === 'list'
                        ? 'bg-zinc-800 text-zinc-100'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    Results
                  </button>
                  <button
                    type="button"
                    onClick={() => setSearchViewMode('compare')}
                    className={`rounded px-2.5 py-1 transition-colors ${
                      searchViewMode === 'compare'
                        ? 'bg-zinc-800 text-zinc-100'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    Compare
                  </button>
                </div>
              </div>

              {searchViewMode === 'list' && (
                <div className="flex items-center gap-3 font-mono text-xs text-zinc-500 tabular-nums">
                  <span>Recall@10 {(result.exact_recall_at_10 * 100).toFixed(0)}%</span>
                  <span>·</span>
                  <span>{result.trace.distance_evals.toLocaleString()} evals</span>
                  <span>·</span>
                  <span>{formatLatency(result.trace.elapsed_us)}</span>
                </div>
              )}
            </div>

            {searchViewMode === 'list' ? (
              <PaperResultsPanel
                papers={dataset.papers}
                hits={result.hits}
                labels={dataset.labels}
                selectedDocId={inspector?.docId ?? null}
                onSelectPaper={handleInspectResultHit}
              />
            ) : (
              <ComparePanel
                queryText={activeQuery}
                filterCategory={filterCategory}
                papers={dataset.papers}
                labels={dataset.labels}
                presetSideA={comparePreset?.sideA}
                presetSideB={comparePreset?.sideB}
                presetParamA={comparePreset?.paramA}
                presetParamB={comparePreset?.paramB}
                presetVersion={comparePreset?.version}
                proofTakeaway={comparePreset?.takeaway ?? null}
                runSearch={runSearch}
                onSelectPaper={handleInspectCompareHit}
              />
            )}
          </div>
        )}

        {tab === 'corpus' && (
          <MyCorpusView
            stats={corpusStats}
            onIndexCorpus={handleIndexCorpus}
            onResetToArxiv={handleResetToArxiv}
            onExportVbin={handleExportVbin}
            onGoToSearch={() => setTab('search')}
          />
        )}

        {tab === 'benchmarks' && (
          <BenchmarksView
            benchmarks={benchmarks}
            engineMode={engineMode}
            datasetCount={dataset.count}
            autoRunSignal={autoBenchSignal}
            onRunLiveBench={() => engineRef.current!.runLiveBrowserBenchmark()}
          />
        )}
      </main>

      <PaperInspectorDrawer
        docId={inspector?.docId ?? null}
        dataset={dataset}
        hit={inspector?.hit ?? null}
        queryText={activeQuery}
        retrievalMode={inspector?.retrievalMode ?? retrievalMode}
        algorithm={inspector?.algorithm ?? algorithm}
        explainBm25={explainBm25}
        findSimilar={findSimilar}
        onSelectDoc={handleNavigateInspectorDoc}
        onClose={() => setInspector(null)}
      />
    </div>
  );
}

export default App;
