import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnnEngineAdapter } from './engine/annEngine';
import {
  ALGORITHM_CONFIGS,
  type AlgorithmId,
  type BenchmarkSuite,
  type Dataset3D,
  type EngineMode,
  type ExplorerMode,
  type FilterStrategy,
  type RetrievalMode,
} from './types/contracts';
import { LiquidRevealHero } from './components/LiquidRevealHero';
import { ScrollFlythrough } from './components/ScrollFlythrough';
import { HnswExplorerCanvas } from './components/HnswExplorerCanvas';
import { QueryAndModeBar } from './components/QueryAndModeBar';
import { ControlDock } from './components/ControlDock';
import { TelemetryStrip } from './components/TelemetryStrip';
import { HopTimeline } from './components/HopTimeline';
import { PaperResultsPanel } from './components/PaperResultsPanel';
import { ParetoChart } from './components/ParetoChart';
import { MemoryAndArchitecture } from './components/MemoryAndArchitecture';
import { EnterpriseSimulator } from './components/EnterpriseSimulator';
import { BlueprintCylinder } from './components/BlueprintCylinder';
import type { EnterpriseWorkload } from './utils/costModel';
import { prefersReducedMotion } from './utils/physics';
import { buildShareUrl, parseUrlState, syncUrlState } from './utils/urlState';
import {
  buildByoDataset,
  generateSampleManifoldText,
  parseByoVectors,
  type SampleManifoldKind,
} from './utils/byoParser';
import { Compass, Cpu, Layers, Sliders, Sparkles, X } from 'lucide-react';

const DEFAULT_WORKLOAD: EnterpriseWorkload = {
  corpusSize: 25_000_000,
  dim: 1536,
  targetQps: 800,
  minRecall: 0.95,
  filterSelectivity: 0.25,
};

function scrollToSection(id: string): void {
  if (typeof document === 'undefined') return;
  const el = document.getElementById(id);
  if (!el) return;
  el.scrollIntoView({
    behavior: prefersReducedMotion() ? 'auto' : 'smooth',
    block: 'start',
  });
}

export function App(): React.ReactElement {
  const engineRef = useRef<AnnEngineAdapter | null>(null);
  if (!engineRef.current) {
    engineRef.current = new AnnEngineAdapter();
  }

  const initialUrlState = useMemo(() => {
    const search = typeof window !== 'undefined' ? window.location.search : '';
    return parseUrlState(search, {
      mode: 'explore',
      algo: 'hnsw',
      q: 'FlashAttention GPU memory bandwidth',
      param: ALGORITHM_CONFIGS.hnsw.defaultParam,
    });
  }, []);

  const [dataset, setDataset] = useState<Dataset3D>(() => engineRef.current!.getDataset());
  const [benchmarks, setBenchmarks] = useState<BenchmarkSuite>(() =>
    engineRef.current!.getBenchmarks()
  );
  const [engineMode, setEngineMode] = useState<EngineMode>(() =>
    engineRef.current!.getMode()
  );
  const [vocabCount, setVocabCount] = useState<number>(() =>
    engineRef.current!.getVocabCount()
  );
  const [isCustomByo, setIsCustomByo] = useState(false);
  const [byoError, setByoError] = useState<string | null>(null);

  const hasUserInteractedRef = useRef(false);

  // Act 3 Research Lab state
  const [mode, setMode] = useState<ExplorerMode>(initialUrlState.mode);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('hybrid');
  const [algorithm, setAlgorithm] = useState<AlgorithmId>(initialUrlState.algo);
  const [paramValue, setParamValue] = useState<number>(initialUrlState.param);
  const [queryExpression, setQueryExpression] = useState<string>(initialUrlState.q);
  const [visibleLayers, setVisibleLayers] = useState<boolean[]>([true, true, true, true]);
  const [mobileControlsOpen, setMobileControlsOpen] = useState(
    initialUrlState.mode === 'byo'
  );

  // Filter Lab state
  const [filterClusterId, setFilterClusterId] = useState<number>(4);
  const [filterStrategy, setFilterStrategy] = useState<FilterStrategy>('inline_acorn');
  const [filterEf, setFilterEf] = useState<number>(36);

  // Build Lab state
  const [buildLabKind, setBuildLabKind] = useState<'vamana' | 'hnsw'>('vamana');
  const [vamanaPass, setVamanaPass] = useState<1 | 2>(2);
  const [hnswBuildStageIndex, setHnswBuildStageIndex] = useState<number>(5);

  // Act 4 & 5 Enterprise Workload + Blueprint state
  const [workload, setWorkload] = useState<EnterpriseWorkload>(DEFAULT_WORKLOAD);
  const [loadedBlueprintBanner, setLoadedBlueprintBanner] = useState<{
    title: string;
    query: string;
    algoLabel: string;
  } | null>(null);

  // Hydrate /data/arxiv-3d.json, /data/benchmarks.json, /data/arxiv_1600.vbin, /data/glove100_vocab_sq8.bin, and WASM v3
  useEffect(() => {
    let active = true;
    engineRef.current!.init().then((res) => {
      if (!active) return;
      const loadedDs = engineRef.current!.getDataset();
      setDataset(loadedDs);
      setBenchmarks(engineRef.current!.getBenchmarks());
      setEngineMode(res.mode);
      setVocabCount(engineRef.current!.getVocabCount());
    });
    return () => {
      active = false;
    };
  }, []);

  // Keep shareable URL deep-link in sync
  useEffect(() => {
    syncUrlState({
      mode,
      algo: algorithm,
      q: queryExpression,
      param: paramValue,
    });
  }, [mode, algorithm, queryExpression, paramValue]);

  const clusterNames = useMemo(
    () => engineRef.current!.getClusterNames(),
    [dataset, engineMode]
  );

  const voronoiCentroids = useMemo(
    () => engineRef.current!.getVoronoiCentroids(),
    [dataset, engineMode]
  );

  const vamanaPruneDiff = useMemo(
    () => engineRef.current!.getVamanaPruneDiff(),
    [dataset, engineMode]
  );

  const hnswBuildStages = useMemo(
    () => engineRef.current!.getHnswBuildStages(),
    [dataset, engineMode]
  );

  const activeTopology = useMemo(() => {
    return engineRef.current!.getTopologyForAlgorithm(algorithm);
  }, [dataset, engineMode, algorithm]);

  const queryId = useMemo(() => {
    const idx = dataset.labels.findIndex(
      (lbl) => lbl.toLowerCase() === queryExpression.trim().toLowerCase()
    );
    return idx >= 0 ? idx : null;
  }, [dataset.labels, queryExpression]);

  const hybridResult = useMemo(() => {
    return engineRef.current!.searchHybrid(
      queryExpression,
      algorithm,
      paramValue,
      retrievalMode,
      mode === 'filter_lab' ? filterClusterId : null,
      filterStrategy,
      10
    );
  }, [
    dataset,
    engineMode,
    queryExpression,
    algorithm,
    paramValue,
    retrievalMode,
    mode,
    filterClusterId,
    filterStrategy,
  ]);

  const raceData = useMemo(() => {
    if (mode !== 'race') return null;
    return engineRef.current!.runRace(queryId ?? queryExpression, undefined, 10);
  }, [mode, dataset, engineMode, queryId, queryExpression]);

  const filterData = useMemo(() => {
    if (mode !== 'filter_lab') return null;
    const clampedCluster = Math.max(
      0,
      Math.min(Math.max(0, clusterNames.length - 1), filterClusterId)
    );
    return engineRef.current!.runFilterComparison(
      queryId ?? queryExpression,
      clampedCluster,
      filterEf,
      10
    );
  }, [
    mode,
    dataset,
    engineMode,
    queryId,
    queryExpression,
    filterClusterId,
    filterEf,
    clusterNames.length,
  ]);

  const activeTrace = useMemo(() => {
    if (mode === 'filter_lab' && filterData) {
      return filterStrategy === 'naive_post_filter'
        ? filterData.comparison.naive.trace
        : filterData.comparison.inline.trace;
    }
    if (mode === 'race' && raceData) {
      return raceData.race.hnsw;
    }
    return hybridResult.trace;
  }, [mode, filterData, filterStrategy, raceData, hybridResult]);

  const activeQueryCoord = useMemo<[number, number, number]>(() => {
    if (mode === 'race' && raceData) return raceData.queryCoord;
    if (mode === 'filter_lab' && filterData) return filterData.queryCoord;
    return hybridResult.query_coord3d;
  }, [mode, raceData, filterData, hybridResult.query_coord3d]);

  const maxActiveSteps = useMemo(() => {
    if (mode === 'race' && raceData) {
      return Math.max(
        1,
        raceData.race.hnsw.steps.length,
        raceData.race.vamana.steps.length,
        raceData.race.ivf_pq.steps.length
      );
    }
    return Math.max(1, activeTrace.steps.length);
  }, [mode, raceData, activeTrace.steps.length]);

  const [currentStep, setCurrentStep] = useState<number>(() =>
    Math.max(0, maxActiveSteps - 1)
  );
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [focusTrigger, setFocusTrigger] = useState<{ id: number; seq: number } | null>(null);

  useEffect(() => {
    const maxIdx = Math.max(0, maxActiveSteps - 1);
    if (!hasUserInteractedRef.current) {
      setCurrentStep(maxIdx);
    } else {
      setCurrentStep((prev) => Math.min(prev, maxIdx));
    }
  }, [maxActiveSteps]);

  // Single-run playback timer (stops cleanly at end)
  useEffect(() => {
    if (!isPlaying) return;
    if (prefersReducedMotion()) {
      setCurrentStep(Math.max(0, maxActiveSteps - 1));
      setIsPlaying(false);
      return;
    }

    const maxIdx = Math.max(0, maxActiveSteps - 1);
    if (currentStep >= maxIdx) {
      setIsPlaying(false);
      return;
    }

    const stepStride = Math.max(1, Math.ceil(maxActiveSteps / 75));
    const intervalMs = Math.max(
      32,
      Math.min(220, Math.round(2500 / Math.max(1, maxActiveSteps / stepStride)))
    );
    const id = window.setTimeout(() => {
      setCurrentStep((s) => {
        const next = Math.min(maxIdx, s + stepStride);
        if (next >= maxIdx) setIsPlaying(false);
        return next;
      });
    }, intervalMs);

    return () => window.clearTimeout(id);
  }, [isPlaying, currentStep, maxActiveSteps]);

  const triggerSingleTraceRun = useCallback(() => {
    if (prefersReducedMotion()) {
      setIsPlaying(false);
      return;
    }
    setCurrentStep(0);
    setIsPlaying(true);
  }, []);

  const handleChangeMode = useCallback(
    (nextMode: ExplorerMode) => {
      hasUserInteractedRef.current = true;
      setMode(nextMode);
      if (nextMode === 'byo') {
        setMobileControlsOpen(true);
      }
      if (nextMode === 'race' || nextMode === 'filter_lab') {
        triggerSingleTraceRun();
      } else {
        setIsPlaying(false);
      }
    },
    [triggerSingleTraceRun]
  );

  const handleSubmitExpression = useCallback(
    (expr: string) => {
      hasUserInteractedRef.current = true;
      setQueryExpression(expr);
      triggerSingleTraceRun();
    },
    [triggerSingleTraceRun]
  );

  const handleSelectQueryNode = useCallback(
    (nodeId: number) => {
      hasUserInteractedRef.current = true;
      const lbl = dataset.labels[nodeId];
      if (lbl) setQueryExpression(lbl);
      setFocusTrigger((prev) => ({ id: nodeId, seq: (prev?.seq ?? 0) + 1 }));
      triggerSingleTraceRun();
    },
    [dataset.labels, triggerSingleTraceRun]
  );

  const handleChangeAlgorithm = useCallback(
    (alg: AlgorithmId) => {
      hasUserInteractedRef.current = true;
      setAlgorithm(alg);
      setParamValue(ALGORITHM_CONFIGS[alg].defaultParam);
      triggerSingleTraceRun();
    },
    [triggerSingleTraceRun]
  );

  const handleChangeParam = useCallback((val: number) => {
    hasUserInteractedRef.current = true;
    setParamValue(val);
    setIsPlaying(false);
  }, []);

  const handleToggleLayer = useCallback((layer: number) => {
    hasUserInteractedRef.current = true;
    setVisibleLayers((prev) => {
      const next = [...prev];
      next[layer] = !next[layer];
      return next;
    });
  }, []);

  const handleStepChange = useCallback((step: number) => {
    hasUserInteractedRef.current = true;
    setIsPlaying(false);
    setCurrentStep(step);
  }, []);

  const handleTogglePlay = useCallback(() => {
    hasUserInteractedRef.current = true;
    const maxIdx = Math.max(0, maxActiveSteps - 1);
    if (isPlaying) {
      setIsPlaying(false);
      return;
    }
    if (currentStep >= maxIdx) {
      setCurrentStep(0);
    }
    setIsPlaying(true);
  }, [isPlaying, currentStep, maxActiveSteps]);

  const handleResetTimeline = useCallback(() => {
    hasUserInteractedRef.current = true;
    setIsPlaying(false);
    setCurrentStep(0);
  }, []);

  const handleFocusNode = useCallback((nodeId: number) => {
    setFocusTrigger((prev) => ({ id: nodeId, seq: (prev?.seq ?? 0) + 1 }));
  }, []);

  const handleLoadByoText = useCallback((rawText: string, name = 'BYO Vectors') => {
    try {
      const parsed = parseByoVectors(rawText, name);
      const customDs = buildByoDataset(parsed, name);
      engineRef.current!.setCustomDataset(customDs);
      setDataset(customDs);
      setIsCustomByo(true);
      setByoError(null);
      setQueryExpression(customDs.labels[0] ?? 'vec_0');
      setFilterClusterId(0);
      setHnswBuildStageIndex(Math.max(0, (customDs.hnsw_build_stages?.length ?? 6) - 1));
      hasUserInteractedRef.current = true;
      setIsPlaying(false);
      setCurrentStep(0);
    } catch (err) {
      setByoError(err instanceof Error ? err.message : 'Failed to parse vector input.');
    }
  }, []);

  const handleLoadSampleManifold = useCallback(
    (kind: SampleManifoldKind) => {
      const sample = generateSampleManifoldText(kind);
      handleLoadByoText(sample.text, sample.title);
    },
    [handleLoadByoText]
  );

  const handleResetBaseDataset = useCallback(() => {
    engineRef.current!.restoreBaseDataset();
    const baseDs = engineRef.current!.getDataset();
    setDataset(baseDs);
    setIsCustomByo(false);
    setByoError(null);
    setQueryExpression('FlashAttention GPU memory bandwidth');
    setMode('explore');
  }, []);

  const handleCopyShareLink = useCallback(async () => {
    const shareUrl = buildShareUrl({
      mode,
      algo: algorithm,
      q: queryExpression,
      param: paramValue,
    });
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(shareUrl);
        return true;
      } catch {
        return false;
      }
    }
    return true;
  }, [mode, algorithm, queryExpression, paramValue]);

  const handleSelectBlueprint = useCallback(
    (bp: {
      id: string;
      title: string;
      workload: EnterpriseWorkload;
      sampleQuery: string;
      recommendedMode: 'explore' | 'race' | 'filter_lab' | 'build_lab';
      recommendedAlgo: AlgorithmId;
      filterCategory?: number;
    }) => {
      hasUserInteractedRef.current = true;
      setWorkload({ ...bp.workload, activeBlueprintId: bp.id });
      setMode(bp.recommendedMode);
      setAlgorithm(bp.recommendedAlgo);
      setParamValue(ALGORITHM_CONFIGS[bp.recommendedAlgo].defaultParam);
      setQueryExpression(bp.sampleQuery);
      if (bp.filterCategory !== undefined) {
        setFilterClusterId(bp.filterCategory);
      }
      setLoadedBlueprintBanner({
        title: bp.title,
        query: bp.sampleQuery,
        algoLabel: ALGORITHM_CONFIGS[bp.recommendedAlgo].label,
      });
      triggerSingleTraceRun();
      scrollToSection('lab');
    },
    [triggerSingleTraceRun]
  );

  const paperCount = dataset.papers?.length ?? dataset.count;
  const retrievalBadge =
    retrievalMode === 'hybrid'
      ? 'BM25 + Dense RRF'
      : retrievalMode === 'dense'
      ? 'Dense Semantic'
      : 'BM25 Lexical';

  return (
    <div className="min-h-screen bg-[#07090E] text-slate-100">
      {/* ACT 1: WebGL Liquid Cursor Reveal Hero (zero clutter above the fold) */}
      <LiquidRevealHero
        paperCount={paperCount}
        vocabCount={vocabCount}
        engineMode={engineMode === 'wasm' ? 'wasm' : 'fallback'}
        onLaunchResearch={() => scrollToSection('lab')}
        onLaunchSimulator={() => scrollToSection('simulator')}
      />

      {/* Subtle Sticky Navigation Bar positioned cleanly below Act 1 */}
      <header className="sticky top-0 z-40 border-y border-slate-800/80 bg-[#07090E]/92 backdrop-blur-md">
        <div className="mx-auto flex h-13 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-cyan-400/40 bg-cyan-500/15 text-cyan-400">
              <Compass className="h-3.5 w-3.5" />
            </div>
            <span className="text-sm font-semibold tracking-tight text-slate-100">
              Vector Atlas
            </span>
            <span className="hidden rounded border border-slate-800 bg-[#0C1018] px-2 py-0.5 font-mono text-[10px] text-slate-400 md:inline-block">
              {paperCount.toLocaleString()} {dataset.papers ? 'ArXiv Papers' : 'Vectors'} ·{' '}
              {dataset.dim}d
            </span>
          </div>

          <nav className="flex items-center gap-4 text-xs font-medium text-slate-300">
            <a href="#story" className="hidden transition hover:text-cyan-300 sm:inline">
              Story
            </a>
            <a href="#lab" className="transition hover:text-cyan-300">
              3D Engine
            </a>
            <a href="#papers" className="hidden transition hover:text-cyan-300 md:inline">
              Papers
            </a>
            <a href="#simulator" className="transition hover:text-cyan-300">
              Cost Simulator
            </a>
            <a href="#blueprints" className="hidden transition hover:text-cyan-300 sm:inline">
              Blueprints
            </a>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[10px] ${
                isCustomByo
                  ? 'border-violet-500/40 bg-violet-500/15 text-violet-300'
                  : engineMode === 'wasm'
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                  : 'border-cyan-500/35 bg-cyan-500/10 text-cyan-300'
              }`}
            >
              <Cpu className="h-3 w-3" />
              {isCustomByo
                ? 'BYO PCA'
                : engineMode === 'wasm'
                ? 'Rust WASM · SIMD128'
                : 'TS Fallback'}
            </span>
          </nav>
        </div>
      </header>

      <main>
        {/* ACT 2: Scroll-Scrubbed 3D Page Flythrough */}
        <div id="story">
          <ScrollFlythrough
            benchmarks={benchmarks}
            onJumpToMode={(nextMode) => {
              handleChangeMode(nextMode);
              scrollToSection('lab');
            }}
          />
        </div>

        {/* ACT 3: Live ArXiv Paper Hybrid Search + 3D X-Ray Laboratory */}
        <section id="lab" className="border-t border-slate-800/80 bg-[#07090E] pt-12">
          <div className="mx-auto max-w-7xl px-4 pb-6 sm:px-6 lg:px-8">
            <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
              <div>
                <div className="inline-flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-cyan-400">
                  <Layers className="h-3.5 w-3.5" />
                  Act 3 · Live In-Browser Retrieval Engine
                </div>
                <h2 className="font-display mt-1.5 text-3xl tracking-tight text-slate-100 sm:text-4xl">
                  Search {paperCount.toLocaleString()} real ArXiv papers inside the 3D manifold
                </h2>
                <p className="mt-1.5 max-w-2xl text-sm text-slate-400">
                  Every keystroke runs directly in your browser using compiled Rust/WASM SIMD128
                  vector indexes and a live BM25 inverted index—zero backend servers.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 ${
                    engineMode === 'wasm'
                      ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                      : 'border-cyan-500/35 bg-cyan-500/10 text-cyan-300'
                  }`}
                >
                  <Cpu className="h-3 w-3" />
                  {engineMode === 'wasm' ? 'Rust WASM · SIMD128' : 'TS Fallback Engine'}
                </span>
                <span className="rounded-full border border-slate-800 bg-[#0C1018] px-2.5 py-1 text-slate-300">
                  {paperCount.toLocaleString()} ArXiv Papers
                </span>
                {vocabCount > 0 && (
                  <span className="rounded-full border border-slate-800 bg-[#0C1018] px-2.5 py-1 text-cyan-300">
                    {vocabCount.toLocaleString()}-word Vocab
                  </span>
                )}
                <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
                  {retrievalBadge}
                </span>
              </div>
            </div>

            {loadedBlueprintBanner && (
              <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-cyan-500/35 bg-cyan-500/[0.07] px-4 py-2.5 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <Sparkles className="h-4 w-4 text-cyan-300" />
                  <span className="font-semibold text-cyan-200">
                    Loaded Blueprint: {loadedBlueprintBanner.title}
                  </span>
                  <span className="text-slate-400">·</span>
                  <span className="font-mono text-[11px] text-slate-300">
                    {loadedBlueprintBanner.algoLabel} on &ldquo;{loadedBlueprintBanner.query}&rdquo;
                  </span>
                </div>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={() => scrollToSection('simulator')}
                    className="font-mono text-[11px] text-cyan-300 underline-offset-4 hover:underline"
                  >
                    Inspect AWS Cost Model →
                  </button>
                  <button
                    type="button"
                    onClick={() => setLoadedBlueprintBanner(null)}
                    aria-label="Dismiss blueprint banner"
                    className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* 5-Mode Switcher + Hybrid/Dense/BM25 ArXiv Query Bar */}
          <QueryAndModeBar
            mode={mode}
            queryExpression={queryExpression}
            matchedTokens={
              mode === 'race' && raceData ? raceData.matchedTokens : hybridResult.matched_tokens
            }
            unknownTokens={hybridResult.unknown_tokens}
            retrievalMode={retrievalMode}
            onChangeMode={handleChangeMode}
            onChangeRetrievalMode={(rm) => {
              hasUserInteractedRef.current = true;
              setRetrievalMode(rm);
              triggerSingleTraceRun();
            }}
            onSubmitExpression={handleSubmitExpression}
            onCopyShareLink={handleCopyShareLink}
          />

          {/* Interactive 3D Vector Laboratory */}
          <div className="relative h-[680px] w-full overflow-hidden border-b border-slate-800/80 lg:h-[calc(100vh-172px)] lg:min-h-[620px]">
            <HnswExplorerCanvas
              mode={mode}
              dataset={dataset}
              topology={activeTopology}
              trace={activeTrace}
              algorithm={algorithm}
              queryId={queryId}
              queryCoord={activeQueryCoord}
              currentStep={currentStep}
              visibleLayers={visibleLayers}
              voronoiCentroids={voronoiCentroids}
              raceResult={raceData?.race ?? null}
              raceStep={currentStep}
              filterResult={
                filterData
                  ? filterStrategy === 'naive_post_filter'
                    ? filterData.comparison.naive
                    : filterData.comparison.inline
                  : null
              }
              buildLabKind={buildLabKind}
              vamanaPass={vamanaPass}
              vamanaPruneDiff={vamanaPruneDiff}
              hnswBuildStage={hnswBuildStages[hnswBuildStageIndex] ?? null}
              onSelectNode={handleSelectQueryNode}
              focusNodeTrigger={focusTrigger}
            />

            {/* Mobile Control Toggle */}
            <button
              type="button"
              onClick={() => setMobileControlsOpen((o) => !o)}
              className="absolute left-3 top-3 z-30 inline-flex items-center gap-1.5 rounded-lg border border-slate-700/70 bg-[#0C1018]/90 px-3 py-1.5 font-mono text-xs text-slate-200 backdrop-blur-md lg:hidden"
            >
              <Sliders className="h-3.5 w-3.5 text-cyan-400" />
              {mobileControlsOpen ? 'Hide Controls' : 'Lab Controls'}
            </button>

            {/* Desktop Left Control Dock & Mobile Drawer */}
            <div
              className={`pointer-events-none absolute left-3 top-14 z-20 max-h-[calc(100%-150px)] overflow-y-auto lg:top-4 lg:block ${
                mobileControlsOpen ? 'block w-[calc(100%-24px)] max-w-sm' : 'hidden'
              }`}
            >
              <ControlDock
                mode={mode}
                dataset={dataset}
                algorithm={algorithm}
                paramValue={paramValue}
                queryId={queryId}
                visibleLayers={visibleLayers}
                clusterNames={clusterNames}
                filterClusterId={filterClusterId}
                filterStrategy={filterStrategy}
                filterEf={filterEf}
                buildLabKind={buildLabKind}
                vamanaPass={vamanaPass}
                vamanaPruneDiff={vamanaPruneDiff}
                hnswBuildStageIndex={hnswBuildStageIndex}
                hnswBuildStages={hnswBuildStages}
                isCustomByo={isCustomByo}
                byoError={byoError}
                onChangeAlgorithm={handleChangeAlgorithm}
                onChangeParam={handleChangeParam}
                onSelectQuery={handleSelectQueryNode}
                onToggleLayer={handleToggleLayer}
                onReplayRace={triggerSingleTraceRun}
                onChangeFilterCluster={setFilterClusterId}
                onChangeFilterStrategy={setFilterStrategy}
                onChangeFilterEf={setFilterEf}
                onChangeBuildLabKind={setBuildLabKind}
                onChangeVamanaPass={setVamanaPass}
                onChangeHnswBuildStage={setHnswBuildStageIndex}
                onLoadByoText={handleLoadByoText}
                onLoadSampleManifold={handleLoadSampleManifold}
                onResetBaseDataset={handleResetBaseDataset}
              />
            </div>

            {/* Desktop Right Live Telemetry Strip / Scoreboard / Compare */}
            <div className="pointer-events-none absolute right-3 top-4 z-20 hidden max-h-[calc(100%-135px)] overflow-y-auto lg:block">
              <TelemetryStrip
                mode={mode}
                dataset={dataset}
                algorithm={algorithm}
                trace={activeTrace}
                recallAt10={hybridResult.exact_recall_at_10}
                currentStep={currentStep}
                matchedTokens={hybridResult.matched_tokens}
                retrievalMode={retrievalMode}
                hybridResult={hybridResult}
                raceResult={raceData?.race ?? null}
                filterComparison={filterData?.comparison ?? null}
                filterStrategy={filterStrategy}
                buildLabKind={buildLabKind}
                vamanaPass={vamanaPass}
                vamanaPruneDiff={vamanaPruneDiff}
                hnswBuildStage={hnswBuildStages[hnswBuildStageIndex]}
                onFocusNode={handleFocusNode}
                onSelectQuery={handleSelectQueryNode}
              />
            </div>

            {/* Bottom Hop / Race / Build Timeline Scrubber */}
            <div className="pointer-events-none absolute bottom-3 left-3 right-3 z-20">
              <HopTimeline
                mode={mode}
                dataset={dataset}
                trace={activeTrace}
                currentStep={currentStep}
                isPlaying={isPlaying}
                raceResult={raceData?.race ?? null}
                buildLabKind={buildLabKind}
                vamanaPass={vamanaPass}
                hnswBuildStageIndex={hnswBuildStageIndex}
                hnswBuildStageCount={hnswBuildStages.length}
                onStepChange={handleStepChange}
                onTogglePlay={handleTogglePlay}
                onReset={handleResetTimeline}
                onChangeVamanaPass={setVamanaPass}
                onChangeHnswBuildStage={setHnswBuildStageIndex}
              />
            </div>
          </div>

          {/* Mobile/Tablet Telemetry Strip */}
          <div className="mx-auto max-w-7xl px-4 pt-6 lg:hidden">
            <TelemetryStrip
              mode={mode}
              dataset={dataset}
              algorithm={algorithm}
              trace={activeTrace}
              recallAt10={hybridResult.exact_recall_at_10}
              currentStep={currentStep}
              matchedTokens={hybridResult.matched_tokens}
              retrievalMode={retrievalMode}
              hybridResult={hybridResult}
              raceResult={raceData?.race ?? null}
              filterComparison={filterData?.comparison ?? null}
              filterStrategy={filterStrategy}
              buildLabKind={buildLabKind}
              vamanaPass={vamanaPass}
              vamanaPruneDiff={vamanaPruneDiff}
              hnswBuildStage={hnswBuildStages[hnswBuildStageIndex]}
              onFocusNode={handleFocusNode}
              onSelectQuery={handleSelectQueryNode}
            />
          </div>

          {/* Retrieved ArXiv Research Paper Cards */}
          <div id="papers" className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
            <PaperResultsPanel
              papers={dataset.papers}
              hits={hybridResult.hits}
              labels={dataset.labels}
              clusters={dataset.clusters}
              retrievalMode={retrievalMode}
              selectedNodeId={queryId}
              matchedTokens={hybridResult.matched_tokens}
              onSelectPaper={handleSelectQueryNode}
              onFocusPaper={handleFocusNode}
            />
          </div>
        </section>

        {/* ACT 4: Enterprise Scale, SLA & Cloud Cost Flight Simulator + Benchmarks */}
        <section id="simulator" className="border-t border-slate-800/80 bg-[#07090E]">
          <EnterpriseSimulator
            benchmarks={benchmarks}
            workload={workload}
            onWorkloadChange={setWorkload}
            paretoSlot={<ParetoChart benchmarks={benchmarks} />}
          />
          <MemoryAndArchitecture benchmarks={benchmarks} />
        </section>

        {/* ACT 5: 3D Cylinder Carousel of Enterprise Production Blueprints */}
        <section id="blueprints" className="border-t border-slate-800/80 bg-[#07090E]">
          <BlueprintCylinder
            activeBlueprintId={workload.activeBlueprintId}
            onSelectBlueprint={handleSelectBlueprint}
          />
        </section>
      </main>

      <footer className="border-t border-slate-800/80 bg-[#07090E] py-8">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 font-mono text-xs text-slate-500 sm:flex-row sm:px-6 lg:px-8">
          <span>
            Vector Atlas · Rust/WASM SIMD128 · BM25 + HNSW / Vamana / IVF-PQ / SQ8 / Binary 1-Bit
          </span>
          <span>Corpus: {dataset.name}</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
